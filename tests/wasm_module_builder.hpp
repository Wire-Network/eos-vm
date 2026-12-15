#pragma once

#include <sysio/vm/opcodes.hpp>
#include <sysio/vm/types.hpp>

#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <utility>
#include <vector>

/// Builds binary WASM modules for tests that need shapes too large or too regular to write as WAST.
namespace wasm_module_builder {

   /// A function type: parameter types and an optional result type.
   struct signature {
      std::vector<uint8_t>   params;
      std::optional<uint8_t> result;
   };

   /// A function import.
   struct import_function {
      std::string module_name;
      std::string field_name;
      uint32_t    type;
   };

   /// A defined function: its type, local declarations as (count, type) pairs, and instructions ending in `end`.
   struct function {
      uint32_t                                  type;
      std::vector<std::pair<uint32_t, uint8_t>> locals;
      std::vector<uint8_t>                      code;
   };

   /// A global: its value type, whether it is mutable, and its initializer, one constant instruction without `end`.
   struct global {
      uint8_t              type;
      bool                 is_mutable;
      std::vector<uint8_t> init;
   };

   /// A module: functions are indexed imports first; `table` holds function indices from table index 0.
   struct module_spec {
      std::vector<signature>                        types;
      std::vector<import_function>                  imports;
      std::vector<function>                         functions;
      std::vector<uint32_t>                         table;
      /// Initial table size when it differs from `table.size()`, such as a table without elements.
      std::optional<uint32_t>                       table_size;
      /// Initial pages of linear memory, when the module has one.
      std::optional<uint32_t>                       memory_pages;
      std::vector<global>                           globals;
      std::vector<std::pair<std::string, uint32_t>> exports;
   };

   /// Appends `value` as unsigned LEB128.
   inline void append_varuint32(std::vector<uint8_t>& out, uint32_t value) {
      constexpr uint32_t payload_bits = 7;
      constexpr uint8_t  payload_mask = 0x7f;
      constexpr uint8_t  continuation = 0x80;
      do {
         uint8_t byte = value & payload_mask;
         value >>= payload_bits;
         if (value != 0)
            byte |= continuation;
         out.push_back(byte);
      } while (value != 0);
   }

   /// Appends `value` as signed LEB128.
   inline void append_varint64(std::vector<uint8_t>& out, int64_t value) {
      constexpr uint32_t payload_bits = 7;
      constexpr uint8_t  payload_mask = 0x7f;
      constexpr uint8_t  continuation = 0x80;
      constexpr uint8_t  sign_bit     = 0x40;
      bool               more         = true;
      while (more) {
         uint8_t byte = value & payload_mask;
         value >>= payload_bits;
         more = !((value == 0 && (byte & sign_bit) == 0) || (value == -1 && (byte & sign_bit) != 0));
         if (more)
            byte |= continuation;
         out.push_back(byte);
      }
   }

   /// Concatenates instruction sequences.
   inline std::vector<uint8_t> concat(std::initializer_list<std::vector<uint8_t>> parts) {
      std::vector<uint8_t> result;
      for (const std::vector<uint8_t>& part : parts)
         result.insert(result.end(), part.begin(), part.end());
      return result;
   }

   /// `count` copies of `instructions`.
   inline std::vector<uint8_t> repeat(const std::vector<uint8_t>& instructions, uint32_t count) {
      std::vector<uint8_t> result;
      result.reserve(instructions.size() * count);
      for (uint32_t i = 0; i < count; ++i)
         result.insert(result.end(), instructions.begin(), instructions.end());
      return result;
   }

   /// An instruction with one unsigned LEB128 immediate, such as `get_local`, `call` or `br`.
   inline std::vector<uint8_t> op_index(uint8_t opcode, uint32_t index) {
      std::vector<uint8_t> result = { opcode };
      append_varuint32(result, index);
      return result;
   }

   /// `i32.const value`.
   inline std::vector<uint8_t> i32_const(int32_t value) {
      std::vector<uint8_t> result = { sysio::vm::opcodes::i32_const };
      append_varint64(result, value);
      return result;
   }

   /// `i64.const value`.
   inline std::vector<uint8_t> i64_const(int64_t value) {
      std::vector<uint8_t> result = { sysio::vm::opcodes::i64_const };
      append_varint64(result, value);
      return result;
   }

   /// `f32.const` with the raw bits `bits`.
   inline std::vector<uint8_t> f32_const(uint32_t bits) {
      std::vector<uint8_t> result = { sysio::vm::opcodes::f32_const };
      for (uint32_t i = 0; i < sizeof(bits); ++i)
         result.push_back(static_cast<uint8_t>(bits >> (8 * i)));
      return result;
   }

   /// `f64.const` with the raw bits `bits`.
   inline std::vector<uint8_t> f64_const(uint64_t bits) {
      std::vector<uint8_t> result = { sysio::vm::opcodes::f64_const };
      for (uint32_t i = 0; i < sizeof(bits); ++i)
         result.push_back(static_cast<uint8_t>(bits >> (8 * i)));
      return result;
   }

   /// A load or store: `opcode`, its alignment exponent and its static offset.
   inline std::vector<uint8_t> memory_op(uint8_t opcode, uint32_t alignment, uint32_t offset) {
      std::vector<uint8_t> result = { opcode };
      append_varuint32(result, alignment);
      append_varuint32(result, offset);
      return result;
   }

   /// Encodes `spec` as a binary module.
   inline std::vector<uint8_t> build(const module_spec& spec) {
      constexpr uint8_t type_section_id      = 1;
      constexpr uint8_t import_section_id    = 2;
      constexpr uint8_t function_section_id  = 3;
      constexpr uint8_t table_section_id     = 4;
      constexpr uint8_t memory_section_id    = 5;
      constexpr uint8_t global_section_id    = 6;
      constexpr uint8_t export_section_id    = 7;
      constexpr uint8_t element_section_id   = 9;
      constexpr uint8_t code_section_id      = 10;
      constexpr uint8_t func_type_form       = 0x60;
      constexpr uint8_t external_function    = 0x00;
      constexpr uint8_t limits_without_max   = 0x00;
      constexpr uint32_t first_table         = 0;

      auto append_section = [](std::vector<uint8_t>& out, uint8_t id, const std::vector<uint8_t>& contents) {
         out.push_back(id);
         append_varuint32(out, contents.size());
         out.insert(out.end(), contents.begin(), contents.end());
      };
      auto append_name = [](std::vector<uint8_t>& out, const std::string& name) {
         append_varuint32(out, name.size());
         out.insert(out.end(), name.begin(), name.end());
      };

      std::vector<uint8_t> wasm = { 0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00 };

      std::vector<uint8_t> types;
      append_varuint32(types, spec.types.size());
      for (const signature& sig : spec.types) {
         types.push_back(func_type_form);
         append_varuint32(types, sig.params.size());
         types.insert(types.end(), sig.params.begin(), sig.params.end());
         append_varuint32(types, sig.result ? 1 : 0);
         if (sig.result)
            types.push_back(*sig.result);
      }
      append_section(wasm, type_section_id, types);

      if (!spec.imports.empty()) {
         std::vector<uint8_t> imports;
         append_varuint32(imports, spec.imports.size());
         for (const import_function& import : spec.imports) {
            append_name(imports, import.module_name);
            append_name(imports, import.field_name);
            imports.push_back(external_function);
            append_varuint32(imports, import.type);
         }
         append_section(wasm, import_section_id, imports);
      }

      std::vector<uint8_t> functions;
      append_varuint32(functions, spec.functions.size());
      for (const function& fn : spec.functions)
         append_varuint32(functions, fn.type);
      append_section(wasm, function_section_id, functions);

      if (!spec.table.empty() || spec.table_size) {
         std::vector<uint8_t> table = { 0x01, sysio::vm::types::anyfunc, limits_without_max };
         append_varuint32(table, spec.table_size.value_or(spec.table.size()));
         append_section(wasm, table_section_id, table);
      }

      if (spec.memory_pages) {
         std::vector<uint8_t> memory = { 0x01, limits_without_max };
         append_varuint32(memory, *spec.memory_pages);
         append_section(wasm, memory_section_id, memory);
      }

      if (!spec.globals.empty()) {
         std::vector<uint8_t> globals;
         append_varuint32(globals, spec.globals.size());
         for (const global& g : spec.globals) {
            globals.push_back(g.type);
            globals.push_back(g.is_mutable ? 1 : 0);
            globals.insert(globals.end(), g.init.begin(), g.init.end());
            globals.push_back(sysio::vm::opcodes::end);
         }
         append_section(wasm, global_section_id, globals);
      }

      if (!spec.exports.empty()) {
         std::vector<uint8_t> exports;
         append_varuint32(exports, spec.exports.size());
         for (const auto& [name, index] : spec.exports) {
            append_name(exports, name);
            exports.push_back(external_function);
            append_varuint32(exports, index);
         }
         append_section(wasm, export_section_id, exports);
      }

      if (!spec.table.empty()) {
         std::vector<uint8_t> elements = { 0x01 };
         append_varuint32(elements, first_table);
         const std::vector<uint8_t> offset = concat({ i32_const(0), { sysio::vm::opcodes::end } });
         elements.insert(elements.end(), offset.begin(), offset.end());
         append_varuint32(elements, spec.table.size());
         for (uint32_t index : spec.table)
            append_varuint32(elements, index);
         append_section(wasm, element_section_id, elements);
      }

      std::vector<uint8_t> code;
      append_varuint32(code, spec.functions.size());
      for (const function& fn : spec.functions) {
         std::vector<uint8_t> body;
         append_varuint32(body, fn.locals.size());
         for (const auto& [count, type] : fn.locals) {
            append_varuint32(body, count);
            body.push_back(type);
         }
         body.insert(body.end(), fn.code.begin(), fn.code.end());
         append_varuint32(code, body.size());
         code.insert(code.end(), body.begin(), body.end());
      }
      append_section(wasm, code_section_id, code);
      return wasm;
   }

} // namespace wasm_module_builder
