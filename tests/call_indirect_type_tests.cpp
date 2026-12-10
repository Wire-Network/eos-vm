#include <sysio/vm/backend.hpp>

#include "utils.hpp"
#include "wasm_module_builder.hpp"
#include <catch2/catch.hpp>

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace sysio::vm;
namespace wmb = wasm_module_builder;

extern wasm_allocator wa;

namespace {

/// The value types, in the order the test modules use them.
constexpr std::array<uint8_t, 4> value_types = { types::i32, types::i64, types::f32, types::f64 };

const char* type_name(uint8_t type) {
   switch (type) {
      case types::i32: return "i32";
      case types::i64: return "i64";
      case types::f32: return "f32";
      default: return "f64";
   }
}

/// Raw bits each `() -> type` callee returns; the upper half is set where the type has one.
uint64_t callee_result(uint8_t type) {
   switch (type) {
      case types::i32: return 0x00000007u;
      case types::i64: return 0x0000000100000007ull;
      case types::f32: return 0x40e00000u; // 7.0f
      default: return 0x401c000000000000ull; // 7.0
   }
}

/// A constant of `type` holding callee_result(type).
std::vector<uint8_t> callee_constant(uint8_t type) {
   const uint64_t bits = callee_result(type);
   switch (type) {
      case types::i32: return wmb::i32_const(static_cast<int32_t>(bits));
      case types::i64: return wmb::i64_const(static_cast<int64_t>(bits));
      case types::f32: return wmb::f32_const(static_cast<uint32_t>(bits));
      default: return wmb::f64_const(bits);
   }
}

/// A constant of `type` with value zero.
std::vector<uint8_t> zero_of(uint8_t type) {
   switch (type) {
      case types::i32: return wmb::i32_const(0);
      case types::i64: return wmb::i64_const(0);
      case types::f32: return wmb::f32_const(0);
      default: return wmb::f64_const(0);
   }
}

/// Raw bits of a value returned by a call.
uint64_t raw_bits(const operand_stack_elem& value) {
   return visit(overloaded{ [](const i32_const_t& v) -> uint64_t { return v.data.ui; },
                            [](const i64_const_t& v) -> uint64_t { return v.data.ui; },
                            [](const f32_const_t& v) -> uint64_t { return v.data.ui; },
                            [](const f64_const_t& v) -> uint64_t { return v.data.ui; },
                            [](const auto&) -> uint64_t { return 0; } },
                value);
}

/*
 * Every table slot holds a function of a different type, and every caller expects one of those types:
 *
 * types:      0..3  () -> T          4..7  (T) -> ()          8  () -> ()          9  (i32) -> ()
 * functions:  0..3  result_<T>: () -> T returning callee_result(T)
 *             4..7  param_<T>: (T) -> ()
 *             8     void: () -> ()
 *             9..12 call_result_<T>(slot): call_indirect () -> T
 *             13..16 call_param_<T>(slot): call_indirect (T) -> () with a zero argument
 *             17    call_void(slot): call_indirect () -> ()
 * table:      slots 0..3 result_<T>, 4..7 param_<T>, 8 void
 */
constexpr uint32_t result_type_base = 0;
constexpr uint32_t param_type_base  = 4;
constexpr uint32_t void_type        = 8;
constexpr uint32_t slot_param_type  = 9;

constexpr uint32_t result_slot_base = 0;
constexpr uint32_t param_slot_base  = 4;
constexpr uint32_t void_slot        = 8;
constexpr uint32_t slot_count       = 9;

std::string call_result_export(uint8_t type) { return std::string("call_result_") + type_name(type); }
std::string call_param_export(uint8_t type) { return std::string("call_param_") + type_name(type); }
constexpr const char* call_void_export = "call_void";

std::vector<uint8_t> make_call_indirect_module() {
   wmb::module_spec mod;
   for (uint8_t type : value_types)
      mod.types.push_back({ {}, type });
   for (uint8_t type : value_types)
      mod.types.push_back({ { type }, std::nullopt });
   mod.types.push_back({ {}, std::nullopt });
   mod.types.push_back({ { types::i32 }, std::nullopt });

   for (uint32_t i = 0; i < value_types.size(); ++i)
      mod.functions.push_back(
            { result_type_base + i, {}, wmb::concat({ callee_constant(value_types[i]), { opcodes::end } }) });
   for (uint32_t i = 0; i < value_types.size(); ++i)
      mod.functions.push_back({ param_type_base + i, {}, { opcodes::end } });
   mod.functions.push_back({ void_type, {}, { opcodes::end } });

   const uint32_t first_caller = mod.functions.size();
   for (uint32_t i = 0; i < value_types.size(); ++i) {
      // (param i32 slot) (result T): call_indirect (type () -> T) (local.get 0)
      mod.types.push_back({ { types::i32 }, value_types[i] });
      const uint32_t caller_type = mod.types.size() - 1;
      mod.functions.push_back({ caller_type, {}, wmb::concat({ wmb::op_index(opcodes::get_local, 0),
                                                           wmb::op_index(opcodes::call_indirect, result_type_base + i),
                                                           { 0x00, opcodes::end } }) });
      mod.exports.push_back({ call_result_export(value_types[i]), first_caller + i });
   }
   for (uint32_t i = 0; i < value_types.size(); ++i) {
      mod.functions.push_back({ slot_param_type, {},
                                wmb::concat({ zero_of(value_types[i]), wmb::op_index(opcodes::get_local, 0),
                                              wmb::op_index(opcodes::call_indirect, param_type_base + i),
                                              { 0x00, opcodes::end } }) });
      mod.exports.push_back({ call_param_export(value_types[i]), first_caller + 4 + i });
   }
   mod.functions.push_back({ slot_param_type, {},
                             wmb::concat({ wmb::op_index(opcodes::get_local, 0),
                                           wmb::op_index(opcodes::call_indirect, void_type),
                                           { 0x00, opcodes::end } }) });
   mod.exports.push_back({ call_void_export, first_caller + 8 });

   for (uint32_t i = 0; i < slot_count; ++i)
      mod.table.push_back(i);
   return wmb::build(mod);
}

/// Type of the function in table slot `slot` as (params, result).
wmb::signature slot_signature(uint32_t slot) {
   if (slot == void_slot)
      return { {}, std::nullopt };
   if (slot >= param_slot_base)
      return { { value_types[slot - param_slot_base] }, std::nullopt };
   return { {}, value_types[slot - result_slot_base] };
}

bool same_signature(const wmb::signature& lhs, const wmb::signature& rhs) {
   return lhs.params == rhs.params && lhs.result == rhs.result;
}

/// Calls `export_name` with table slot `slot`; returns the raw result bits, or nullopt when the call traps.
template <typename Backend>
std::optional<uint64_t> call_slot(Backend& bkend, const std::string& export_name, uint32_t slot) {
   try {
      std::optional<operand_stack_elem> result = bkend.call_with_return("env", export_name, slot);
      return result ? raw_bits(*result) : 0;
   } catch (const wasm_interpreter_exception&) { return std::nullopt; }
}

/// Checks that calling through slot `slot` with expected type `expected` traps exactly when the types differ, and
/// returns the callee's value otherwise.
template <typename Backend>
void check_slot(Backend& bkend, const std::string& export_name, const wmb::signature& expected, uint32_t slot) {
   const wmb::signature actual = slot_signature(slot);
   INFO("export " << export_name << ", slot " << slot);
   const std::optional<uint64_t> result = call_slot(bkend, export_name, slot);
   if (same_signature(expected, actual)) {
      REQUIRE(result.has_value());
      if (expected.result)
         CHECK(*result == callee_result(*expected.result));
   } else {
      CHECK_FALSE(result.has_value());
   }
}

} // namespace

BACKEND_TEST_CASE("call_indirect traps exactly when the function type differs", "[call_indirect_type]") {
   std::vector<uint8_t>                     wasm = make_call_indirect_module();
   backend<std::nullptr_t, TestType>        bkend(wasm, &wa);

   for (uint32_t slot = 0; slot < slot_count; ++slot) {
      for (uint8_t type : value_types) {
         check_slot(bkend, call_result_export(type), { {}, type }, slot);
         check_slot(bkend, call_param_export(type), { { type }, std::nullopt }, slot);
      }
      check_slot(bkend, call_void_export, { {}, std::nullopt }, slot);
   }
}

TEST_CASE("call_indirect type module validates on the null backend", "[call_indirect_type]") {
   std::vector<uint8_t> wasm = make_call_indirect_module();
   CHECK_NOTHROW(backend<std::nullptr_t, null_backend>(wasm, nullptr));
}

TEMPLATE_TEST_CASE("Function types that differ only in their result type are distinct", "[call_indirect_type]",
                   interpreter, null_backend) {
   // types: 0 () -> i32, 1 () -> i64, 2 () -> i32, 3 () -> (), 4 () -> ()
   wmb::module_spec mod;
   mod.types = { { {}, types::i32 }, { {}, types::i64 }, { {}, types::i32 }, { {}, std::nullopt },
                 { {}, std::nullopt } };
   mod.functions.push_back({ 3, {}, { opcodes::end } });
   std::vector<uint8_t> wasm = wmb::build(mod);

   backend<std::nullptr_t, TestType> bkend(wasm, nullptr);
   module&                           parsed = bkend.get_module();

   CHECK_FALSE(parsed.types[0] == parsed.types[1]);
   CHECK(parsed.types[0] == parsed.types[2]);
   CHECK(parsed.types[3] == parsed.types[4]);
   CHECK_FALSE(parsed.types[0] == parsed.types[3]);

   REQUIRE(parsed.type_aliases.size() == 5);
   CHECK(parsed.type_aliases[0] == 0);
   CHECK(parsed.type_aliases[1] == 1);
   CHECK(parsed.type_aliases[2] == 0);
   CHECK(parsed.type_aliases[3] == 3);
   CHECK(parsed.type_aliases[4] == 3);
}
