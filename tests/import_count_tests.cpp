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

/// Records the argument of the last call and returns it plus one.
struct record_host {
   uint32_t last = 0;
   uint32_t record(uint32_t value) {
      last = value;
      return value + 1;
   }
};
using record_rhf = registered_host_functions<record_host>;

/// Function import counts the modules are built with: none, one, sysio.token's and sysio.system's.
constexpr std::array<uint32_t, 4> import_counts = { 0, 1, 13, 54 };
constexpr uint32_t                most_imports  = import_counts.back();

std::string import_name(uint32_t index) { return "record" + std::to_string(index); }

/// Registers env.record<i> for every import a test module may have.
void register_imports() {
   static const bool registered = [] {
      for (uint32_t i = 0; i < most_imports; ++i)
         record_rhf::add<&record_host::record>("env", import_name(i));
      return true;
   }();
   (void)registered;
}

constexpr uint32_t local_increment = 2;

/*
 * types:     0 (i32) -> i32
 * functions: 0..imports-1  env.record<i>
 *            imports       add_two(x): x + local_increment
 *            imports+1     call_local(x): call add_two
 *            imports+2     call_last_import(x): call the last import, when there is one
 */
std::vector<uint8_t> make_module(uint32_t imports) {
   using O = opcodes;
   wmb::module_spec mod;
   mod.types = { { { types::i32 }, types::i32 } };
   for (uint32_t i = 0; i < imports; ++i)
      mod.imports.push_back({ "env", import_name(i), 0 });
   const uint32_t add_two = imports;
   mod.functions.push_back({ 0, {}, wmb::concat({ wmb::op_index(O::get_local, 0), wmb::i32_const(local_increment),
                                                  { O::i32_add, O::end } }) });
   mod.functions.push_back(
         { 0, {}, wmb::concat({ wmb::op_index(O::get_local, 0), wmb::op_index(O::call, add_two), { O::end } }) });
   mod.exports.push_back({ "call_local", add_two + 1 });
   if (imports > 0) {
      mod.functions.push_back({ 0, {}, wmb::concat({ wmb::op_index(O::get_local, 0),
                                                     wmb::op_index(O::call, imports - 1), { O::end } }) });
      mod.exports.push_back({ "call_last_import", add_two + 2 });
   }
   return wmb::build(mod);
}

/// A module importing env.first and env.last of type () -> (), with an import of `kind` between them.
std::vector<uint8_t> make_mixed_import_module(external_kind kind) {
   constexpr uint8_t  type_section_id   = 1;
   constexpr uint8_t  import_section_id = 2;
   constexpr uint8_t  func_type_form    = 0x60;
   constexpr uint8_t  limits_no_maximum = 0x00;
   constexpr uint8_t  immutable         = 0x00;
   constexpr uint32_t initial_size      = 1;
   constexpr uint32_t import_count      = 3;

   auto append_name = [](std::vector<uint8_t>& out, const std::string& name) {
      wmb::append_varuint32(out, name.size());
      out.insert(out.end(), name.begin(), name.end());
   };
   auto append_section = [](std::vector<uint8_t>& out, uint8_t id, const std::vector<uint8_t>& contents) {
      out.push_back(id);
      wmb::append_varuint32(out, contents.size());
      out.insert(out.end(), contents.begin(), contents.end());
   };
   auto append_function_import = [&](std::vector<uint8_t>& out, const std::string& name) {
      append_name(out, "env");
      append_name(out, name);
      out.push_back(external_kind::Function);
      wmb::append_varuint32(out, 0);
   };

   std::vector<uint8_t> wasm         = { 0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00 };
   // One type, () -> ().
   std::vector<uint8_t> type_section = { 0x01, func_type_form, 0x00, 0x00 };
   append_section(wasm, type_section_id, type_section);

   std::vector<uint8_t> imports;
   wmb::append_varuint32(imports, import_count);
   append_function_import(imports, "first");
   append_name(imports, "env");
   append_name(imports, "other");
   imports.push_back(kind);
   switch (kind) {
      case external_kind::Table:
         imports.insert(imports.end(), { types::anyfunc, limits_no_maximum });
         wmb::append_varuint32(imports, initial_size);
         break;
      case external_kind::Memory:
         imports.push_back(limits_no_maximum);
         wmb::append_varuint32(imports, initial_size);
         break;
      default: imports.insert(imports.end(), { types::i32, immutable }); break;
   }
   append_function_import(imports, "last");
   append_section(wasm, import_section_id, imports);
   return wasm;
}

} // namespace

BACKEND_TEST_CASE("The function import count is stored when the module is loaded", "[import_count]") {
   register_imports();
   constexpr uint32_t argument = 5;
   for (uint32_t imports : import_counts) {
      INFO(imports << " imports");
      std::vector<uint8_t>          wasm = make_module(imports);
      record_host                   host;
      backend<record_rhf, TestType> bkend(wasm, host, &wa);
      const module&                 mod = bkend.get_module();

      // The JIT releases the parsed module's memory; the stored count stays readable.
      CHECK(mod.get_imported_functions_size() == imports);
      if constexpr (TestType::is_jit) {
         REQUIRE(mod.jit_mod != nullptr);
         CHECK(mod.jit_mod->get_imported_functions_size() == imports);
      }

      // Calls dispatch on the count: indices below it are imports, the rest defined functions.
      std::optional<operand_stack_elem> local = bkend.call_with_return(host, "env", "call_local", argument);
      REQUIRE(local.has_value());
      CHECK(local->to_ui32() == argument + local_increment);
      if (imports > 0) {
         std::optional<operand_stack_elem> imported =
               bkend.call_with_return(host, "env", "call_last_import", argument);
         REQUIRE(imported.has_value());
         CHECK(imported->to_ui32() == argument + 1);
         CHECK(host.last == argument);
      }
   }
}

TEST_CASE("The function import count matches on the null backend", "[import_count]") {
   for (uint32_t imports : import_counts) {
      INFO(imports << " imports");
      std::vector<uint8_t>                  wasm = make_module(imports);
      backend<std::nullptr_t, null_backend> bkend(wasm, nullptr);
      CHECK(bkend.get_module().get_imported_functions_size() == imports);
      CHECK(bkend.get_module().import_functions.size() == imports);
   }
}

TEST_CASE("Modules importing a table, memory or global are rejected at load", "[import_count]") {
   for (external_kind kind : { external_kind::Table, external_kind::Memory, external_kind::Global }) {
      INFO("import kind " << static_cast<int>(kind));
      std::vector<uint8_t> wasm = make_mixed_import_module(kind);
      CHECK_THROWS_AS((backend<std::nullptr_t, null_backend>(wasm, nullptr)), wasm_unsupported_import_exception);
   }
}

TEST_CASE("Only function imports are counted", "[import_count]") {
   module mod;
   mod.allocator.use_default_memory();
   const std::array<external_kind, 6> kinds = { external_kind::Function, external_kind::Table,
                                                external_kind::Function, external_kind::Memory,
                                                external_kind::Global,   external_kind::Function };
   mod.imports = guarded_vector<import_entry>{ mod.allocator, kinds.size() };
   for (uint32_t i = 0; i < kinds.size(); ++i)
      mod.imports[i].kind = kinds[i];
   CHECK(module::count_imported_functions(mod.imports) == 3);

   mod.imports = guarded_vector<import_entry>{ mod.allocator, 0 };
   CHECK(module::count_imported_functions(mod.imports) == 0);
}
