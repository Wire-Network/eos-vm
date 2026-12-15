#include <sysio/vm/backend.hpp>

#include "utils.hpp"
#include "wasm_module_builder.hpp"
#include <catch2/catch.hpp>

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

using namespace sysio::vm;
namespace wmb = wasm_module_builder;

extern wasm_allocator wa;

namespace {

using O = opcodes;

/// Detail of the wasm_interpreter_exception every backend raises for `unreachable`.
constexpr std::string_view unreachable_trap = "unreachable";

/// Records the raw bits of every argument it receives, in call order.
struct operand_host {
   static constexpr uint64_t given_i64 = 0x0123456789abcdefull;

   std::vector<uint64_t> received;
   uint32_t              caught = 0;
   /// What reenter() runs; the `unreachable` trap it raises is caught and counted, anything else propagates.
   std::function<void()> on_reenter;

   void     take_i32(uint32_t value) { received.push_back(value); }
   void     take_i64(uint64_t value) { received.push_back(value); }
   void     take_f32(float value) { received.push_back(bit_cast<uint32_t>(value)); }
   void     take_f64(double value) { received.push_back(bit_cast<uint64_t>(value)); }
   uint64_t give_i64() { return given_i64; }
   void     take_all(uint32_t a, uint64_t b, float c, double d) {
      received.insert(received.end(), { a, b, bit_cast<uint32_t>(c), bit_cast<uint64_t>(d) });
   }
   void reenter() {
      try {
         on_reenter();
      } catch (const wasm_interpreter_exception& e) {
         if (e.detail() != unreachable_trap)
            throw;
         ++caught;
      }
   }
};
using operand_rhf = registered_host_functions<operand_host>;

/// Registers the host functions once for every test in this file.
void register_host_functions() {
   static const bool registered = [] {
      operand_rhf::add<&operand_host::take_i32>("env", "take_i32");
      operand_rhf::add<&operand_host::take_i64>("env", "take_i64");
      operand_rhf::add<&operand_host::take_f32>("env", "take_f32");
      operand_rhf::add<&operand_host::take_f64>("env", "take_f64");
      operand_rhf::add<&operand_host::give_i64>("env", "give_i64");
      operand_rhf::add<&operand_host::take_all>("env", "take_all");
      operand_rhf::add<&operand_host::reenter>("env", "reenter");
      return true;
   }();
   (void)registered;
}

/*
 * The module shape every test uses:
 *
 * types:     0 (i32) -> ()   1 (i64) -> ()   2 (f32) -> ()   3 (f64) -> ()   4 () -> i64   5 () -> ()
 *            6 (i32 i64 f32 f64) -> ()       7 (i32) -> i32
 * functions: 0 env.take_i32  1 env.take_i64  2 env.take_f32  3 env.take_f64  4 env.give_i64  5 env.take_all
 *            6 env.reenter   7 returns_i64: () -> i64        8.. the functions of the test
 * table:     slot 0 returns_i64, slot 1 env.take_i32
 * global 0:  i64 = global_i64                memory: one page
 */
constexpr uint32_t type_i32_param  = 0;
constexpr uint32_t type_i64_param  = 1;
constexpr uint32_t type_f32_param  = 2;
constexpr uint32_t type_f64_param  = 3;
constexpr uint32_t type_i64_result = 4;
constexpr uint32_t type_void       = 5;
constexpr uint32_t type_all_params = 6;
constexpr uint32_t type_i32_to_i32 = 7;

constexpr uint32_t take_i32    = 0;
constexpr uint32_t take_i64    = 1;
constexpr uint32_t take_f32    = 2;
constexpr uint32_t take_f64    = 3;
constexpr uint32_t give_i64    = 4;
constexpr uint32_t take_all    = 5;
constexpr uint32_t reenter     = 6;
constexpr uint32_t returns_i64 = 7;

constexpr uint32_t returns_i64_slot = 0;
constexpr uint32_t take_i32_slot    = 1;

/// Distinct values the tests pass, so an operand taken from the wrong place shows as a wrong value.
constexpr uint32_t i32_value    = 0x89abcdefu;
constexpr uint64_t i64_value    = 0xfedcba9876543210ull;
constexpr uint64_t other_i64    = 0x1122334455667788ull;
constexpr uint32_t f32_bits     = 0x3fc00001u;
constexpr uint64_t f64_bits     = 0x3ff8000000000001ull;
constexpr uint64_t global_i64   = 0x0badc0ffee0ddf00ull;
constexpr uint64_t returned_i64 = 0x5555aaaa3333ccccull;

/// A module of the shape above with `functions` from index 8, exported under their names.
std::vector<uint8_t> make_module(const std::vector<std::pair<std::string, wmb::function>>& functions) {
   wmb::module_spec mod;
   mod.types   = { { { types::i32 }, std::nullopt },
                   { { types::i64 }, std::nullopt },
                   { { types::f32 }, std::nullopt },
                   { { types::f64 }, std::nullopt },
                   { {}, types::i64 },
                   { {}, std::nullopt },
                   { { types::i32, types::i64, types::f32, types::f64 }, std::nullopt },
                   { { types::i32 }, types::i32 } };
   mod.imports = { { "env", "take_i32", type_i32_param },  { "env", "take_i64", type_i64_param },
                   { "env", "take_f32", type_f32_param },  { "env", "take_f64", type_f64_param },
                   { "env", "give_i64", type_i64_result }, { "env", "take_all", type_all_params },
                   { "env", "reenter", type_void } };
   mod.functions    = { { type_i64_result, {},
                         wmb::concat({ wmb::i64_const(static_cast<int64_t>(returned_i64)), { O::end } }) } };
   mod.table        = { returns_i64, take_i32 };
   mod.memory_pages = 1;
   mod.globals      = { { types::i64, false, wmb::i64_const(static_cast<int64_t>(global_i64)) } };
   for (const auto& [name, fn] : functions) {
      mod.exports.push_back({ name, static_cast<uint32_t>(mod.imports.size() + mod.functions.size()) });
      mod.functions.push_back(fn);
   }
   return wmb::build(mod);
}

/// A function of type (f32) -> () with one i64 local: local 0 is the f32 parameter, local 1 the i64 local.
wmb::function body(const std::vector<uint8_t>& code) {
   return { type_f32_param, { { 1, types::i64 } }, wmb::concat({ code, { O::end } }) };
}

std::vector<uint8_t> call_op(uint32_t function) { return wmb::op_index(O::call, function); }

/// True when a module loads on backend `Impl`.
template <typename Impl>
bool loads(std::vector<uint8_t> wasm) {
   try {
      backend<std::nullptr_t, Impl> bkend(wasm, &wa);
      return true;
   } catch (const wasm_parse_exception&) { return false; }
}

/// A host call whose operand comes from one source: a module that loads, one that differs only in the operand's type,
/// and the raw bits the host function receives when the loading one runs, unless its call is unreachable.
struct operand_case {
   const char*             source;
   std::vector<uint8_t>    valid;
   std::vector<uint8_t>    wrong_type;
   std::optional<uint64_t> received;
};

std::vector<operand_case> operand_cases() {
   const std::vector<uint8_t> i32     = wmb::i32_const(static_cast<int32_t>(i32_value));
   const std::vector<uint8_t> i64     = wmb::i64_const(static_cast<int64_t>(i64_value));
   const std::vector<uint8_t> other   = wmb::i64_const(static_cast<int64_t>(other_i64));
   const std::vector<uint8_t> i32_one = wmb::i32_const(1);
   const std::vector<uint8_t> address = wmb::i32_const(0);
   const std::vector<uint8_t> f64     = wmb::f64_const(f64_bits);
   // Two nested blocks; br_table with index 1 takes the default label, the outer block, with i64 as its value.
   auto br_table_body = [&](uint8_t block_type, const std::vector<uint8_t>& fallthrough) {
      return wmb::concat({ { O::block, block_type, O::block, block_type }, i64, i32_one,
                           { O::br_table, 0x01, 0x00, 0x01, O::end, O::drop }, fallthrough, { O::end } });
   };
   return {
      { "a constant", wmb::concat({ i64, call_op(take_i64) }), wmb::concat({ i64, call_op(take_i32) }), i64_value },
      { "the operand stack", wmb::concat({ i32, call_op(take_i32) }), call_op(take_i32), i32_value },
      { "a parameter", wmb::concat({ wmb::op_index(O::get_local, 0), call_op(take_f32) }),
        wmb::concat({ wmb::op_index(O::get_local, 0), call_op(take_i32) }), f32_bits },
      { "a local",
        wmb::concat({ i64, wmb::op_index(O::set_local, 1), wmb::op_index(O::get_local, 1), call_op(take_i64) }),
        wmb::concat({ i64, wmb::op_index(O::set_local, 1), wmb::op_index(O::get_local, 1), call_op(take_i32) }),
        i64_value },
      { "tee_local", wmb::concat({ i64, wmb::op_index(O::tee_local, 1), call_op(take_i64) }),
        wmb::concat({ i64, wmb::op_index(O::tee_local, 1), call_op(take_i32) }), i64_value },
      { "a global", wmb::concat({ wmb::op_index(O::get_global, 0), call_op(take_i64) }),
        wmb::concat({ wmb::op_index(O::get_global, 0), call_op(take_i32) }), global_i64 },
      { "a load",
        wmb::concat({ address, wmb::i32_const(static_cast<int32_t>(f32_bits)), wmb::memory_op(O::i32_store, 2, 0),
                      address, wmb::memory_op(O::f32_load, 2, 0), call_op(take_f32) }),
        wmb::concat({ address, wmb::i32_const(static_cast<int32_t>(f32_bits)), wmb::memory_op(O::i32_store, 2, 0),
                      address, wmb::memory_op(O::f32_load, 2, 0), call_op(take_i32) }),
        f32_bits },
      { "a conversion", wmb::concat({ i32, { O::i64_extend_u_i32 }, call_op(take_i64) }),
        wmb::concat({ i32, { O::i64_extend_u_i32 }, call_op(take_i32) }), i32_value },
      { "a reinterpretation", wmb::concat({ f64, { O::i64_reinterpret_f64 }, call_op(take_i64) }),
        wmb::concat({ f64, { O::i64_reinterpret_f64 }, call_op(take_f64) }), f64_bits },
      { "a comparison", wmb::concat({ i64, i64, { O::i64_eq }, call_op(take_i32) }),
        wmb::concat({ i64, i64, { O::i64_eq }, call_op(take_i64) }), 1 },
      { "a host function's result", wmb::concat({ call_op(give_i64), call_op(take_i64) }),
        wmb::concat({ call_op(give_i64), call_op(take_i32) }), operand_host::given_i64 },
      { "a function's result", wmb::concat({ call_op(returns_i64), call_op(take_i64) }),
        wmb::concat({ call_op(returns_i64), call_op(take_i32) }), returned_i64 },
      { "a call_indirect result",
        wmb::concat({ wmb::i32_const(returns_i64_slot), wmb::op_index(O::call_indirect, type_i64_result), { 0x00 },
                      call_op(take_i64) }),
        wmb::concat({ wmb::i32_const(returns_i64_slot), wmb::op_index(O::call_indirect, type_i64_result), { 0x00 },
                      call_op(take_i32) }),
        returned_i64 },
      { "a block result", wmb::concat({ { O::block, types::i64 }, i64, { O::end }, call_op(take_i64) }),
        wmb::concat({ { O::block, types::i64 }, i64, { O::end }, call_op(take_i32) }), i64_value },
      { "a loop result", wmb::concat({ { O::loop, types::i64 }, i64, { O::end }, call_op(take_i64) }),
        wmb::concat({ { O::loop, types::i64 }, i64, { O::end }, call_op(take_i32) }), i64_value },
      { "a branch value",
        wmb::concat({ { O::block, types::i64 }, i64, wmb::op_index(O::br, 0), { O::end }, call_op(take_i64) }),
        wmb::concat({ { O::block, types::i32 }, i64, wmb::op_index(O::br, 0), { O::end }, call_op(take_i32) }),
        i64_value },
      { "a br_if value",
        wmb::concat({ { O::block, types::i64 }, i64, i32_one, wmb::op_index(O::br_if, 0), { O::drop }, other,
                      { O::end }, call_op(take_i64) }),
        wmb::concat({ { O::block, types::i32 }, i64, i32_one, wmb::op_index(O::br_if, 0), { O::drop }, i32,
                      { O::end }, call_op(take_i32) }),
        i64_value },
      { "a br_table value", wmb::concat({ br_table_body(types::i64, other), call_op(take_i64) }),
        wmb::concat({ br_table_body(types::i32, i32), call_op(take_i32) }), i64_value },
      { "the arms of an if",
        wmb::concat({ i32_one, { O::if_, types::i64 }, i64, { O::else_ }, other, { O::end }, call_op(take_i64) }),
        wmb::concat({ i32_one, { O::if_, types::i32 }, i32, { O::else_ }, other, { O::end }, call_op(take_i32) }),
        i64_value },
      { "select", wmb::concat({ i64, other, i32_one, { O::select }, call_op(take_i64) }),
        wmb::concat({ i32, other, i32_one, { O::select }, call_op(take_i32) }), i64_value },
      { "an enclosing block", wmb::concat({ { O::block, types::pseudo }, i32, call_op(take_i32), { O::end } }),
        wmb::concat({ i32, { O::block, types::pseudo }, call_op(take_i32), { O::end, O::drop } }), i32_value },
      { "unreachable code", wmb::concat({ { O::unreachable }, i32, call_op(take_i32) }),
        wmb::concat({ { O::unreachable }, i64, call_op(take_i32) }), std::nullopt },
   };
}

/// The raw bits the host functions receive while the function exported as "f" in `wasm` runs on backend `Impl`.
template <typename Impl>
std::vector<uint64_t> received_on(std::vector<uint8_t> wasm) {
   operand_host               host;
   backend<operand_rhf, Impl> bkend(wasm, host, &wa);
   bkend.call(host, "env", "f", bit_cast<float>(f32_bits));
   return host.received;
}

} // namespace

TEST_CASE("A host call whose operand could have another type is rejected at load", "[host_call_operands]") {
   for (const operand_case& c : operand_cases()) {
      INFO("operand from " << c.source);
      const std::vector<uint8_t> valid      = make_module({ { "f", body(c.valid) } });
      const std::vector<uint8_t> wrong_type = make_module({ { "f", body(c.wrong_type) } });
      CHECK(loads<null_backend>(valid));
      CHECK_FALSE(loads<null_backend>(wrong_type));
      CHECK(loads<interpreter>(valid));
      CHECK_FALSE(loads<interpreter>(wrong_type));
#if SYS_VM_HAS_JIT_BACKEND
      CHECK(loads<jit>(valid));
      CHECK_FALSE(loads<jit>(wrong_type));
#endif
   }
}

TEST_CASE("Every reachable host call receives the same operand on every backend", "[host_call_operands]") {
   register_host_functions();
   for (const operand_case& c : operand_cases()) {
      if (!c.received)
         continue;
      INFO("operand from " << c.source);
      const std::vector<uint8_t>  wasm        = make_module({ { "f", body(c.valid) } });
      const std::vector<uint64_t> expected    = { *c.received };
      const std::vector<uint64_t> interpreted = received_on<interpreter>(wasm);
      CHECK(interpreted == expected);
#if SYS_VM_HAS_JIT_BACKEND
      const std::vector<uint64_t> compiled = received_on<jit>(wasm);
      CHECK(compiled == expected);
      CHECK(compiled == interpreted);
#endif
   }
}

BACKEND_TEST_CASE("A host call in unreachable code never runs", "[host_call_operands]") {
   register_host_functions();
   // Each function leaves before a host call that validation accepts with no operands.
   const std::vector<uint8_t> unchecked_call = call_op(take_i32);
   std::vector<uint8_t>       wasm           = make_module({
         { "after_unreachable", body(wmb::concat({ { O::unreachable }, unchecked_call })) },
         { "after_br", body(wmb::concat({ { O::block, types::pseudo }, wmb::op_index(O::br, 0), unchecked_call,
                                          { O::end } })) },
         { "after_br_table", body(wmb::concat({ { O::block, types::pseudo }, wmb::i32_const(0),
                                                { O::br_table, 0x00, 0x00 }, unchecked_call, { O::end } })) },
         { "after_return", body(wmb::concat({ { O::return_ }, unchecked_call })) },
         { "reachable", body(wmb::concat({ wmb::i32_const(1), unchecked_call })) },
   });
   operand_host                   host;
   backend<operand_rhf, TestType> bkend(wasm, host, &wa);
   constexpr float                argument = 0;

   CHECK_THROWS_AS(bkend.call(host, "env", "after_unreachable", argument), wasm_interpreter_exception);
   CHECK_NOTHROW(bkend.call(host, "env", "after_br", argument));
   CHECK_NOTHROW(bkend.call(host, "env", "after_br_table", argument));
   CHECK_NOTHROW(bkend.call(host, "env", "after_return", argument));
   CHECK(host.received.empty());

   CHECK_NOTHROW(bkend.call(host, "env", "reachable", argument));
   CHECK(host.received == std::vector<uint64_t>{ 1 });
}

BACKEND_TEST_CASE("call_indirect reaches a host function only with its exact type", "[host_call_operands]") {
   register_host_functions();
   // Each function calls table slot take_i32_slot, which holds env.take_i32: (i32) -> ().
   auto indirect = [](const std::vector<uint8_t>& operands, uint32_t type, const std::vector<uint8_t>& after) {
      return body(wmb::concat({ operands, wmb::i32_const(take_i32_slot), wmb::op_index(O::call_indirect, type),
                                { 0x00 }, after }));
   };
   constexpr uint32_t   value = 42;
   std::vector<uint8_t> wasm  = make_module({
         { "same_type", indirect(wmb::i32_const(value), type_i32_param, {}) },
         { "other_param", indirect(wmb::i64_const(value), type_i64_param, {}) },
         { "other_result", indirect(wmb::i32_const(value), type_i32_to_i32, { O::drop }) },
         { "no_param", indirect({}, type_void, {}) },
   });
   operand_host                   host;
   backend<operand_rhf, TestType> bkend(wasm, host, &wa);
   constexpr float                argument = 0;

   for (const char* name : { "other_param", "other_result", "no_param" }) {
      INFO(name);
      CHECK_THROWS_AS(bkend.call(host, "env", name, argument), wasm_interpreter_exception);
   }
   CHECK(host.received.empty());
   CHECK_NOTHROW(bkend.call(host, "env", "same_type", argument));
   CHECK(host.received == std::vector<uint64_t>{ value });
}

BACKEND_TEST_CASE("Host functions receive operands of every value type", "[host_call_operands]") {
   register_host_functions();
   // take_all(i32 from a branch value, i64 from select, f32 from a parameter, f64 from a load of a stored value)
   const std::vector<uint8_t> code = wmb::concat({
         { O::block, types::i32 }, wmb::i32_const(static_cast<int32_t>(i32_value)), wmb::op_index(O::br, 0),
         { O::end },
         wmb::i64_const(0), wmb::i64_const(static_cast<int64_t>(i64_value)), wmb::i32_const(0), { O::select },
         wmb::op_index(O::get_local, 0),
         wmb::i32_const(0), wmb::f64_const(f64_bits), wmb::memory_op(O::f64_store, 0, 0),
         wmb::i32_const(0), wmb::memory_op(O::f64_load, 0, 0),
         call_op(take_all),
         call_op(give_i64), call_op(take_i64),
   });
   std::vector<uint8_t>           wasm = make_module({ { "f", body(code) } });
   operand_host                   host;
   backend<operand_rhf, TestType> bkend(wasm, host, &wa);

   CHECK_NOTHROW(bkend.call(host, "env", "f", bit_cast<float>(f32_bits)));
   CHECK(host.received ==
         std::vector<uint64_t>{ i32_value, i64_value, f32_bits, f64_bits, operand_host::given_i64 });
}

BACKEND_TEST_CASE("A host call after a trapped nested call receives its operands", "[host_call_operands]") {
   register_host_functions();
   constexpr uint32_t value = 7;
   // trapper pushes operands of other types, then traps; outer leaves `value` on the stack across the reentry.
   std::vector<uint8_t> wasm = make_module({
         { "trapper", body(wmb::concat({ wmb::i64_const(1), wmb::f64_const(0), { O::unreachable } })) },
         { "outer", body(wmb::concat({ wmb::i32_const(value), call_op(reenter), call_op(take_i32) })) },
   });
   operand_host                   host;
   backend<operand_rhf, TestType> bkend(wasm, host, &wa);
   constexpr float                argument = 0;
   host.on_reenter = [&]() { bkend.call(host, "env", "trapper", argument); };

   CHECK_NOTHROW(bkend.call(host, "env", "outer", argument));
   CHECK(host.caught == 1);
   CHECK(host.received == std::vector<uint64_t>{ value });
}
