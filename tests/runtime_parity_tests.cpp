#include <sysio/vm/backend.hpp>
#include <sysio/vm/watchdog.hpp>

#include "utils.hpp"
#include "wasm_module_builder.hpp"
#include <catch2/catch.hpp>

#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

using namespace sysio::vm;
namespace wmb = wasm_module_builder;

extern wasm_allocator wa;

namespace {

/// Raw bits of a value returned by a call.
uint64_t raw_bits(const std::optional<operand_stack_elem>& value) {
   REQUIRE(value.has_value());
   return visit(overloaded{ [](const i32_const_t& v) -> uint64_t { return v.data.ui; },
                            [](const i64_const_t& v) -> uint64_t { return v.data.ui; },
                            [](const f32_const_t& v) -> uint64_t { return v.data.ui; },
                            [](const f64_const_t& v) -> uint64_t { return v.data.ui; },
                            [](const auto&) -> uint64_t { return 0; } },
                *value);
}

/// A store, the load that reads its bytes back zero-extended, the value type both use, and the stored value.
struct store_case {
   const char* name;
   uint8_t     store;
   uint8_t     load;
   uint8_t     value_type;
   uint64_t    value;
   uint64_t    expected;
};

std::vector<store_case> store_cases() {
   using O = opcodes;
   return {
      { "i32.store", O::i32_store, O::i32_load, types::i32, 0x89abcdefu, 0x89abcdefu },
      { "i64.store", O::i64_store, O::i64_load, types::i64, 0x0123456789abcdefull, 0x0123456789abcdefull },
      { "f32.store", O::f32_store, O::i32_load, types::f32, 0x3fc00001u, 0x3fc00001u },
      { "f64.store", O::f64_store, O::i64_load, types::f64, 0x3ff8000000000001ull, 0x3ff8000000000001ull },
      { "i32.store8", O::i32_store8, O::i32_load8_u, types::i32, 0x89abcdefu, 0xefu },
      { "i32.store16", O::i32_store16, O::i32_load16_u, types::i32, 0x89abcdefu, 0xcdefu },
      { "i64.store8", O::i64_store8, O::i64_load8_u, types::i64, 0x0123456789abcdefull, 0xefu },
      { "i64.store16", O::i64_store16, O::i64_load16_u, types::i64, 0x0123456789abcdefull, 0xcdefu },
      { "i64.store32", O::i64_store32, O::i64_load32_u, types::i64, 0x0123456789abcdefull, 0x89abcdefu },
   };
}

/// The value type `load` produces.
uint8_t loaded_type(const store_case& c) {
   return c.load == opcodes::i32_load || c.load == opcodes::i32_load8_u || c.load == opcodes::i32_load16_u
                ? types::i32
                : types::i64;
}

/// A constant of `type` with raw bits `bits`.
std::vector<uint8_t> constant(uint8_t type, uint64_t bits) {
   switch (type) {
      case types::i32: return wmb::i32_const(static_cast<int32_t>(bits));
      case types::i64: return wmb::i64_const(static_cast<int64_t>(bits));
      case types::f32: return wmb::f32_const(static_cast<uint32_t>(bits));
      default: return wmb::f64_const(bits);
   }
}

#ifdef SYS_VM_SOFTFLOAT
/// A float operation, the raw bits of its operands, and the NaN bits it returns.
struct nan_case {
   const char*           name;
   uint8_t               op;
   uint8_t               operand_type;
   uint8_t               result_type;
   std::vector<uint64_t> operands;
   uint64_t              expected;
};

/// Invalid operations, which return the default NaN, and operations on NaN operands, which return the first operand
/// quieted.
std::vector<nan_case> nan_cases() {
   using O = opcodes;
   constexpr uint64_t f32_inf         = 0x7f800000u;
   constexpr uint64_t f32_minus_one   = 0xbf800000u;
   constexpr uint64_t f32_default_nan = 0xffc00000u;
   constexpr uint64_t f64_inf         = 0x7ff0000000000000ull;
   constexpr uint64_t f64_minus_one   = 0xbff0000000000000ull;
   constexpr uint64_t f64_default_nan = 0xfff8000000000000ull;
   return {
      { "f32 0/0", O::f32_div, types::f32, types::f32, { 0, 0 }, f32_default_nan },
      { "f32 inf-inf", O::f32_sub, types::f32, types::f32, { f32_inf, f32_inf }, f32_default_nan },
      { "f32 0*inf", O::f32_mul, types::f32, types::f32, { 0, f32_inf }, f32_default_nan },
      { "f32 sqrt(-1)", O::f32_sqrt, types::f32, types::f32, { f32_minus_one }, f32_default_nan },
      { "f32 quiet+signaling", O::f32_add, types::f32, types::f32, { 0x7fc00001u, 0x7f800002u }, 0x7fc00001u },
      { "f32 signaling+quiet", O::f32_add, types::f32, types::f32, { 0x7f800001u, 0x7fc00002u }, 0x7fc00001u },
      { "f64 0/0", O::f64_div, types::f64, types::f64, { 0, 0 }, f64_default_nan },
      { "f64 inf-inf", O::f64_sub, types::f64, types::f64, { f64_inf, f64_inf }, f64_default_nan },
      { "f64 0*inf", O::f64_mul, types::f64, types::f64, { 0, f64_inf }, f64_default_nan },
      { "f64 sqrt(-1)", O::f64_sqrt, types::f64, types::f64, { f64_minus_one }, f64_default_nan },
      { "f64 quiet+signaling", O::f64_add, types::f64, types::f64, { 0x7ff8000000000001ull, 0x7ff0000000000002ull },
        0x7ff8000000000001ull },
      { "f64 signaling+quiet", O::f64_add, types::f64, types::f64, { 0x7ff0000000000001ull, 0x7ff8000000000002ull },
        0x7ff8000000000001ull },
      { "f64.promote/f32", O::f64_promote_f32, types::f32, types::f64, { 0x7f800001u }, 0x7ff8000020000000ull },
      { "f32.demote/f64", O::f32_demote_f64, types::f64, types::f32, { 0xfff0000020000000ull }, 0xffc00001u },
   };
}
#endif

/// Pages of linear memory that reach the address 2^31 used by the large-offset stores.
constexpr uint32_t large_offset_pages = 32769;
/// A static offset with the top bit of its 32 bits set.
constexpr uint32_t large_offset = 0x80000000u;

/// A watchdog that fires when the test calls fire(), on the calling thread.
class manual_watchdog {
 public:
   class guard {
    public:
      explicit guard(manual_watchdog& wd) : _wd(wd) {}
      guard(const guard&)            = delete;
      guard& operator=(const guard&) = delete;
      ~guard() { _wd._callback = nullptr; }

    private:
      manual_watchdog& _wd;
   };

   template <typename F>
   [[nodiscard]] guard scoped_run(F&& callback) {
      _callback = std::forward<F>(callback);
      return guard(*this);
   }

   /// Runs the callback of the timed_run in progress.
   void fire() { _callback(); }

 private:
   std::function<void()> _callback;
};

} // namespace

// Commits about 2 GiB of memory, so CTest runs it alone (tests/CMakeLists.txt).
BACKEND_TEST_CASE("Stores with a static offset of 2^31 store their value", "[runtime_parity][large_memory][timing]") {
   wmb::module_spec mod;
   mod.memory_pages = large_offset_pages;
   for (const store_case& c : store_cases()) {
      // () -> loaded type: store c.value at 0 + large_offset, then load it back from there.
      mod.types.push_back({ {}, loaded_type(c) });
      mod.functions.push_back({ static_cast<uint32_t>(mod.types.size() - 1), {},
                                wmb::concat({ wmb::i32_const(0), constant(c.value_type, c.value),
                                              wmb::memory_op(c.store, 0, large_offset), wmb::i32_const(0),
                                              wmb::memory_op(c.load, 0, large_offset), { opcodes::end } }) });
      mod.exports.push_back({ c.name, static_cast<uint32_t>(mod.functions.size() - 1) });
   }
   std::vector<uint8_t> wasm = wmb::build(mod);

   // Its own allocator, so the 2 GiB the test touches are released when it ends.
   wasm_allocator                    large_memory;
   backend<std::nullptr_t, TestType> bkend(wasm, &large_memory);
   for (const store_case& c : store_cases()) {
      INFO(c.name);
      CHECK(raw_bits(bkend.call_with_return("env", c.name)) == c.expected);
   }
}

#ifdef SYS_VM_SOFTFLOAT
BACKEND_TEST_CASE("Float operations return the same NaN bits on every backend and architecture", "[runtime_parity]") {
   wmb::module_spec mod;
   for (const nan_case& c : nan_cases()) {
      mod.types.push_back({ {}, c.result_type });
      std::vector<uint8_t> body;
      for (uint64_t bits : c.operands) body = wmb::concat({ body, constant(c.operand_type, bits) });
      mod.functions.push_back({ static_cast<uint32_t>(mod.types.size() - 1), {},
                                wmb::concat({ body, { c.op, opcodes::end } }) });
      mod.exports.push_back({ c.name, static_cast<uint32_t>(mod.functions.size() - 1) });
   }
   std::vector<uint8_t> wasm = wmb::build(mod);

   backend<std::nullptr_t, TestType> bkend(wasm, &wa);
   for (const nan_case& c : nan_cases()) {
      INFO(c.name);
      CHECK(raw_bits(bkend.call_with_return("env", c.name)) == c.expected);
   }
}
#endif

BACKEND_TEST_CASE("i32 results of globals and memory helpers have zero upper bits", "[runtime_parity]") {
   using O = opcodes;
   wmb::module_spec mod;
   mod.memory_pages = 1;
   mod.types        = { { {}, types::i64 } };
   // i32 global holding -1 and f32 global holding the bits 0xffffffff.
   mod.globals = { { types::i32, true, wmb::i32_const(-1) }, { types::f32, true, wmb::f32_const(0xffffffffu) } };
   // i64.extend_u/i32 and i32.reinterpret/f32 keep the operand's bits, so each export returns the raw slot.
   mod.functions = {
      { 0, {}, wmb::concat({ wmb::op_index(O::get_global, 0), { O::i64_extend_u_i32, O::end } }) },
      { 0, {},
        wmb::concat({ wmb::op_index(O::get_global, 1), { O::i32_reinterpret_f32, O::i64_extend_u_i32, O::end } }) },
      { 0, {}, wmb::concat({ wmb::i32_const(0x10000), { O::grow_memory, 0x00, O::i64_extend_u_i32, O::end } }) },
      { 0, {}, { O::current_memory, 0x00, O::i64_extend_u_i32, O::end } },
   };
   mod.exports = { { "global_i32", 0 }, { "global_f32", 1 }, { "failed_grow", 2 }, { "size", 3 } };
   std::vector<uint8_t> wasm = wmb::build(mod);

   backend<std::nullptr_t, TestType> bkend(wasm, &wa);
   CHECK(raw_bits(bkend.call_with_return("env", "global_i32")) == 0xffffffffull);
   CHECK(raw_bits(bkend.call_with_return("env", "global_f32")) == 0xffffffffull);
   CHECK(raw_bits(bkend.call_with_return("env", "failed_grow")) == 0xffffffffull);
   CHECK(raw_bits(bkend.call_with_return("env", "size")) == 1);
}

BACKEND_TEST_CASE("Integer division traps raise the same exception on every backend", "[runtime_parity]") {
   using O = opcodes;
   struct division {
      const char* name;
      uint8_t     opcode;
      uint8_t     type;
   };
   const std::vector<division> divisions = {
      { "i32.div_s", O::i32_div_s, types::i32 }, { "i32.div_u", O::i32_div_u, types::i32 },
      { "i32.rem_s", O::i32_rem_s, types::i32 }, { "i32.rem_u", O::i32_rem_u, types::i32 },
      { "i64.div_s", O::i64_div_s, types::i64 }, { "i64.div_u", O::i64_div_u, types::i64 },
      { "i64.rem_s", O::i64_rem_s, types::i64 }, { "i64.rem_u", O::i64_rem_u, types::i64 },
   };
   wmb::module_spec mod;
   mod.types = { { { types::i32, types::i32 }, types::i32 }, { { types::i64, types::i64 }, types::i64 } };
   for (const division& d : divisions) {
      mod.functions.push_back({ d.type == types::i32 ? 0u : 1u, {},
                                wmb::concat({ wmb::op_index(O::get_local, 0), wmb::op_index(O::get_local, 1),
                                              { d.opcode, O::end } }) });
      mod.exports.push_back({ d.name, static_cast<uint32_t>(mod.functions.size() - 1) });
   }
   std::vector<uint8_t> wasm = wmb::build(mod);

   backend<std::nullptr_t, TestType> bkend(wasm, &wa);
   for (const division& d : divisions) {
      INFO(d.name);
      if (d.type == types::i32) {
         CHECK_THROWS_AS(bkend.call("env", d.name, uint32_t{ 1 }, uint32_t{ 0 }), wasm_interpreter_exception);
      } else {
         CHECK_THROWS_AS(bkend.call("env", d.name, uint64_t{ 1 }, uint64_t{ 0 }), wasm_interpreter_exception);
      }
   }
   const uint32_t i32_min = static_cast<uint32_t>(std::numeric_limits<int32_t>::min());
   const uint64_t i64_min = static_cast<uint64_t>(std::numeric_limits<int64_t>::min());
   const uint32_t i32_minus_one = std::numeric_limits<uint32_t>::max();
   const uint64_t i64_minus_one = std::numeric_limits<uint64_t>::max();
   CHECK_THROWS_AS(bkend.call("env", "i32.div_s", i32_min, i32_minus_one), wasm_interpreter_exception);
   CHECK_THROWS_AS(bkend.call("env", "i64.div_s", i64_min, i64_minus_one), wasm_interpreter_exception);
   // The remainder of the same division is defined.
   CHECK(raw_bits(bkend.call_with_return("env", "i32.rem_s", i32_min, i32_minus_one)) == 0);
   CHECK(raw_bits(bkend.call_with_return("env", "i64.rem_s", i64_min, i64_minus_one)) == 0);
}

BACKEND_TEST_CASE("Executing a function that does not exist throws on every backend", "[runtime_parity]") {
   wmb::module_spec mod;
   mod.types     = { { {}, std::nullopt } };
   mod.functions = { { 0, {}, { opcodes::end } } };
   mod.exports   = { { "exists", 0 } };
   std::vector<uint8_t> wasm = wmb::build(mod);

   backend<std::nullptr_t, TestType> bkend(wasm, &wa);
   CHECK_NOTHROW(bkend("env", "exists"));
   CHECK_THROWS_AS(bkend("env", "nope"), wasm_interpreter_exception);
   CHECK_THROWS_AS(bkend.call(static_cast<std::nullptr_t*>(nullptr), uint32_t{ 1 }), wasm_interpreter_exception);
}

BACKEND_TEST_CASE("popcnt gives the same count on every backend", "[runtime_parity][popcnt]") {
   using O = opcodes;
   wmb::module_spec mod;
   mod.types     = { { { types::i32 }, types::i32 }, { { types::i64 }, types::i64 } };
   mod.functions = {
      { 0, {}, wmb::concat({ wmb::op_index(O::get_local, 0), { O::i32_popcnt, O::end } }) },
      { 1, {}, wmb::concat({ wmb::op_index(O::get_local, 0), { O::i64_popcnt, O::end } }) },
   };
   mod.exports = { { "i32.popcnt", 0 }, { "i64.popcnt", 1 } };
   std::vector<uint8_t> wasm = wmb::build(mod);

   backend<std::nullptr_t, TestType> bkend(wasm, &wa);
   const std::vector<std::pair<uint32_t, uint64_t>> i32_cases = {
      { 0u, 0 }, { 0xffffffffu, 32 }, { 0x80000001u, 2 }, { 0x12345678u, 13 }
   };
   for (const auto& [value, count] : i32_cases)
      CHECK(raw_bits(bkend.call_with_return("env", "i32.popcnt", value)) == count);
   const std::vector<std::pair<uint64_t, uint64_t>> i64_cases = {
      { 0ull, 0 }, { ~0ull, 64 }, { 0x8000000000000001ull, 2 }, { 0x123456789abcdef0ull, 32 }
   };
   for (const auto& [value, count] : i64_cases)
      CHECK(raw_bits(bkend.call_with_return("env", "i64.popcnt", value)) == count);
}

BACKEND_TEST_CASE("A trap raised after the watchdog fires is reported as a timeout", "[runtime_parity]") {
   struct timeout_host;
   using rhf_t     = registered_host_functions<timeout_host>;
   using backend_t = backend<rhf_t, TestType>;
   struct timeout_host {
      manual_watchdog wd;
      /// Fires the watchdog, then fails the way a host function or trap does.
      void fire_then_trap() {
         wd.fire();
         throw wasm_interpreter_exception{ "trap after the watchdog fired" };
      }
      /// Fails without firing the watchdog.
      void trap() { throw wasm_interpreter_exception{ "trap before the watchdog fired" }; }
   };
   rhf_t::template add<&timeout_host::fire_then_trap>("env", "fire_then_trap");
   rhf_t::template add<&timeout_host::trap>("env", "trap");

   wmb::module_spec mod;
   mod.types     = { { {}, std::nullopt } };
   mod.imports   = { { "env", "fire_then_trap", 0 }, { "env", "trap", 0 } };
   mod.functions = { { 0, {}, { opcodes::call, 0, opcodes::end } }, { 0, {}, { opcodes::call, 1, opcodes::end } } };
   mod.exports   = { { "fire_then_trap", 2 }, { "trap", 3 } };
   std::vector<uint8_t> wasm = wmb::build(mod);

   timeout_host host;
   backend_t    bkend(wasm, host, &wa);
   auto         fire_then_trap = [&]() { bkend.call(host, "env", "fire_then_trap"); };
   auto         trap           = [&]() { bkend.call(host, "env", "trap"); };
   CHECK_THROWS_AS(bkend.timed_run(host.wd, fire_then_trap), timeout_exception);
   // Without the watchdog firing, the trap is reported as it is.
   CHECK_THROWS_AS(bkend.timed_run(host.wd, trap), wasm_interpreter_exception);
   // The module still runs after the timeout.
   CHECK_THROWS_AS(bkend.timed_run(null_watchdog(), trap), wasm_interpreter_exception);
}
