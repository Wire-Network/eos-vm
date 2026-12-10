#include <sysio/vm/backend.hpp>
#include <sysio/vm/watchdog.hpp>

#include "utils.hpp"
#include "wasm_module_builder.hpp"
#include <catch2/catch.hpp>

#include <chrono>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

using namespace sysio::vm;
namespace wmb = wasm_module_builder;

namespace {

/// Calls each fan_out frame makes to the next level, in straight-line code.
constexpr uint32_t fan_out_calls = 1000;
/// Export names: binary(n) and fan_out(n) count the leaves of a call tree of depth n.
constexpr const char* binary_export  = "binary";
constexpr const char* fan_out_export = "fan_out";
/// Depths whose call trees end quickly (2^10 and 1000^2 leaves), and depths whose call trees never end.
constexpr uint32_t binary_short_depth   = 10;
constexpr uint32_t fan_out_short_depth  = 2;
constexpr uint32_t binary_endless_depth = 64;
constexpr uint32_t fan_out_endless_depth = 10;
/// Deadline of the endless runs, and the most a run may take to stop after it.
constexpr std::chrono::milliseconds deadline{ 50 };
constexpr std::chrono::seconds      stop_limit{ 5 };
/// Deadline of the short runs, far past their run time.
constexpr std::chrono::seconds short_run_deadline{ 60 };

/// Builds a module of two (i32) -> i32 functions whose bodies have no branch instruction, only `if` and calls:
/// - binary(n) returns 1 when n is 0, else binary(n - 1) + binary(n - 1);
/// - fan_out(n) returns 1 when n is 0, else the sum of `fan_out_calls` calls to fan_out(n - 1).
std::vector<uint8_t> make_call_tree_module() {
   using O                         = opcodes;
   constexpr uint32_t counter_type = 0;
   constexpr uint32_t binary       = 0;
   constexpr uint32_t fan_out      = 1;
   const std::vector<uint8_t> decrement = { O::get_local, 0x00, O::i32_const, 0x01, O::i32_sub };

   auto tree_body = [&](uint32_t self, uint32_t calls) {
      const std::vector<uint8_t> call = wmb::concat({ decrement, wmb::op_index(O::call, self) });
      return wmb::concat({ { O::get_local, 0x00, O::if_, types::i32 }, call,
                           wmb::repeat(wmb::concat({ call, { O::i32_add } }), calls - 1), { O::else_ },
                           wmb::i32_const(1), { O::end, O::end } });
   };
   return wmb::build({ .types     = { { { types::i32 }, types::i32 } },
                       .functions = { { counter_type, {}, tree_body(binary, 2) },
                                      { counter_type, {}, tree_body(fan_out, fan_out_calls) } },
                       .exports   = { { binary_export, binary }, { fan_out_export, fan_out } } });
}

} // namespace

BACKEND_TEST_CASE("Calls without branches run to completion before the deadline", "[watchdog_interrupt]") {
   backend<std::nullptr_t, TestType> bkend(make_call_tree_module(), get_wasm_allocator());
   std::optional<operand_stack_elem> binary_leaves;
   std::optional<operand_stack_elem> fan_out_leaves;
   bkend.timed_run(watchdog{ short_run_deadline }, [&]() {
      binary_leaves  = bkend.call_with_return("env", binary_export, binary_short_depth);
      fan_out_leaves = bkend.call_with_return("env", fan_out_export, fan_out_short_depth);
   });
   REQUIRE(binary_leaves);
   CHECK(binary_leaves->to_ui32() == (1u << binary_short_depth));
   REQUIRE(fan_out_leaves);
   CHECK(fan_out_leaves->to_ui32() == fan_out_calls * fan_out_calls);
}

BACKEND_TEST_CASE("Calls without branches stop at the deadline", "[watchdog_interrupt][timing]") {
   backend<std::nullptr_t, TestType> bkend(make_call_tree_module(), get_wasm_allocator());
   for (const auto& [name, depth] : { std::pair{ binary_export, binary_endless_depth },
                                      std::pair{ fan_out_export, fan_out_endless_depth } }) {
      INFO(name);
      const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
      CHECK_THROWS_AS(bkend.timed_run(watchdog{ deadline }, [&]() { bkend.call("env", name, depth); }),
                      timeout_exception);
      CHECK(std::chrono::steady_clock::now() - start < stop_limit);
   }
}
