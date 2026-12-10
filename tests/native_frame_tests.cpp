#include <sysio/vm/backend.hpp>

#include "utils.hpp"
#include "wasm_module_builder.hpp"
#include <catch2/catch.hpp>

#include <cstdint>
#include <optional>
#include <type_traits>
#include <vector>

using namespace sysio::vm;
namespace wmb = wasm_module_builder;

namespace {

/// Declared-local counts around the bound both JITs enforce: the largest accepted and the smallest rejected.
constexpr uint32_t largest_accepted_local_count  = 0x0fffffff;
constexpr uint32_t smallest_rejected_local_count = 0x10000000;
/// A declared-local count whose AArch64 frame, 8 bytes per local plus three hidden slots, is exactly 2^32 bytes.
constexpr uint32_t frame_wrapping_local_count = 0x1ffffffd;

/// Builds a () -> () function that declares `local_count` i32 locals and does nothing.
std::vector<uint8_t> make_locals_module(uint32_t local_count) {
   return wmb::build({ .types = { { {}, std::nullopt } },
                       .functions = { { 0, { { local_count, types::i32 } }, { opcodes::end } } } });
}

/// Parses `wasm` with backend `Impl`; true when the module compiles.
template <typename Impl>
bool compiles(std::vector<uint8_t> wasm) {
   try {
      backend<std::nullptr_t, Impl> bkend(wasm, get_wasm_allocator());
      return true;
   } catch (const sysio::vm::exception&) { return false; }
}

/// Parameters of the wide recursive functions: one counter and `wide_param_count - 1` passed through.
constexpr uint32_t wide_param_count = 2000;
/// Locals of the recursive function that keeps a large frame.
constexpr uint32_t many_local_count = 4000;
/// Deepest recursion within the default call-depth limit of 251 frames: the entry function, then counter + 1 calls.
constexpr uint32_t deepest_counter = 249;
/// Value of passed-through argument `i`.
int32_t wide_argument(uint32_t i) { return static_cast<int32_t>(i * 3 + 1); }

/// Export names of the recursion modules.
constexpr const char* wide_direct_export   = "wide_direct";
constexpr const char* wide_indirect_export = "wide_indirect";
constexpr const char* many_locals_export   = "many_locals";
/// Value the many-locals recursion returns at its deepest frame.
constexpr int64_t many_locals_result = 77;

/// Counter decrement shared by the recursive functions: `get_local 0; i32.const 1; i32.sub`.
const std::vector<uint8_t> decrement = { opcodes::get_local, 0x00, opcodes::i32_const, 0x01, opcodes::i32_sub };

/// Builds the wide recursion module. Its frames hold no locals, so the parameters dominate the native stack:
/// - wide_direct(n, a1..a1999) returns a1999 when n is 0, else wide_direct(n - 1, a1..a1999) by a direct call;
/// - wide_indirect(n, a1..a1999) does the same through call_indirect (table index 1);
/// - the exports call them with the counter and `wide_argument` values.
std::vector<uint8_t> make_wide_recursion_module() {
   using O                                     = opcodes;
   constexpr uint32_t wide_type                 = 0; ///< (i32 x wide_param_count) -> i32
   constexpr uint32_t counter_type              = 1; ///< (i32) -> i32
   constexpr uint32_t wide_direct               = 0;
   constexpr uint32_t wide_indirect             = 1;
   constexpr uint32_t wide_indirect_table_index = 1;
   const std::vector<uint8_t> call_indirect_wide = { O::call_indirect, static_cast<uint8_t>(wide_type), 0x00 };

   std::vector<uint8_t> pass_through;
   std::vector<uint8_t> arguments;
   for (uint32_t i = 1; i < wide_param_count; ++i) {
      const std::vector<uint8_t> get   = wmb::op_index(O::get_local, i);
      const std::vector<uint8_t> value = wmb::i32_const(wide_argument(i));
      pass_through.insert(pass_through.end(), get.begin(), get.end());
      arguments.insert(arguments.end(), value.begin(), value.end());
   }
   auto wide_body = [&](const std::vector<uint8_t>& call) {
      return wmb::concat({ { O::get_local, 0x00, O::if_, types::i32 }, decrement, pass_through, call, { O::else_ },
                           wmb::op_index(O::get_local, wide_param_count - 1), { O::end, O::end } });
   };
   const std::vector<uint8_t> select_indirect = wmb::i32_const(wide_indirect_table_index);

   return wmb::build(
         { .types     = { { std::vector<uint8_t>(wide_param_count, types::i32), types::i32 },
                          { { types::i32 }, types::i32 } },
           .functions = { { wide_type, {}, wide_body(wmb::op_index(O::call, wide_direct)) },
                          { wide_type, {}, wide_body(wmb::concat({ select_indirect, call_indirect_wide })) },
                          { counter_type, {},
                            wmb::concat({ { O::get_local, 0x00 }, arguments, wmb::op_index(O::call, wide_direct),
                                          { O::end } }) },
                          { counter_type, {},
                            wmb::concat({ { O::get_local, 0x00 }, arguments, select_indirect, call_indirect_wide,
                                          { O::end } }) } },
           .table     = { wide_direct, wide_indirect },
           .exports   = { { wide_direct_export, 2 }, { wide_indirect_export, 3 } } });
}

/// Builds the many-locals module: many_locals(n) declares `many_local_count` i64 locals, sets the last one, and
/// returns it when n is 0, else many_locals(n - 1). The export calls it with the counter.
std::vector<uint8_t> make_many_locals_module() {
   using O                         = opcodes;
   constexpr uint32_t counter_type = 0; ///< (i32) -> i64
   constexpr uint32_t many_locals  = 0;
   constexpr uint32_t last_local   = many_local_count; // after the counter

   return wmb::build(
         { .types     = { { { types::i32 }, types::i64 } },
           .functions = { { counter_type, { { many_local_count, types::i64 } },
                            wmb::concat({ wmb::i64_const(many_locals_result), wmb::op_index(O::set_local, last_local),
                                          { O::get_local, 0x00, O::if_, types::i64 }, decrement,
                                          wmb::op_index(O::call, many_locals), { O::else_ },
                                          wmb::op_index(O::get_local, last_local), { O::end, O::end } }) },
                          { counter_type, {},
                            wmb::concat(
                                  { { O::get_local, 0x00 }, wmb::op_index(O::call, many_locals), { O::end } }) } },
           .exports   = { { many_locals_export, 1 } } });
}

/// Locals of the function whose frame setup spans many timeout polls: its probes and zeroing each run in chunks.
constexpr uint32_t polled_frame_local_count = 2100000;
/// Locals the zeroing check reads and then dirties: every `zeroing_sample_stride`-th one and the last.
constexpr uint32_t zeroing_sample_stride = 1000;
/// Value the zeroing check leaves in the locals it reads.
constexpr int64_t dirty_local_value = 0x55;
/// Export of the module that calls the zeroing check twice at the same depth and returns the second sum.
constexpr const char* zeroed_twice_export = "zeroed_twice";

/// Calls at most this deep, so the native stack budget of the huge frame stays small.
struct shallow_call_options {
   static constexpr std::uint32_t max_call_depth = 2;
};

/// Builds a module whose () -> i64 function declares `polled_frame_local_count` i64 locals, returns the sum of the
/// sampled ones, and sets them to `dirty_local_value`; the export calls it twice and returns the second sum.
std::vector<uint8_t> make_polled_frame_module() {
   using O = opcodes;
   std::vector<uint32_t> samples;
   for (uint32_t i = 0; i < polled_frame_local_count; i += zeroing_sample_stride)
      samples.push_back(i);
   samples.push_back(polled_frame_local_count - 1);

   std::vector<uint8_t> check = wmb::i64_const(0);
   for (uint32_t local : samples) {
      const std::vector<uint8_t> add = wmb::concat({ wmb::op_index(O::get_local, local), { O::i64_add } });
      check.insert(check.end(), add.begin(), add.end());
   }
   for (uint32_t local : samples) {
      const std::vector<uint8_t> dirty =
            wmb::concat({ wmb::i64_const(dirty_local_value), wmb::op_index(O::set_local, local) });
      check.insert(check.end(), dirty.begin(), dirty.end());
   }
   check.push_back(O::end);
   return wmb::build({ .types     = { { {}, types::i64 } },
                       .functions = { { 0, { { polled_frame_local_count, types::i64 } }, check },
                                      { 0, {}, { O::call, 0x00, O::drop, O::call, 0x00, O::end } } },
                       .exports   = { { zeroed_twice_export, 1 } } });
}

} // namespace

BACKEND_TEST_CASE("A frame whose setup spans many timeout polls starts its locals at zero", "[native_frame]") {
   backend<std::nullptr_t, TestType, shallow_call_options> bkend(make_polled_frame_module(), get_wasm_allocator());
   const std::optional<operand_stack_elem> sum = bkend.call_with_return("env", zeroed_twice_export);
   REQUIRE(sum);
   CHECK(sum->to_i64() == 0);
}

BACKEND_TEST_CASE("Functions with too many locals for a JIT frame are rejected by every JIT", "[native_frame]") {
   CHECK(compiles<TestType>(make_locals_module(largest_accepted_local_count)));
   // The interpreter keeps locals on its operand stack and builds no native frame, so it accepts these modules; a
   // call would then fail allocating the locals.
   CHECK(compiles<TestType>(make_locals_module(smallest_rejected_local_count)) == !TestType::is_jit);
   CHECK(compiles<TestType>(make_locals_module(frame_wrapping_local_count)) == !TestType::is_jit);
}

BACKEND_TEST_CASE("Recursion through wide signatures and large frames reaches the call-depth limit",
                  "[native_frame]") {
   // The JITs count calls; the interpreter reports the same limit from its bounded call stack.
   using depth_trap = std::conditional_t<TestType::is_jit, wasm_interpreter_exception, wasm_vector_oob_exception>;
   backend<std::nullptr_t, TestType> wide(make_wide_recursion_module(), get_wasm_allocator());
   for (const char* name : { wide_direct_export, wide_indirect_export }) {
      INFO(name);
      const std::optional<operand_stack_elem> deepest = wide.call_with_return("env", name, deepest_counter);
      REQUIRE(deepest);
      CHECK(deepest->to_i32() == wide_argument(wide_param_count - 1));
      CHECK_THROWS_AS(wide.call("env", name, deepest_counter + 1), depth_trap);
   }
   backend<std::nullptr_t, TestType> many_locals(make_many_locals_module(), get_wasm_allocator());
   const std::optional<operand_stack_elem> deepest = many_locals.call_with_return("env", many_locals_export,
                                                                                    deepest_counter);
   REQUIRE(deepest);
   CHECK(deepest->to_i64() == many_locals_result);
   CHECK_THROWS_AS(many_locals.call("env", many_locals_export, deepest_counter + 1), depth_trap);
}
