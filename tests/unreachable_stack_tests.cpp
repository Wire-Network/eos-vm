#include <sysio/vm/backend.hpp>

#include "utils.hpp"
#include "wasm_module_builder.hpp"
#include <catch2/catch.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace sysio::vm;
namespace wmb = wasm_module_builder;

extern wasm_allocator wa;

/// Expands a validation test across every backend, the null backend included.
#if SYS_VM_HAS_JIT_BACKEND
#   define VALIDATION_TEST_CASE(name, tags) TEMPLATE_TEST_CASE(name, tags, null_backend, interpreter, jit)
#else
#   define VALIDATION_TEST_CASE(name, tags) TEMPLATE_TEST_CASE(name, tags, null_backend, interpreter)
#endif

namespace {

/// The stack limit nodeop applies: 8192 bytes of locals and operands.
struct stack_limit_options {
   static constexpr std::uint32_t max_func_local_bytes = 8192;
};

/// Number of i32 operands that fill the stack limit exactly.
constexpr uint32_t i32_operands_at_limit = 2048;

const std::vector<uint8_t> i32_zero = wmb::i32_const(0);

/// A module with one `() -> result` function, exported as "f", whose instructions are `body`.
std::vector<uint8_t> make_module(const std::vector<uint8_t>& body, std::optional<uint8_t> result = std::nullopt) {
   wmb::module_spec mod;
   mod.types = { { {}, result } };
   mod.functions.push_back({ 0, {}, body });
   mod.exports.push_back({ "f", 0 });
   return wmb::build(mod);
}

/// Parses `wasm` with backend `Impl` and `Options`; true when the module is accepted.
template <typename Impl, typename Options>
bool validates(std::vector<uint8_t> wasm) {
   try {
      backend<std::nullptr_t, Impl, Options> bkend(wasm, nullptr);
      return true;
   } catch (const wasm_parse_exception&) { return false; }
}

/// `count` i32 operands pushed and then dropped.
std::vector<uint8_t> push_and_drop(uint32_t count) {
   return wmb::concat({ wmb::repeat(i32_zero, count), wmb::repeat({ opcodes::drop }, count) });
}

/// A pair of instructions that each end reachable code.
struct starter_pair {
   const char* description;
   std::vector<uint8_t>  first;
   std::vector<uint8_t>  second;
};

std::vector<starter_pair> starter_pairs() {
   using O = opcodes;
   return {
      { "unreachable; unreachable", { O::unreachable }, { O::unreachable } },
      { "br; br", { O::br, 0 }, { O::br, 0 } },
      { "return; return", { O::return_ }, { O::return_ } },
      { "unreachable; br_table", { O::unreachable }, { O::br_table, 0, 0 } },
      { "br; unreachable", { O::br, 0 }, { O::unreachable } },
      { "return; br", { O::return_ }, { O::br, 0 } },
   };
}

/// A structured instruction holding the starters.
struct construct {
   const char* description;
   std::vector<uint8_t>  open;
};

std::vector<construct> constructs() {
   using O             = opcodes;
   const uint8_t empty = types::pseudo;
   return {
      { "block", { O::block, empty } },
      { "loop", { O::loop, empty } },
      { "if", wmb::concat({ i32_zero, { O::if_, empty } }) },
      { "else", wmb::concat({ i32_zero, { O::if_, empty, O::else_ } }) },
   };
}

} // namespace

VALIDATION_TEST_CASE("The stack limit holds after repeated unreachable starters", "[unreachable_stack]") {
   using options = stack_limit_options;
   for (const construct& c : constructs()) {
      for (const starter_pair& starters : starter_pairs()) {
         INFO(starters.description << " in " << c.description);
         const std::vector<uint8_t> double_starter =
               wmb::concat({ c.open, starters.first, starters.second, { opcodes::end } });
         const std::vector<uint8_t> single_starter = wmb::concat({ c.open, starters.first, { opcodes::end } });

         // Control: after one starter the limit holds.
         CHECK_FALSE(validates<TestType, options>(
               make_module(wmb::concat(
                     { single_starter, push_and_drop(i32_operands_at_limit + 1), { opcodes::end } }))));
         CHECK(validates<TestType, options>(
               make_module(wmb::concat({ single_starter, push_and_drop(i32_operands_at_limit), { opcodes::end } }))));

         // After two starters, it holds the same way.
         CHECK_FALSE(validates<TestType, options>(
               make_module(wmb::concat(
                     { double_starter, push_and_drop(i32_operands_at_limit + 1), { opcodes::end } }))));
         CHECK(validates<TestType, options>(
               make_module(wmb::concat({ double_starter, push_and_drop(i32_operands_at_limit), { opcodes::end } }))));

         // Operands of the unreachable code itself are not counted.
         const std::vector<uint8_t> dead_operands = wmb::concat(
               { c.open, starters.first, starters.second, push_and_drop(2 * i32_operands_at_limit), { opcodes::end } });
         CHECK(validates<TestType, options>(make_module(wmb::concat({ dead_operands, { opcodes::end } }))));
      }
   }
}

VALIDATION_TEST_CASE("The stack limit counts only the operands a branch keeps", "[unreachable_stack]") {
   using O                = opcodes;
   using options          = stack_limit_options;
   const uint8_t  empty   = types::pseudo;
   const uint32_t dropped = 2000;
   // dropped + after operands exceed the limit only when the operands the branch drops are still counted.
   const uint32_t after = 49;

   struct dropping_end {
      const char* description;
      std::vector<uint8_t>  instructions;
   };
   const std::vector<dropping_end> ends = {
      { "br", { O::br, 0 } },
      { "br_table", wmb::concat({ i32_zero, { O::br_table, 0, 0 } }) },
      { "return", { O::return_ } },
      { "unreachable", { O::unreachable } },
   };
   for (const dropping_end& e : ends) {
      INFO(e.description);
      const std::vector<uint8_t> dropping_block =
            wmb::concat({ { O::block, empty }, wmb::repeat(i32_zero, dropped), e.instructions, { O::end } });
      CHECK(validates<TestType, options>(
            make_module(wmb::concat({ dropping_block, push_and_drop(after), { O::end } }))));
      // The limit still applies to what follows.
      CHECK_FALSE(validates<TestType, options>(
            make_module(wmb::concat({ dropping_block, push_and_drop(i32_operands_at_limit + 1), { O::end } }))));
   }

   // A branch that keeps its block's result: the result is counted, the rest is not.
   const std::vector<uint8_t> result_block = wmb::concat(
         { { O::block, types::i32 }, wmb::repeat(i32_zero, dropped), { O::br, 0, O::end } });
   CHECK(validates<TestType, options>(
         make_module(wmb::concat({ result_block, push_and_drop(i32_operands_at_limit - 1), { O::drop, O::end } }))));
   CHECK_FALSE(validates<TestType, options>(
         make_module(wmb::concat({ result_block, push_and_drop(i32_operands_at_limit), { O::drop, O::end } }))));

   // Without the branch, the operands are live together and exceed the limit.
   CHECK_FALSE(validates<TestType, options>(make_module(
         wmb::concat({ wmb::repeat(i32_zero, dropped), push_and_drop(after), wmb::repeat({ O::drop }, dropped),
                       { O::end } }))));
}

BACKEND_TEST_CASE("Operands of unreachable code do not count toward the maximum stack", "[unreachable_stack]") {
   using O = opcodes;
   const uint32_t dead_operands = 100000;
   const uint32_t live_operands = 5;

   {
      std::vector<uint8_t> wasm =
            make_module(wmb::concat({ { O::unreachable }, push_and_drop(dead_operands), { O::end } }));
      backend<std::nullptr_t, TestType> bkend(wasm, &wa);
      CHECK(bkend.get_module().maximum_stack == 0);
      CHECK_THROWS_AS(bkend("env", "f"), wasm_interpreter_exception);
   }
   {
      std::vector<uint8_t> wasm = make_module(wmb::concat({ push_and_drop(live_operands), { O::unreachable },
                                                            push_and_drop(dead_operands), { O::end } }));
      backend<std::nullptr_t, TestType> bkend(wasm, &wa);
      CHECK(bkend.get_module().maximum_stack == live_operands);
      CHECK_THROWS_AS(bkend("env", "f"), wasm_interpreter_exception);
   }
   {
      // A block opened in unreachable code is unreachable too.
      std::vector<uint8_t> wasm = make_module(wmb::concat({ { O::unreachable, O::block, types::pseudo },
                                                            push_and_drop(dead_operands), { O::end, O::end } }));
      backend<std::nullptr_t, TestType> bkend(wasm, &wa);
      CHECK(bkend.get_module().maximum_stack == 0);
      CHECK_THROWS_AS(bkend("env", "f"), wasm_interpreter_exception);
   }
}

namespace {

/// A stack limit of `Bytes` bytes.
template <std::uint32_t Bytes>
struct byte_limit_options {
   static constexpr std::uint32_t max_func_local_bytes = Bytes;
};

} // namespace

VALIDATION_TEST_CASE("A result that no path delivers does not count toward the stack", "[unreachable_stack]") {
   using O           = opcodes;
   const uint8_t i64 = types::i64;
   // One i32 operand fits, an i64 does not.
   using four_bytes = byte_limit_options<4>;
   struct shape {
      const char*            description;
      std::optional<uint8_t> result;
      std::vector<uint8_t>   body;
      /// Operands that count: none, or the i32 condition of an if or br_if.
      uint32_t               maximum_stack;
   };
   const std::vector<uint8_t> condition = wmb::i32_const(0);
   // None delivers its result: each traps or branches back to a loop, or ends with a nested result no path delivers.
   const std::vector<shape> trapping = {
      { "a function whose body traps", i64, { O::unreachable, O::end }, 0 },
      { "a block whose body traps", std::nullopt, { O::block, i64, O::unreachable, O::end, O::drop, O::end }, 0 },
      { "a loop whose body traps", std::nullopt, { O::loop, i64, O::unreachable, O::end, O::drop, O::end }, 0 },
      { "an if whose arms trap", std::nullopt,
        wmb::concat({ condition, { O::if_, i64, O::unreachable, O::else_, O::unreachable, O::end, O::drop, O::end } }),
        1 },
      { "a block whose only branch is unreachable", std::nullopt,
        wmb::concat({ { O::block, i64, O::unreachable }, wmb::i64_const(0), { O::br, 0, O::end, O::drop, O::end } }),
        0 },
      { "a loop whose only branch goes back to the loop", std::nullopt,
        wmb::concat({ { O::loop, i64 }, condition, { O::br_if, 0, O::unreachable, O::end, O::drop, O::end } }), 1 },
      { "a block that ends with a block whose body traps", std::nullopt,
        { O::block, i64, O::block, i64, O::unreachable, O::end, O::end, O::drop, O::end }, 0 },
      { "a block that ends with a loop whose body traps", std::nullopt,
        { O::block, i64, O::loop, i64, O::unreachable, O::end, O::end, O::drop, O::end }, 0 },
      { "a block that ends with an if whose arms trap", std::nullopt,
        wmb::concat({ { O::block, i64 }, condition,
                      { O::if_, i64, O::unreachable, O::else_, O::unreachable, O::end, O::end, O::drop, O::end } }),
        1 },
      { "an if whose first arm ends with a block whose body traps, and whose second arm traps", std::nullopt,
        wmb::concat({ condition, { O::if_, i64, O::block, i64, O::unreachable, O::end, O::else_, O::unreachable,
                                   O::end, O::drop, O::end } }),
        1 },
      { "three blocks that each end with the next, the innermost trapping", std::nullopt,
        { O::block, i64, O::block, i64, O::block, i64, O::unreachable, O::end, O::end, O::end, O::drop, O::end }, 0 },
      { "a block whose branch carries a nested result no path delivers", std::nullopt,
        { O::block, i64, O::block, i64, O::unreachable, O::end, O::br, 0, O::end, O::drop, O::end }, 0 },
   };
   for (const shape& s : trapping) {
      INFO(s.description);
      std::vector<uint8_t> wasm = make_module(s.body, s.result);
      CHECK(validates<TestType, four_bytes>(wasm));
      backend<std::nullptr_t, TestType> bkend(wasm, nullptr);
      CHECK(bkend.get_module().maximum_stack == s.maximum_stack);
   }

   // A result some path delivers counts, whether it falls through or a branch carries it.
   struct delivered_shape {
      const char*          description;
      std::vector<uint8_t> body;
   };
   const std::vector<delivered_shape> delivered = {
      { "a block that falls through", wmb::concat({ { O::block, i64 }, wmb::i64_const(0), { O::end } }) },
      { "a block a branch leaves", wmb::concat({ { O::block, i64 }, wmb::i64_const(0), { O::br, 0, O::end } }) },
      { "a block a conditional branch leaves",
        wmb::concat(
              { { O::block, i64 }, wmb::i64_const(0), wmb::i32_const(1), { O::br_if, 0, O::unreachable, O::end } }) },
      { "a block that ends with a block that falls through",
        wmb::concat({ { O::block, i64, O::block, i64 }, wmb::i64_const(0), { O::end, O::end } }) },
      { "a block that ends with a loop that falls through",
        wmb::concat({ { O::block, i64, O::loop, i64 }, wmb::i64_const(0), { O::end, O::end } }) },
      { "a block that ends with an if whose second arm falls through",
        wmb::concat({ { O::block, i64 }, wmb::i32_const(0), { O::if_, i64, O::unreachable, O::else_ },
                      wmb::i64_const(0), { O::end, O::end } }) },
      { "three blocks that each end with the next, the innermost falling through",
        wmb::concat(
              { { O::block, i64, O::block, i64, O::block, i64 }, wmb::i64_const(0), { O::end, O::end, O::end } }) },
      { "a block a branch from a nested block leaves",
        wmb::concat({ { O::block, i64, O::block, types::pseudo }, wmb::i64_const(0), { O::br, 1, O::end, O::unreachable,
                                                                                        O::end } }) },
      { "a block a br_table leaves",
        wmb::concat({ { O::block, i64 }, wmb::i64_const(0), wmb::i32_const(0), { O::br_table, 0, 0, O::end } }) },
      { "an if whose first arm falls through",
        wmb::concat({ wmb::i32_const(0), { O::if_, i64 }, wmb::i64_const(0), { O::else_, O::unreachable, O::end } }) },
      { "an if whose second arm falls through",
        wmb::concat({ wmb::i32_const(0), { O::if_, i64, O::unreachable, O::else_ }, wmb::i64_const(0), { O::end } }) },
      { "a loop that falls through", wmb::concat({ { O::loop, i64 }, wmb::i64_const(0), { O::end } }) },
   };
   for (const delivered_shape& d : delivered) {
      INFO(d.description);
      // The delivered result and one more i64 are live together: 16 bytes.
      const std::vector<uint8_t> body = wmb::concat({ d.body, wmb::i64_const(0), { O::drop, O::drop, O::end } });
      CHECK(validates<TestType, byte_limit_options<16>>(make_module(body)));
      CHECK_FALSE(validates<TestType, byte_limit_options<15>>(make_module(body)));
   }
}
