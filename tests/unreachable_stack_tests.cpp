#include <sysio/vm/backend.hpp>

#include "utils.hpp"
#include "wasm_module_builder.hpp"
#include <catch2/catch.hpp>

#include <cstdint>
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

/// A module with one `() -> ()` function, exported as "f", whose instructions are `body`.
std::vector<uint8_t> make_module(const std::vector<uint8_t>& body) {
   wmb::module_spec mod;
   mod.types = { { {}, std::nullopt } };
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
