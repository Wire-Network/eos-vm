#include <sysio/vm/backend.hpp>

#include "utils.hpp"
#include "wasm_module_builder.hpp"
#include <catch2/catch.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace sysio::vm;
namespace wmb = wasm_module_builder;

namespace {

/// `get_local 0; drop` pairs in a far body: about 1.1 MiB of AArch64 code, past the 1 MiB reach of B.cond and
/// CBZ/CBNZ.
constexpr uint32_t far_body_pairs = 70000;
/// Labels of the br_table whose table and cases outgrow B.cond reach, and of the one whose function can outgrow B
/// reach, so its table holds offsets and its branches are long.
constexpr uint32_t wide_table_labels = 140000;
constexpr uint32_t huge_table_labels = 1100000;
/// Dead calls to an eight-parameter function, about 147 MiB of AArch64 code, past the 128 MiB reach of BL.
constexpr uint32_t filler_calls       = 1000000;
constexpr uint32_t filler_callee_params = 8;

/// Results of the far-branch functions.
constexpr int64_t taken_result     = 5;
constexpr int64_t not_taken_result = 6;
constexpr int32_t inner_label_result = 10;
constexpr int32_t outer_label_result = 20;
constexpr int64_t near_target_result = 7;
constexpr int64_t far_target_result  = 99;
/// Iterations of the far loop.
constexpr int32_t far_loop_iterations = 3;

/// Export names.
constexpr const char* far_if_export        = "far_if";
constexpr const char* far_br_if_export     = "far_br_if";
constexpr const char* far_loop_export      = "far_loop";
constexpr const char* wide_table_export    = "wide_table";
constexpr const char* huge_table_export    = "huge_table";
constexpr const char* forward_call_export  = "forward_call";
constexpr const char* backward_call_export = "backward_call";

/// `far_body_pairs` copies of `get_local 0; drop`.
std::vector<uint8_t> far_body() {
   return wmb::repeat({ opcodes::get_local, 0x00, opcodes::drop }, far_body_pairs);
}

/// Builds the module of branches over far bodies:
/// - far_if(c) returns `taken_result` through an if whose then-body is far, or `not_taken_result` through its else;
/// - far_br_if(c) returns `taken_result` through a br_if past a far body, or `not_taken_result` after it;
/// - far_loop(n) runs a far loop body n times, branching back with br_if, and returns the count of runs.
std::vector<uint8_t> make_far_branch_module() {
   using O                         = opcodes;
   constexpr uint32_t counter_type = 0; ///< (i32) -> i64
   const std::vector<uint8_t> body = far_body();
   const std::vector<uint8_t> far_if =
         wmb::concat({ { O::get_local, 0x00, O::if_, types::i64 }, body, wmb::i64_const(taken_result), { O::else_ },
                       wmb::i64_const(not_taken_result), { O::end, O::end } });
   const std::vector<uint8_t> far_br_if =
         wmb::concat({ { O::block, types::i64 }, wmb::i64_const(taken_result), { O::get_local, 0x00, O::br_if, 0x00,
                                                                                 O::drop },
                       body, wmb::i64_const(not_taken_result), { O::end, O::end } });
   // Local 1 counts the runs; local 0 counts down.
   const std::vector<uint8_t> far_loop =
         wmb::concat({ { O::loop, types::pseudo }, body,
                       { O::get_local, 0x01, O::i64_const, 0x01, O::i64_add, O::set_local, 0x01, O::get_local, 0x00,
                         O::i32_const, 0x01, O::i32_sub, O::tee_local, 0x00, O::br_if, 0x00, O::end, O::get_local,
                         0x01, O::end } });
   return wmb::build({ .types     = { { { types::i32 }, types::i64 } },
                       .functions = { { counter_type, {}, far_if },
                                      { counter_type, {}, far_br_if },
                                      { counter_type, { { 1, types::i64 } }, far_loop } },
                       .exports   = { { far_if_export, 0 }, { far_br_if_export, 1 }, { far_loop_export, 2 } } });
}

/// Label of br_table case `i`: odd cases leave both blocks.
uint8_t table_label(uint32_t i) { return i % 2; }

/// Builds a (i32) -> i32 function body: a br_table of `labels` cases (label `table_label(i)`, default 0) inside two
/// blocks, returning `inner_label_result` after the inner block and `outer_label_result` after the outer one.
std::vector<uint8_t> table_body(uint32_t labels) {
   using O                       = opcodes;
   std::vector<uint8_t> br_table = { O::block, types::pseudo, O::block, types::pseudo, O::get_local, 0x00,
                                     O::br_table };
   wmb::append_varuint32(br_table, labels);
   for (uint32_t i = 0; i < labels; ++i)
      br_table.push_back(table_label(i));
   br_table.push_back(0x00);
   return wmb::concat({ br_table, { O::end }, wmb::i32_const(inner_label_result),
                        { O::return_, O::end }, wmb::i32_const(outer_label_result), { O::end } });
}

/// Builds the module of the two br_tables.
std::vector<uint8_t> make_table_module() {
   return wmb::build({ .types     = { { { types::i32 }, types::i32 } },
                       .functions = { { 0, {}, table_body(wide_table_labels) },
                                      { 0, {}, table_body(huge_table_labels) } },
                       .exports   = { { wide_table_export, 0 }, { huge_table_export, 1 } } });
}

/// Expected result of a br_table function for selector `i` of a table of `labels` cases.
int32_t table_result(uint32_t labels, uint32_t i) {
   return (i < labels && table_label(i) == 1) ? outer_label_result : inner_label_result;
}

/// Builds the module of calls across a filler function of `filler_calls` dead calls:
/// - near_target returns `near_target_result` and lies before the filler;
/// - forward_call calls far_target, which lies after the filler;
/// - far_target returns `far_target_result`;
/// - backward_call, after the filler, calls near_target.
std::vector<uint8_t> make_far_call_module() {
   using O                          = opcodes;
   constexpr uint32_t result_type   = 0; ///< () -> i64
   constexpr uint32_t void_type     = 1; ///< () -> ()
   constexpr uint32_t wide_type     = 2; ///< (i32 x filler_callee_params) -> ()
   constexpr uint32_t near_target   = 0;
   constexpr uint32_t forward_call  = 1;
   constexpr uint32_t far_target    = 3;
   constexpr uint32_t backward_call = 4;
   constexpr uint32_t wide_callee   = 5;
   const std::vector<uint8_t> dead_calls = wmb::repeat(wmb::op_index(O::call, wide_callee), filler_calls);
   const std::vector<uint8_t> filler     = wmb::concat({ { O::unreachable }, dead_calls, { O::end } });
   return wmb::build(
         { .types     = { { {}, types::i64 },
                          { {}, std::nullopt },
                          { std::vector<uint8_t>(filler_callee_params, types::i32), std::nullopt } },
           .functions = { { result_type, {}, wmb::concat({ wmb::i64_const(near_target_result), { O::end } }) },
                          { result_type, {}, wmb::concat({ wmb::op_index(O::call, far_target), { O::end } }) },
                          { void_type, {}, filler },
                          { result_type, {}, wmb::concat({ wmb::i64_const(far_target_result), { O::end } }) },
                          { result_type, {}, wmb::concat({ wmb::op_index(O::call, near_target), { O::end } }) },
                          { wide_type, {}, { O::end } } },
           .exports   = { { forward_call_export, forward_call }, { backward_call_export, backward_call } } });
}

/// Dead calls in each function of the dense module, and the locals of each: more than 4095 slots, so the AArch64 JIT
/// reaches its call arguments through offsets of more than one instruction.
constexpr uint32_t dense_calls  = 4000;
constexpr uint32_t dense_locals = 8200;
/// Parameters of the wide import: past the AArch64 JIT's unrolled argument staging, which then stages them in a loop.
constexpr uint32_t dense_wide_params = 512;
/// Parameters of the widest import: in a frame of `dense_locals`, every immediate of its call takes its longest form.
constexpr uint32_t dense_widest_params = 8193;
/// Nops in each of the two fillers of the dense module, which put the far callee past BL reach.
constexpr uint32_t dense_filler_nops = 600000;
/// Export names of the dense module.
constexpr const char* dense_host_call_export               = "dense_host_call";
constexpr const char* dense_wide_host_call_export          = "dense_wide_host_call";
constexpr const char* dense_widest_host_call_export        = "dense_widest_host_call";
constexpr const char* dense_widest_host_call_result_export = "dense_widest_host_call_result";
constexpr const char* dense_far_call_export                = "dense_far_call";
constexpr const char* dense_call_indirect_export           = "dense_call_indirect";

/// Builds the shapes with the most AArch64 code per byte of WASM measured, each a function that starts with
/// unreachable and then makes `dense_calls` dead calls:
/// - dense_host_call: of an import with eight parameters (96 bytes of code per WASM byte);
/// - dense_wide_host_call: of an import with `dense_wide_params` parameters (138);
/// - dense_widest_host_call: of an import with `dense_widest_params` parameters (142);
/// - dense_widest_host_call_result: of such an import with a result, which the next call takes as its last argument
///   (144, the most of any WASM byte);
/// - dense_far_call: of a function with eight parameters past BL reach, so every call is long (90);
/// - dense_call_indirect: of a function with eight parameters through the table (73).
std::vector<uint8_t> make_dense_module() {
   using O                          = opcodes;
   constexpr uint32_t void_type     = 0; ///< () -> ()
   constexpr uint32_t wide_type     = 1; ///< (i32 x filler_callee_params) -> ()
   constexpr uint32_t wider_type    = 2; ///< (i32 x dense_wide_params) -> ()
   constexpr uint32_t widest_type   = 3; ///< (i32 x dense_widest_params) -> ()
   constexpr uint32_t result_type   = 4; ///< (i32 x dense_widest_params) -> i32
   constexpr uint32_t wide_import   = 0;
   constexpr uint32_t wider_import  = 1;
   constexpr uint32_t widest_import = 2;
   constexpr uint32_t result_import = 3;
   constexpr uint32_t far_callee    = 12;
   const std::vector<uint8_t> filler =
         wmb::concat({ std::vector<uint8_t>(dense_filler_nops, O::nop), { O::end } });
   auto dense = [](const std::vector<uint8_t>& call) {
      return wmb::concat({ { O::unreachable }, wmb::repeat(call, dense_calls), { O::end } });
   };
   // Each call pops the previous call's result, then reaches the polymorphic base of the dead code.
   const std::vector<uint8_t> dense_chain = wmb::concat(
         { { O::unreachable }, wmb::repeat(wmb::op_index(O::call, result_import), dense_calls), { O::drop, O::end } });
   const std::vector<std::pair<uint32_t, uint8_t>> locals = { { dense_locals, types::i32 } };
   return wmb::build(
         { .types     = { { {}, std::nullopt },
                          { std::vector<uint8_t>(filler_callee_params, types::i32), std::nullopt },
                          { std::vector<uint8_t>(dense_wide_params, types::i32), std::nullopt },
                          { std::vector<uint8_t>(dense_widest_params, types::i32), std::nullopt },
                          { std::vector<uint8_t>(dense_widest_params, types::i32), types::i32 } },
           .imports   = { { "env", "wide", wide_type },
                          { "env", "wider", wider_type },
                          { "env", "widest", widest_type },
                          { "env", "widest_result", result_type } },
           .functions = { { void_type, locals, dense(wmb::op_index(O::call, wide_import)) },
                          { void_type, locals, dense(wmb::op_index(O::call, wider_import)) },
                          { void_type, locals, dense(wmb::op_index(O::call, widest_import)) },
                          { void_type, locals, dense_chain },
                          { void_type, locals, dense(wmb::op_index(O::call, far_callee)) },
                          { void_type, locals, dense({ O::call_indirect, wide_type, 0x00 }) },
                          { void_type, {}, filler },
                          { void_type, {}, filler },
                          { wide_type, {}, { O::end } } },
           .table     = { far_callee },
           .exports   = { { dense_host_call_export, 4 },
                          { dense_wide_host_call_export, 5 },
                          { dense_widest_host_call_export, 6 },
                          { dense_widest_host_call_result_export, 7 },
                          { dense_far_call_export, 8 },
                          { dense_call_indirect_export, 9 } } });
}

/// Nops in the body of the long-body module: 7.5 MiB, whose AArch64 code bound exceeds the 1 GiB a module's code
/// allocator holds, although the nops emit no code.
constexpr uint32_t long_body_nops = 7864320;
/// Export of the long-body module, and the value it returns.
constexpr const char* long_body_export = "long_body";
constexpr int32_t     long_body_result = 7;

/// Builds a module whose only function is `long_body_nops` nops and then returns `long_body_result`.
std::vector<uint8_t> make_long_body_module() {
   using O = opcodes;
   return wmb::build({ .types     = { { {}, types::i32 } },
                       .functions = { { 0, {},
                                        wmb::concat({ std::vector<uint8_t>(long_body_nops, O::nop),
                                                      wmb::i32_const(long_body_result), { O::end } }) } },
                       .exports   = { { long_body_export, 0 } } });
}

} // namespace

BACKEND_TEST_CASE("Conditional branches over more than 1 MiB of code run", "[branch_reach]") {
   backend<std::nullptr_t, TestType> bkend(make_far_branch_module(), get_wasm_allocator());
   for (const char* name : { far_if_export, far_br_if_export }) {
      INFO(name);
      const std::optional<operand_stack_elem> taken     = bkend.call_with_return("env", name, int32_t{ 1 });
      const std::optional<operand_stack_elem> not_taken = bkend.call_with_return("env", name, int32_t{ 0 });
      REQUIRE(taken);
      REQUIRE(not_taken);
      CHECK(taken->to_i64() == taken_result);
      CHECK(not_taken->to_i64() == not_taken_result);
   }
   const std::optional<operand_stack_elem> runs =
         bkend.call_with_return("env", far_loop_export, far_loop_iterations);
   REQUIRE(runs);
   CHECK(runs->to_i64() == far_loop_iterations);
}

BACKEND_TEST_CASE("A br_table whose cases span more than 1 MiB or 128 MiB of bound runs", "[branch_reach]") {
   backend<std::nullptr_t, TestType> bkend(make_table_module(), get_wasm_allocator());
   for (const auto& [name, labels] : { std::pair{ wide_table_export, wide_table_labels },
                                       std::pair{ huge_table_export, huge_table_labels } }) {
      INFO(name);
      for (uint32_t selector : { 0u, 1u, labels / 2 + 1, labels - 1, labels, labels + 1 }) {
         INFO("selector " << selector);
         const std::optional<operand_stack_elem> result = bkend.call_with_return("env", name, selector);
         REQUIRE(result);
         CHECK(result->to_i32() == table_result(labels, selector));
      }
   }
}

BACKEND_TEST_CASE("Calls across more than 128 MiB of code run", "[branch_reach]") {
   backend<std::nullptr_t, TestType> bkend(make_far_call_module(), get_wasm_allocator());
   const std::optional<operand_stack_elem> forward  = bkend.call_with_return("env", forward_call_export);
   const std::optional<operand_stack_elem> backward = bkend.call_with_return("env", backward_call_export);
   REQUIRE(forward);
   REQUIRE(backward);
   CHECK(forward->to_i64() == far_target_result);
   CHECK(backward->to_i64() == near_target_result);
}

// The AArch64 JIT rejects a function whose code outgrows its bound, so these compile only while the bound covers them.
BACKEND_TEST_CASE("The densest code per WASM byte stays within the code bound and runs", "[branch_reach]") {
   backend<std::nullptr_t, TestType> bkend(make_dense_module(), get_wasm_allocator());
   for (const char* name :
        { dense_host_call_export, dense_wide_host_call_export, dense_widest_host_call_export,
          dense_widest_host_call_result_export, dense_far_call_export, dense_call_indirect_export }) {
      INFO(name);
      CHECK_THROWS_AS(bkend("env", name), wasm_interpreter_exception);
   }
}

// The AArch64 JIT reserves code as it emits it, not up to the code bound, so a function whose bound exceeds the code
// allocator compiles.
BACKEND_TEST_CASE("A function whose code bound exceeds the code allocator compiles and runs", "[branch_reach]") {
   backend<std::nullptr_t, TestType>       bkend(make_long_body_module(), get_wasm_allocator());
   const std::optional<operand_stack_elem> result = bkend.call_with_return("env", long_body_export);
   REQUIRE(result);
   CHECK(result->to_i32() == long_body_result);
}
