#include <sysio/vm/backend.hpp>

#include "utils.hpp"
#include "wasm_module_builder.hpp"
#include <catch2/catch.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iterator>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace sysio::vm;

namespace {

namespace wmb = wasm_module_builder;
using wmb::append_varuint32;
using wmb::concat;
using wmb::repeat;
using wmb::signature;

/// Initial size of the table declared for call_indirect.
constexpr uint8_t table_initial_size = 1;
/// Reserved table index byte that ends call_indirect.
constexpr uint8_t call_indirect_reserved = 0x00;

/// Builds a module whose function `i` has type `signatures[function_types[i]]` and instructions `bodies[i]`, with no
/// locals. With `with_table`, the module also declares a funcref table for call_indirect.
std::vector<uint8_t> make_module(const std::vector<signature>& signatures, const std::vector<uint32_t>& function_types,
                                 const std::vector<std::vector<uint8_t>>& bodies, bool with_table) {
   wmb::module_spec spec;
   spec.types = signatures;
   for (std::size_t i = 0; i < bodies.size(); ++i)
      spec.functions.push_back({ function_types[i], {}, bodies[i] });
   if (with_table)
      spec.table_size = table_initial_size;
   return wmb::build(spec);
}

/// Parses `wasm` with backend `Impl`; true when the module is accepted, false when parsing rejects it.
template <typename Impl>
bool validates(std::vector<uint8_t> wasm) {
   try {
      backend<std::nullptr_t, Impl> bkend(wasm, get_wasm_allocator());
      return true;
   } catch (const sysio::vm::exception&) {
      return false;
   }
}

/// Instructions of every callee: valid for any signature.
const std::vector<uint8_t> callee_body = { opcodes::unreachable, opcodes::end };

/// Type indices of the parity module.
constexpr uint32_t void_type       = 0; ///< () -> ()
constexpr uint32_t i32_result_type = 1; ///< () -> i32
constexpr uint32_t pair_type       = 2; ///< (i32, i64) -> i32
constexpr uint32_t wide_type       = 3; ///< (i32 x wide_param_count) -> ()
constexpr uint32_t pair_i64_type   = 4; ///< (i32, i64) -> i64

/// Function indices of the parity module; the function under test follows the callees.
constexpr uint8_t pair_callee     = 0;
constexpr uint8_t wide_callee     = 1;
constexpr uint8_t pair_i64_callee = 2;
/// A function index past the end of the parity module.
constexpr uint8_t missing_function = 9;
/// A type index past the end of the parity module.
constexpr uint8_t missing_type = 9;
/// A call_indirect table byte other than the reserved zero.
constexpr uint8_t nonzero_reserved = 1;

/// Number of parameters of `wide_type`.
constexpr uint32_t wide_param_count = 64;

/// Builds the parity module: the callees, then a function of type `tested_type` with instructions `body`.
std::vector<uint8_t> make_parity_module(uint32_t tested_type, const std::vector<uint8_t>& body, bool with_table) {
   const std::vector<signature> signatures = {
      { {}, std::nullopt },
      { {}, types::i32 },
      { { types::i32, types::i64 }, types::i32 },
      { std::vector<uint8_t>(wide_param_count, types::i32), std::nullopt },
      { { types::i32, types::i64 }, types::i64 },
   };
   return make_module(signatures, { pair_type, wide_type, pair_i64_type, tested_type },
                      { callee_body, callee_body, callee_body, body }, with_table);
}

/// A function body and whether validation accepts it.
struct parity_case {
   const char*          description;
   uint32_t             tested_type;
   std::vector<uint8_t> body;
   bool                 valid;
   bool                 with_table = true;
};

const std::vector<uint8_t> i32_zero = { opcodes::i32_const, 0x00 };
const std::vector<uint8_t> i64_zero = { opcodes::i64_const, 0x00 };
const std::vector<uint8_t> f32_zero = { opcodes::f32_const, 0x00, 0x00, 0x00, 0x00 };
const std::vector<uint8_t> f64_zero = { opcodes::f64_const, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 };

/// Function bodies around calls in and out of unreachable code, with the result the parser has always given.
std::vector<parity_case> parity_cases() {
   using O = opcodes;
   const uint8_t empty = types::pseudo;
   return {
      { "call after unreachable takes its arguments from the polymorphic stack", void_type,
        { O::unreachable, O::call, pair_callee, O::drop, O::end }, true },
      { "call result after unreachable stays on the stack", void_type,
        { O::unreachable, O::call, pair_callee, O::end }, false },
      { "call after unreachable checks the operand above the polymorphic base", void_type,
        concat({ { O::unreachable }, i64_zero, { O::call, pair_callee, O::drop, O::end } }), true },
      { "call after unreachable rejects an operand of the wrong type", void_type,
        concat({ { O::unreachable }, i32_zero, { O::call, pair_callee, O::drop, O::end } }), false },
      { "call after unreachable with every argument supplied", void_type,
        concat({ { O::unreachable }, i32_zero, i64_zero, { O::call, pair_callee, O::drop, O::end } }), true },
      { "call after unreachable with arguments in the wrong order", void_type,
        concat({ { O::unreachable }, i64_zero, i32_zero, { O::call, pair_callee, O::drop, O::end } }), false },
      { "call after unreachable leaves the operand below its arguments", void_type,
        concat({ { O::unreachable }, f32_zero, i32_zero, i64_zero, { O::call, pair_callee, O::drop, O::end } }),
        false },
      { "call after unreachable with the operand below its arguments dropped", void_type,
        concat({ { O::unreachable }, f32_zero, i32_zero, i64_zero,
                 { O::call, pair_callee, O::drop, O::drop, O::end } }),
        true },
      { "call after a second unreachable", void_type,
        { O::unreachable, O::unreachable, O::call, pair_callee, O::drop, O::end }, true },
      { "call result of the right type is an argument of the next call", void_type,
        { O::unreachable, O::call, pair_i64_callee, O::call, pair_callee, O::drop, O::end }, true },
      { "call result of the wrong type is an argument of the next call", void_type,
        { O::unreachable, O::call, pair_callee, O::call, pair_callee, O::drop, O::end }, false },
      { "block inside unreachable code starts a stack that is not polymorphic", void_type,
        { O::unreachable, O::block, empty, O::call, pair_callee, O::drop, O::end, O::end }, false },
      { "call after unreachable inside a block", void_type,
        { O::block, empty, O::unreachable, O::call, pair_callee, O::drop, O::end, O::end }, true },
      { "call after unreachable inside a loop", void_type,
        { O::loop, empty, O::unreachable, O::call, pair_callee, O::drop, O::end, O::end }, true },
      { "call after unreachable inside an if", void_type,
        concat({ i32_zero, { O::if_, empty, O::unreachable, O::call, pair_callee, O::drop, O::end, O::end } }),
        true },
      { "call after unreachable inside an else", void_type,
        concat({ i32_zero,
                 { O::if_, empty, O::else_, O::unreachable, O::call, pair_callee, O::drop, O::end, O::end } }),
        true },
      { "polymorphic stack ends with its block", void_type,
        { O::block, empty, O::unreachable, O::end, O::call, pair_callee, O::drop, O::end }, false },
      { "call after br", void_type,
        { O::block, empty, O::br, 0, O::call, pair_callee, O::drop, O::end, O::end }, true },
      { "call after br_table", void_type,
        concat({ { O::block, empty }, i32_zero, { O::br_table, 0, 0, O::call, pair_callee, O::drop, O::end, O::end } }),
        true },
      { "call after return", void_type, { O::return_, O::call, pair_callee, O::drop, O::end }, true },
      { "block result from a call after unreachable", void_type,
        { O::block, types::i32, O::unreachable, O::call, pair_callee, O::end, O::drop, O::end }, true },
      { "block result of the wrong type from a call after unreachable", void_type,
        { O::block, types::i64, O::unreachable, O::call, pair_callee, O::end, O::drop, O::end }, false },
      { "function result from a call after unreachable", i32_result_type,
        { O::unreachable, O::call, pair_callee, O::end }, true },
      { "function result of the wrong type from a call after unreachable", i32_result_type,
        { O::unreachable, O::call, pair_i64_callee, O::end }, false },
      { "many parameters after unreachable without operands", void_type,
        { O::unreachable, O::call, wide_callee, O::end }, true },
      { "many parameters after unreachable with some operands", void_type,
        concat({ { O::unreachable }, repeat(i32_zero, wide_param_count / 2), { O::call, wide_callee, O::end } }),
        true },
      { "many parameters after unreachable with every operand", void_type,
        concat({ { O::unreachable }, repeat(i32_zero, wide_param_count), { O::call, wide_callee, O::end } }), true },
      { "many parameters after unreachable with one operand too many", void_type,
        concat({ { O::unreachable }, repeat(i32_zero, wide_param_count + 1), { O::call, wide_callee, O::end } }),
        false },
      { "many parameters after unreachable with a wrong operand under the others", void_type,
        concat({ { O::unreachable }, f64_zero, repeat(i32_zero, wide_param_count - 1),
                 { O::call, wide_callee, O::end } }),
        false },
      { "call in reachable code without operands", void_type, { O::call, pair_callee, O::drop, O::end }, false },
      { "call in reachable code with only the last operand", void_type,
        concat({ i64_zero, { O::call, pair_callee, O::drop, O::end } }), false },
      { "call in reachable code with every operand", void_type,
        concat({ i32_zero, i64_zero, { O::call, pair_callee, O::drop, O::end } }), true },
      { "call to a missing function after unreachable", void_type,
        { O::unreachable, O::call, missing_function, O::drop, O::end }, false },
      { "call_indirect after unreachable takes its operands from the polymorphic stack", void_type,
        { O::unreachable, O::call_indirect, pair_type, call_indirect_reserved, O::drop, O::end }, true },
      { "call_indirect after unreachable rejects an index of the wrong type", void_type,
        concat({ { O::unreachable }, i64_zero,
                 { O::call_indirect, pair_type, call_indirect_reserved, O::drop, O::end } }),
        false },
      { "call_indirect after unreachable with only the index", void_type,
        concat({ { O::unreachable }, i32_zero,
                 { O::call_indirect, pair_type, call_indirect_reserved, O::drop, O::end } }),
        true },
      { "call_indirect after unreachable with every operand", void_type,
        concat({ { O::unreachable }, i32_zero, i64_zero, i32_zero,
                 { O::call_indirect, pair_type, call_indirect_reserved, O::drop, O::end } }),
        true },
      { "call_indirect after unreachable rejects an argument of the wrong type", void_type,
        concat({ { O::unreachable }, i32_zero, i32_zero,
                 { O::call_indirect, pair_type, call_indirect_reserved, O::drop, O::end } }),
        false },
      { "call_indirect after unreachable with many parameters", void_type,
        { O::unreachable, O::call_indirect, wide_type, call_indirect_reserved, O::end }, true },
      { "call_indirect inside a block inside unreachable code", void_type,
        { O::unreachable, O::block, empty, O::call_indirect, pair_type, call_indirect_reserved, O::drop, O::end,
          O::end },
        false },
      { "call_indirect inside a loop after unreachable", void_type,
        { O::loop, empty, O::unreachable, O::call_indirect, pair_type, call_indirect_reserved, O::drop, O::end,
          O::end },
        true },
      { "call_indirect in reachable code without operands", void_type,
        { O::call_indirect, pair_type, call_indirect_reserved, O::drop, O::end }, false },
      { "call_indirect to a missing type after unreachable", void_type,
        { O::unreachable, O::call_indirect, missing_type, call_indirect_reserved, O::drop, O::end }, false },
      { "call_indirect with a nonzero reserved byte after unreachable", void_type,
        { O::unreachable, O::call_indirect, pair_type, nonzero_reserved, O::drop, O::end }, false },
      { "call_indirect without a table after unreachable", void_type,
        { O::unreachable, O::call_indirect, pair_type, call_indirect_reserved, O::drop, O::end }, false, false },
   };
}

/// Parameter count and call count of the module that calls a wide function in unreachable code.
constexpr uint32_t large_param_count = 1u << 18;
constexpr uint32_t large_call_count  = 1u << 18;
/// Upper bound on validating that module when each call costs constant time. Tests tagged [timing] also run
/// under a CTest timeout (tests/CMakeLists.txt), so a regression fails before the check below is reached.
constexpr std::chrono::seconds large_module_time_limit{ 5 };

/// Type indices of the large module.
constexpr uint32_t large_void_type = 0; ///< () -> ()
constexpr uint32_t large_wide_type = 1; ///< (i32 x large_param_count) -> ()
/// Function index of the callee of the large module.
constexpr uint8_t large_wide_callee = 0;

/// Builds a module whose second function makes `large_call_count` copies of `call_instruction` in unreachable code,
/// where function `large_wide_callee` has type `large_wide_type`.
std::vector<uint8_t> make_large_module(const std::vector<uint8_t>& call_instruction) {
   const std::vector<signature> signatures = {
      { {}, std::nullopt },
      { std::vector<uint8_t>(large_param_count, types::i32), std::nullopt },
   };
   const std::vector<uint8_t> body =
      concat({ { opcodes::unreachable }, repeat(call_instruction, large_call_count), { opcodes::end } });
   return make_module(signatures, { large_wide_type, large_void_type }, { callee_body, body }, true);
}

/// Validates `wasm` with backend `Impl` and checks that it is accepted within `large_module_time_limit`.
template <typename Impl>
void check_validates_quickly(const std::vector<uint8_t>& wasm) {
   const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
   CHECK(validates<Impl>(wasm));
   const std::chrono::steady_clock::duration elapsed = std::chrono::steady_clock::now() - start;
   CHECK(elapsed < large_module_time_limit);
}

/// Parameter counts of the wide-call modules: just past the AArch64 JIT's unrolled argument copy, a common width,
/// and past the 4096 argument slots an unsigned-offset load reaches.
constexpr uint32_t wide_call_param_counts[] = { 9, 64, 4097 };
/// Locals declared by the wide-call module's zeroing check, past the AArch64 JIT's unrolled zeroing.
constexpr uint32_t wide_call_local_count = 600;
/// Value the wide-call module's zeroing check leaves in its locals for the next call to find.
constexpr int64_t dirty_local_value = 0x55;
/// Export names of the wide-call module.
constexpr const char* indirect_export = "indirect";
constexpr const char* zeroed_export   = "zeroed";

/// Argument `i` of every wide call: distinct values that use the upper 32 bits.
uint64_t wide_call_argument(uint32_t i) { return UINT64_C(0x100000000) + i * UINT64_C(0x10001); }

/// Parameters the wide-call module reads back: both ends, the middle, and both sides of the unrolled-copy limit.
std::vector<uint32_t> wide_call_picks(uint32_t param_count) {
   std::vector<uint32_t> picks = { 0, 1, 7, 8, param_count / 2, param_count - 2, param_count - 1 };
   std::sort(picks.begin(), picks.end());
   picks.erase(std::unique(picks.begin(), picks.end()), picks.end());
   return picks;
}

/// Name of the export that reads parameter `wide_call_picks(...)[i]` through a direct call.
std::string direct_export_name(uint32_t i) { return "direct" + std::to_string(i); }

/// Builds a module around one function type with `param_count` i64 parameters and an i64 result:
/// - functions 0..K-1 (K = picks.size()) return parameter picks[j], and sit in the table at index j;
/// - function K declares `wide_call_local_count` i64 locals, returns the sum of its first, middle and last local,
///   then sets those three to `dirty_local_value`;
/// - export "direct<j>" calls function j directly with `wide_call_argument` values;
/// - export "indirect" (i32 j) makes the same call through the table;
/// - export "zeroed" calls function K twice at the same stack depth and returns the second result.
std::vector<uint8_t> make_wide_call_module(uint32_t param_count, const std::vector<uint32_t>& picks) {
   constexpr uint32_t wide_type     = 0; ///< (i64 x param_count) -> i64
   constexpr uint32_t run_type      = 1; ///< () -> i64
   constexpr uint32_t indirect_type = 2; ///< (i32) -> i64
   const uint32_t     pick_count    = picks.size();
   const uint32_t     zero_function = pick_count;

   wmb::module_spec spec;
   spec.types = { { std::vector<uint8_t>(param_count, types::i64), types::i64 },
                  { {}, types::i64 },
                  { { types::i32 }, types::i64 } };

   std::vector<uint8_t> push_arguments;
   for (uint32_t i = 0; i < param_count; ++i) {
      const std::vector<uint8_t> argument = wmb::i64_const(static_cast<int64_t>(wide_call_argument(i)));
      push_arguments.insert(push_arguments.end(), argument.begin(), argument.end());
   }

   for (uint32_t pick : picks)
      spec.functions.push_back(
            { wide_type, {}, concat({ wmb::op_index(opcodes::get_local, pick), { opcodes::end } }) });
   const uint32_t checked_locals[] = { param_count, param_count + wide_call_local_count / 2,
                                       param_count + wide_call_local_count - 1 };
   std::vector<uint8_t> zero_body;
   for (uint32_t i = 0; i < std::size(checked_locals); ++i) {
      zero_body = concat({ zero_body, wmb::op_index(opcodes::get_local, checked_locals[i]) });
      if (i > 0)
         zero_body.push_back(opcodes::i64_add);
   }
   for (uint32_t local : checked_locals)
      zero_body = concat({ zero_body, wmb::i64_const(dirty_local_value), wmb::op_index(opcodes::set_local, local) });
   zero_body.push_back(opcodes::end);
   spec.functions.push_back({ wide_type, { { wide_call_local_count, types::i64 } }, zero_body });
   for (uint32_t j = 0; j < pick_count; ++j)
      spec.functions.push_back(
            { run_type, {}, concat({ push_arguments, wmb::op_index(opcodes::call, j), { opcodes::end } }) });
   spec.functions.push_back({ indirect_type, {},
                              concat({ push_arguments,
                                       { opcodes::get_local, 0x00, opcodes::call_indirect,
                                         static_cast<uint8_t>(wide_type), call_indirect_reserved, opcodes::end } }) });
   spec.functions.push_back({ run_type, {},
                              concat({ push_arguments, wmb::op_index(opcodes::call, zero_function), { opcodes::drop },
                                       push_arguments, wmb::op_index(opcodes::call, zero_function),
                                       { opcodes::end } }) });

   for (uint32_t j = 0; j < pick_count; ++j) {
      spec.table.push_back(j);
      spec.exports.push_back({ direct_export_name(j), pick_count + 1 + j });
   }
   spec.exports.push_back({ indirect_export, 2 * pick_count + 1 });
   spec.exports.push_back({ zeroed_export, 2 * pick_count + 2 });
   return wmb::build(spec);
}

/// Operand depths below a branch: a few slots, more than one AArch64 SP immediate (4080 bytes of 16-byte slots),
/// and more than the two immediates the AArch64 JIT emits before it adjusts SP through a register.
constexpr uint32_t deep_branch_depths[] = { 3, 300, 600 };
/// Result every deep-branch function returns when its branch keeps the right value.
constexpr int64_t deep_branch_result = 42;
/// Result the deep-branch functions return on the path that does not branch.
constexpr int64_t deep_branch_fallthrough_result = 7;
/// Export names of the deep-branch module.
constexpr const char* br_keep_export        = "br_keep";
constexpr const char* br_drop_export        = "br_drop";
constexpr const char* br_if_taken_export    = "br_if_taken";
constexpr const char* br_if_skipped_export  = "br_if_skipped";
constexpr const char* br_table_keep_export  = "br_table_keep";
constexpr const char* return_keep_export    = "return_keep";

/// `count` copies of `i64.const value`.
std::vector<uint8_t> push_i64(int64_t value, uint32_t count) { return repeat(wmb::i64_const(value), count); }

/// Builds a module of () -> i64 functions that branch out of `depth` extra i64 operands:
/// - br_keep: block (result i64) [depth operands] 42 br 0 end
/// - br_drop: block [depth operands] br 0 end 7
/// - br_if_taken / br_if_skipped: block (result i64) [depth operands] 42 (i32 1 or 0) br_if 0, then on fall-through
///   drop the extra operands and return 7
/// - br_table_keep: block (result i64) [depth operands] 42 (i32 1) br_table [0 0] 0 end
/// - return_keep: [depth operands] 42 return
std::vector<uint8_t> make_deep_branch_module(uint32_t depth) {
   using O                         = opcodes;
   constexpr uint32_t run_type     = 0; ///< () -> i64
   const uint8_t      result_block = types::i64;
   const uint8_t      empty_block  = types::pseudo;
   const std::vector<uint8_t> operands = push_i64(1, depth);
   const std::vector<uint8_t> result   = push_i64(deep_branch_result, 1);
   const std::vector<uint8_t> fallback = push_i64(deep_branch_fallthrough_result, 1);
   const std::vector<std::pair<uint32_t, uint8_t>> one_i64_local = { { 1, types::i64 } };

   auto br_if_function = [&](uint8_t condition) -> wmb::function {
      return { run_type, one_i64_local,
               concat({ { O::block, result_block }, operands, result,
                        { O::i32_const, condition, O::br_if, 0x00, O::set_local, 0x00 }, repeat({ O::drop }, depth),
                        { O::get_local, 0x00, O::drop }, fallback, { O::end, O::end } }) };
   };
   wmb::module_spec spec;
   spec.types     = { { {}, types::i64 } };
   spec.functions = {
      { run_type, {}, concat({ { O::block, result_block }, operands, result, { O::br, 0x00, O::end, O::end } }) },
      { run_type, {}, concat({ { O::block, empty_block }, operands, { O::br, 0x00, O::end }, fallback, { O::end } }) },
      br_if_function(1),
      br_if_function(0),
      { run_type, {},
        concat({ { O::block, result_block }, operands, result,
                 { O::i32_const, 0x01, O::br_table, 0x02, 0x00, 0x00, 0x00, O::end, O::end } }) },
      { run_type, {}, concat({ operands, result, { O::return_, O::end } }) },
   };
   spec.exports = { { br_keep_export, 0 },      { br_drop_export, 1 },       { br_if_taken_export, 2 },
                    { br_if_skipped_export, 3 }, { br_table_keep_export, 4 }, { return_keep_export, 5 } };
   return wmb::build(spec);
}

/// Operands, cases and depth of the module that branches out of a deep stack in unreachable code: before the fix,
/// every AArch64 case emitted one SP add per 4080 bytes of operands, and the cases pushed the br_table default out of
/// conditional-branch range.
constexpr uint32_t dead_branch_operand_count = 1u << 16;
constexpr uint32_t dead_branch_case_count    = 1u << 12;

/// Builds a () -> () function that leaves `dead_branch_operand_count` operands after `unreachable`, then runs a
/// br_table of `dead_branch_case_count` cases and a br, each dropping all of them to the function's label.
std::vector<uint8_t> make_dead_deep_branch_module() {
   using O = opcodes;
   std::vector<uint8_t> br_table = { O::br_table };
   append_varuint32(br_table, dead_branch_case_count);
   br_table.insert(br_table.end(), dead_branch_case_count, 0x01);
   br_table.push_back(0x01);
   const std::vector<uint8_t> body =
         concat({ { O::unreachable }, repeat(i32_zero, dead_branch_operand_count), { O::block, types::pseudo },
                  i32_zero, br_table, { O::end, O::br, 0x00, O::end } });
   return make_module({ { {}, std::nullopt } }, { 0 }, { body }, false);
}

/// Functions in the module that calls across many large bodies, and the size of each body: before the fix, the
/// AArch64 JIT reserved 128 bytes of code per body byte and never gave the rest back, putting the callee out of BL
/// range (128 MiB) of the caller.
constexpr uint32_t spread_function_count = 1100;
constexpr uint32_t spread_body_bytes     = 1000;
/// Result of the last function of that module.
constexpr int64_t spread_result = 99;
/// Export name of the first function of that module.
constexpr const char* spread_export = "first";

/// Builds `spread_function_count` () -> i64 functions: the first calls the last, the last returns `spread_result`,
/// and every function holds `spread_body_bytes` of nops.
std::vector<uint8_t> make_spread_call_module() {
   using O = opcodes;
   const std::vector<uint8_t> nops = std::vector<uint8_t>(spread_body_bytes, O::nop);
   wmb::module_spec           spec;
   spec.types = { { {}, types::i64 } };
   spec.functions.push_back({ 0, {}, concat({ nops, wmb::op_index(O::call, spread_function_count - 1), { O::end } }) });
   for (uint32_t i = 1; i < spread_function_count; ++i)
      spec.functions.push_back({ 0, {}, concat({ nops, push_i64(spread_result, 1), { O::end } }) });
   spec.exports = { { spread_export, 0 } };
   return wmb::build(spec);
}

} // namespace

/// Runs a validation test for the null backend and every execution backend compiled in.
#if SYS_VM_HAS_JIT_BACKEND
#define VALIDATION_TEST_CASE(name, tags) TEMPLATE_TEST_CASE(name, tags, null_backend, interpreter, jit)
#else
#define VALIDATION_TEST_CASE(name, tags) TEMPLATE_TEST_CASE(name, tags, null_backend, interpreter)
#endif

VALIDATION_TEST_CASE("Calls in unreachable code are accepted or rejected as before", "[unreachable_call]") {
   for (const parity_case& c : parity_cases()) {
      INFO(c.description);
      CHECK(validates<TestType>(make_parity_module(c.tested_type, c.body, c.with_table)) == c.valid);
   }
}

VALIDATION_TEST_CASE("Many calls with many parameters in unreachable code validate quickly",
                     "[unreachable_call][timing]") {
   check_validates_quickly<TestType>(make_large_module({ opcodes::call, large_wide_callee }));
}

VALIDATION_TEST_CASE("Many call_indirects with many parameters in unreachable code validate quickly",
                     "[unreachable_call][timing]") {
   check_validates_quickly<TestType>(
         make_large_module({ opcodes::call_indirect, large_wide_type, call_indirect_reserved }));
}

BACKEND_TEST_CASE("Calls with many parameters pass every argument in order", "[unreachable_call]") {
   for (uint32_t param_count : wide_call_param_counts) {
      INFO("parameters: " << param_count);
      const std::vector<uint32_t> picks = wide_call_picks(param_count);
      backend<std::nullptr_t, TestType> bkend(make_wide_call_module(param_count, picks), get_wasm_allocator());
      for (uint32_t i = 0; i < picks.size(); ++i) {
         INFO("parameter: " << picks[i]);
         const std::optional<operand_stack_elem> direct = bkend.call_with_return("env", direct_export_name(i));
         REQUIRE(direct);
         CHECK(direct->to_ui64() == wide_call_argument(picks[i]));
         const std::optional<operand_stack_elem> indirect = bkend.call_with_return("env", indirect_export, i);
         REQUIRE(indirect);
         CHECK(indirect->to_ui64() == wide_call_argument(picks[i]));
      }
   }
}

BACKEND_TEST_CASE("Functions with many parameters and locals start their locals at zero", "[unreachable_call]") {
   for (uint32_t param_count : wide_call_param_counts) {
      INFO("parameters: " << param_count);
      backend<std::nullptr_t, TestType> bkend(make_wide_call_module(param_count, wide_call_picks(param_count)),
                                              get_wasm_allocator());
      const std::optional<operand_stack_elem> result = bkend.call_with_return("env", zeroed_export);
      REQUIRE(result);
      CHECK(result->to_ui64() == 0);
   }
}

VALIDATION_TEST_CASE("Branches out of a deep operand stack in unreachable code validate quickly",
                     "[unreachable_call][timing]") {
   check_validates_quickly<TestType>(make_dead_deep_branch_module());
}

BACKEND_TEST_CASE("Branches out of a deep operand stack keep the right values", "[unreachable_call]") {
   for (uint32_t depth : deep_branch_depths) {
      INFO("operand depth: " << depth);
      backend<std::nullptr_t, TestType> bkend(make_deep_branch_module(depth), get_wasm_allocator());
      for (const char* name : { br_keep_export, br_if_taken_export, br_table_keep_export, return_keep_export }) {
         INFO(name);
         const std::optional<operand_stack_elem> kept = bkend.call_with_return("env", name);
         REQUIRE(kept);
         CHECK(kept->to_i64() == deep_branch_result);
      }
      for (const char* name : { br_drop_export, br_if_skipped_export }) {
         INFO(name);
         const std::optional<operand_stack_elem> fell_through = bkend.call_with_return("env", name);
         REQUIRE(fell_through);
         CHECK(fell_through->to_i64() == deep_branch_fallthrough_result);
      }
   }
}

BACKEND_TEST_CASE("A call across many large function bodies compiles and runs", "[unreachable_call]") {
   backend<std::nullptr_t, TestType> bkend(make_spread_call_module(), get_wasm_allocator());
   const std::optional<operand_stack_elem> result = bkend.call_with_return("env", spread_export);
   REQUIRE(result);
   CHECK(result->to_i64() == spread_result);
}
