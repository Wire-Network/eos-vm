#include <sysio/vm/backend.hpp>

#include "utils.hpp"
#include "wasm_module_builder.hpp"
#include <catch2/catch.hpp>

#include <cstdint>
#include <optional>
#include <vector>

#if SYS_VM_TARGET_X86_64
#   include <xmmintrin.h>
#endif

using namespace sysio::vm;
namespace wmb = wasm_module_builder;

#if SYS_VM_HAS_JIT_BACKEND
namespace {

#   if SYS_VM_TARGET_X86_64
/// MXCSR control bits; the low six are sticky exception flags.
constexpr uint64_t fp_control_mask = 0xffc0;
/// MXCSR the x86_64 JIT loads: every exception masked, round to nearest.
constexpr uint64_t default_fp_control = 0x1f80;
/// MXCSR rounding control set to round toward zero.
constexpr uint64_t round_toward_zero = 0x6000;
uint64_t           read_fp_control() { return _mm_getcsr(); }
void               write_fp_control(uint64_t value) { _mm_setcsr(static_cast<uint32_t>(value)); }
#   else
/// Every FPCR bit is a control bit.
constexpr uint64_t fp_control_mask = ~uint64_t{ 0 };
/// FPCR the AArch64 JIT loads: round to nearest, no flush-to-zero or default-NaN mode, traps disabled.
constexpr uint64_t default_fp_control = 0;
/// FPCR rounding mode set to round toward zero.
constexpr uint64_t round_toward_zero = 0x00c00000;
uint64_t           read_fp_control() {
   uint64_t value = 0;
   asm volatile("mrs %0, fpcr" : "=r"(value));
   return value;
}
void write_fp_control(uint64_t value) { asm volatile("msr fpcr, %0" : : "r"(value)); }
#   endif

/// Floating-point control state the host function last saw.
uint64_t host_fp_control = 0;
/// Host function that records the floating-point control state it runs under.
void record_fp_control() { host_fp_control = read_fp_control() & fp_control_mask; }

/// Export names: both call the host function; the second then traps.
constexpr const char* observe_export      = "observe";
constexpr const char* observe_trap_export = "observe_then_trap";

/// Builds a module importing env.record_fp_control and exporting two functions that call it.
std::vector<uint8_t> make_fp_control_module() {
   using O = opcodes;
   return wmb::build({ .types     = { { {}, std::nullopt } },
                       .imports   = { { "env", "record_fp_control", 0 } },
                       .functions = { { 0, {}, { O::call, 0x00, O::end } },
                                      { 0, {}, { O::call, 0x00, O::unreachable, O::end } } },
                       .exports   = { { observe_export, 1 }, { observe_trap_export, 2 } } });
}

} // namespace

TEST_CASE("Generated code and its host calls run in the default floating-point mode", "[fp_control]") {
   using rhf_t = registered_host_functions<standalone_function_t>;
   rhf_t::add<&record_fp_control>("env", "record_fp_control");
   backend<rhf_t, jit> bkend(make_fp_control_module(), get_wasm_allocator());
   rhf_t::resolve(bkend.get_module());

   const uint64_t caller_mode   = read_fp_control();
   auto           restore_mode  = scope_guard{ [caller_mode]() { write_fp_control(caller_mode); } };
   const uint64_t non_default   = default_fp_control | round_toward_zero;
   write_fp_control(non_default);

   host_fp_control = non_default;
   bkend.call("env", observe_export);
   CHECK(host_fp_control == default_fp_control);
   CHECK((read_fp_control() & fp_control_mask) == non_default);

   host_fp_control = non_default;
   CHECK_THROWS_AS(bkend.call("env", observe_trap_export), wasm_interpreter_exception);
   CHECK(host_fp_control == default_fp_control);
   // x86_64 restores MXCSR only when generated code returns; AArch64 restores FPCR however the run ends.
   if constexpr (sys_vm_has_aarch64_jit_backend) {
      CHECK((read_fp_control() & fp_control_mask) == non_default);
   }
}
#endif
