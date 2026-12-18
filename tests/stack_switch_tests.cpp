#include <sysio/vm/allocator.hpp>
#include <sysio/vm/stack_switch.hpp>

#include <catch2/catch.hpp>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#if SYS_VM_HAS_ADDRESS_SANITIZER
#   include <sanitizer/asan_interface.h>
#endif

using namespace sysio::vm;

namespace {

/// More than stack_allocator leaves to the caller's stack, so it maps a stack of its own.
constexpr std::size_t mapped_stack_bytes = 2 * stack_allocator::host_stack_size;
/// Bytes of its own frame the probe poisons; a multiple of ASan's 8-byte shadow granularity.
constexpr std::size_t probe_bytes = 64;

/// What probe() saw on the stack it ran on.
struct probe_result {
   std::uintptr_t frame         = 0;     ///< An address in the probe's frame, taken while the frame was live.
   bool           asan_poisoned = false; ///< In ASan builds: whether poisoning that frame took effect.
   bool           asan_cleared  = false; ///< In ASan builds: whether a no-return call then cleared the poison.
};

/// Poisons part of its own frame, as the redzones of the frames a siglongjmp jumps over are, then makes the call
/// AddressSanitizer makes before every siglongjmp and throw. ASan clears the stack it is on from the stack pointer up,
/// but only when it knows which stack that is: on a stack it was not told about it skips the cleanup and the poison
/// stays.
///
/// Not instrumented, so `frame_bytes` is on the real stack: ASan's stack-use-after-return detection would otherwise
/// place it on a heap-allocated fake stack, which no stack cleanup touches. Whether the poisoning took effect is
/// recorded too: with ASan's `allow_user_poisoning=0` it does nothing, and the cleanup check would pass vacuously.
[[gnu::noinline, gnu::no_sanitize_address]] probe_result probe() {
   alignas(16) char frame_bytes[probe_bytes];
   probe_result     result{ reinterpret_cast<std::uintptr_t>(frame_bytes) };
#if SYS_VM_HAS_ADDRESS_SANITIZER
   __asan_poison_memory_region(frame_bytes, sizeof(frame_bytes));
   result.asan_poisoned = __asan_region_is_poisoned(frame_bytes, sizeof(frame_bytes)) != nullptr;
   __asan_handle_no_return();
   result.asan_cleared = __asan_region_is_poisoned(frame_bytes, sizeof(frame_bytes)) == nullptr;
   __asan_unpoison_memory_region(frame_bytes, sizeof(frame_bytes));
#endif
   return result;
}

/// Whether `address` lies in the `size` bytes below `top`.
bool on_stack(std::uintptr_t address, const void* top, std::size_t size) {
   const auto top_address = reinterpret_cast<std::uintptr_t>(top);
   return address < top_address && address >= top_address - size;
}

} // namespace

// The probe on the thread's own stack, where ASan always knows the bounds: a failure below is the stack switch's.
TEST_CASE("A no-return call cleans the thread's own stack", "[stack_switch]") {
   const probe_result result = probe();
   CHECK(result.frame != 0);
#if SYS_VM_HAS_ADDRESS_SANITIZER
   REQUIRE(result.asan_poisoned);
   CHECK(result.asan_cleared);
#endif
}

#if SYS_VM_TARGET_X86_64 || SYS_VM_HAS_AARCH64_JIT_BACKEND

TEST_CASE("stack_allocator runs a callable on its stack and announces the switch to ASan", "[stack_switch]") {
   stack_allocator stack(mapped_stack_bytes);
   REQUIRE(stack.top() != nullptr);
   probe_result result;
   stack.run([&] { result = probe(); });
   CHECK(on_stack(result.frame, stack.top(), mapped_stack_bytes));
#   if SYS_VM_HAS_ADDRESS_SANITIZER
   REQUIRE(result.asan_poisoned);
   CHECK(result.asan_cleared);
#   endif
}

TEST_CASE("stack_allocator rethrows on the caller's stack and can switch again", "[stack_switch]") {
   stack_allocator stack(mapped_stack_bytes);
   REQUIRE(stack.top() != nullptr);
   CHECK_THROWS_AS(stack.run([] { throw std::runtime_error("thrown on the mapped stack"); }), std::runtime_error);
   probe_result result;
   stack.run([&] { result = probe(); });
   CHECK(on_stack(result.frame, stack.top(), mapped_stack_bytes));
#   if SYS_VM_HAS_ADDRESS_SANITIZER
   REQUIRE(result.asan_poisoned);
   CHECK(result.asan_cleared);
#   endif
}

#endif
