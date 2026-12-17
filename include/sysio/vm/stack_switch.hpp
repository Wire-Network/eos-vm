#pragma once

#include <sysio/vm/config.hpp>

#include <cstddef>

#if SYS_VM_HAS_ADDRESS_SANITIZER
#   include <sanitizer/common_interface_defs.h>
#endif

namespace sysio { namespace vm {

   /// Entry point a stack switch calls on the new stack, with the data pointer it was given.
   using stack_switch_entry = void (*)(void*);

   /// Runs `f` on the stack occupying [`bottom`, `bottom` + `size`) through `switch_stack`, which must call
   /// `entry(data)` on that stack and return on the caller's: `switch_stack(stack_switch_entry entry, void* data)`.
   ///
   /// In AddressSanitizer builds the switch is announced to ASan, which otherwise tracks only the thread's own stack.
   /// Without that it measures every siglongjmp or throw made on the switched stack against the thread's stack bounds,
   /// skips its cleanup ("ASan is ignoring requested __asan_handle_no_return") and leaves the redzones of the frames
   /// jumped over poisoned, which a later write reports as a false stack-buffer-overflow.
   ///
   /// `f` must return normally: the switch carries no unwind information, so neither an exception nor a siglongjmp may
   /// leave `f` for the caller's stack. Every jump out of generated code must target a sigsetjmp made inside `f`.
   template <typename F, typename SwitchStack>
   void call_on_switched_stack(void* bottom, std::size_t size, F& f, SwitchStack&& switch_stack) {
#if SYS_VM_HAS_ADDRESS_SANITIZER
      /// What the entry point needs on the switched stack, and where it keeps the caller's stack bounds.
      struct call {
         F&          f;
         const void* caller_bottom = nullptr;
         std::size_t caller_size   = 0;
      } c{ f };
      void* caller_fake_stack = nullptr;
      __sanitizer_start_switch_fiber(&caller_fake_stack, bottom, size);
      switch_stack(
            [](void* data) {
               auto& c = *static_cast<call*>(data);
               __sanitizer_finish_switch_fiber(nullptr, &c.caller_bottom, &c.caller_size);
               c.f();
               // Null: the switched stack is left for good, so ASan may drop its fake stack.
               __sanitizer_start_switch_fiber(nullptr, c.caller_bottom, c.caller_size);
            },
            &c);
      __sanitizer_finish_switch_fiber(caller_fake_stack, nullptr, nullptr);
#else
      static_cast<void>(bottom);
      static_cast<void>(size);
      switch_stack([](void* data) { (*static_cast<F*>(data))(); }, &f);
#endif
   }

}} // namespace sysio::vm
