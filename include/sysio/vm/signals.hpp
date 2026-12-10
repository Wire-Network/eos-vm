#pragma once

#include <sysio/vm/allocator.hpp>
#include <sysio/vm/config.hpp>
#include <sysio/vm/exceptions.hpp>
#include <sysio/vm/span.hpp>
#include <sysio/vm/utils.hpp>

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <setjmp.h>
#include <signal.h>
#include <utility>

// OSX requires _XOPEN_SOURCE to #include <ucontext.h>
#ifdef __APPLE__
#   ifndef _XOPEN_SOURCE
#      define _XOPEN_SOURCE 700
#   endif
#endif
#include <ucontext.h>

/// When set, a VM signal handler running on the alternate signal stack leaves through sigreturn into
/// signal_landing instead of jumping out directly. Darwin clears its per-thread on-alternate-stack flag only in
/// sigreturn, or in a jump to a mask-saving sigsetjmp, which this library avoids because its mask restore is
/// process-wide; a direct jump would leave the flag set. Defaults on for Apple; tests set it on Linux x86_64 too.
/// It changes inline function bodies, so it must have the same value throughout a program.
#ifndef SYS_VM_SIGNAL_RETURN_LANDING
#   if defined(__APPLE__)
#      define SYS_VM_SIGNAL_RETURN_LANDING 1
#   else
#      define SYS_VM_SIGNAL_RETURN_LANDING 0
#   endif
#endif

namespace sysio { namespace vm {

   // Fixes a duplicate symbol build issue when building with `-fvisibility=hidden`
   __attribute__((visibility("default"))) inline thread_local std::atomic<sigjmp_buf*> signal_dest{ nullptr };

   __attribute__((visibility("default"))) inline thread_local std::span<std::byte> code_memory_range;

   __attribute__((visibility("default"))) inline thread_local std::span<std::byte> memory_range;

   __attribute__((visibility("default"))) inline std::atomic<bool> timed_run_has_timed_out{ false };

   __attribute__((visibility("default")))
   /// Points to the timeout state for the timed_run currently executing on this thread.
   inline thread_local std::atomic<bool>* active_timed_run_has_timed_out{ nullptr };

   /// AArch64 JIT branch polls between reads of the timeout state.
   inline constexpr uint32_t timeout_poll_interval = 65536;

   __attribute__((visibility("default")))
   /// AArch64 JIT branch polls left on this thread before the next read of the timeout state; each timed_run starts
   /// a full interval.
   inline thread_local uint32_t timeout_poll_countdown{ timeout_poll_interval };

   // Fixes a duplicate symbol build issue when building with `-fvisibility=hidden`
   __attribute__((visibility("default"))) inline thread_local std::exception_ptr saved_exception{ nullptr };

   /// Value the signal handler's jump carries for a fault in stack_guard_range.
   inline constexpr int stack_overflow_jump = -2;
   /// Message of the trap raised when generated code exhausts its stack.
   inline constexpr const char* stack_overflow_message = "stack overflow";

   template <int Sig>
   inline struct sigaction prev_signal_handler;

   inline void signal_handler(int sig, siginfo_t* info, void* uap);

   /// Returns true when the current timed_run state says this signal represents a VM execution timeout.
   inline bool execution_has_timed_out() {
      if constexpr (sys_vm_has_aarch64_jit_backend) {
         if (active_timed_run_has_timed_out) {
            return active_timed_run_has_timed_out->load(std::memory_order_acquire);
         }
      }
      return timed_run_has_timed_out.load(std::memory_order_acquire);
   }

   /// Returns the interrupted instruction pointer from a signal context when the platform exposes it.
   inline const void* signal_instruction_pointer(void* uap) {
      auto* const context = static_cast<ucontext_t*>(uap);
      if (!context)
         return nullptr;
#if defined(__APPLE__) && defined(__aarch64__)
      return reinterpret_cast<const void*>(context->uc_mcontext->__ss.__pc);
#elif defined(__APPLE__) && defined(__x86_64__)
      return reinterpret_cast<const void*>(context->uc_mcontext->__ss.__rip);
#elif defined(__FreeBSD__) && defined(__x86_64__)
      return reinterpret_cast<const void*>(context->uc_mcontext.mc_rip);
#elif defined(__linux__) && defined(__x86_64__)
      return reinterpret_cast<const void*>(context->uc_mcontext.gregs[REG_RIP]);
#else
      return nullptr;
#endif
   }

   /// Identify the synchronous fault codes eligible for VM code-arena ownership.
   /// Darwin ARM64 synthesizes fault codes for SIGSEGV, SIGBUS and SIGILL. The SVC64 check excludes self-raised
   /// signals, but externally sent signals can carry a stale ESR and remain indistinguishable from real faults.
   /// @param sig Signal number associated with the supplied metadata.
   /// @param info Non-null metadata supplied to the SA_SIGINFO handler.
   /// @param uap Signal context; explicit nullptr requests code-only classification without the Darwin check.
   inline bool fault_is_synchronous(int sig, const siginfo_t* info, [[maybe_unused]] const void* uap) {
#if defined(__APPLE__) && defined(__aarch64__)
      if (uap) {
         const auto* context = static_cast<const ucontext_t*>(uap);
         // ARM's ESR exception-class field identifies SVC64 independently of Darwin's synthetic si_code.
         constexpr unsigned exception_class_shift = 26;
         constexpr unsigned supervisor_call_64 = 0x15;
         if (context->uc_mcontext &&
             (context->uc_mcontext->__es.__esr >> exception_class_shift) == supervisor_call_64)
            return false;
      }
#endif
      switch (sig) {
         case SIGSEGV: return info->si_code == SEGV_MAPERR || info->si_code == SEGV_ACCERR;
         case SIGBUS: return info->si_code == BUS_ADRALN || info->si_code == BUS_ADRERR || info->si_code == BUS_OBJERR;
         case SIGFPE:
            return info->si_code == FPE_INTDIV || info->si_code == FPE_INTOVF || info->si_code == FPE_FLTDIV ||
                   info->si_code == FPE_FLTOVF || info->si_code == FPE_FLTUND || info->si_code == FPE_FLTRES ||
                   info->si_code == FPE_FLTINV || info->si_code == FPE_FLTSUB;
         case SIGILL:
            return info->si_code == ILL_ILLOPC || info->si_code == ILL_ILLOPN || info->si_code == ILL_ILLADR ||
                   info->si_code == ILL_ILLTRP || info->si_code == ILL_PRVOPC || info->si_code == ILL_PRVREG ||
                   info->si_code == ILL_COPROC || info->si_code == ILL_BADSTK;
         default: return false;
      }
   }

   /// Once VM ownership is declined, identify faults that must reach the previous disposition.
   /// Linux chaining accepts every positive SIGSEGV code, including #GP and newer architecture causes.
   /// Keep that wider rule separate from the narrower VM code-arena ownership classifier.
   /// @param sig Signal number associated with the supplied metadata.
   /// @param info Signal metadata, or nullptr when a direct caller provides no origin information.
   /// @param uap Signal context passed through to the platform-specific classifier.
   inline bool fault_requires_chaining(int sig, const siginfo_t* info, const void* uap) {
      if (!info)
         return false;
#ifdef __linux__
      if (sig == SIGSEGV)
         return info->si_code > 0;
#endif
      return fault_is_synchronous(sig, info, uap);
   }

   /// Returns true when a program counter points into the generated-code range for the active VM frame.
   inline bool pc_in_code_memory_range(const void* pc) {
      const auto address = reinterpret_cast<std::uintptr_t>(pc);
      const auto begin   = reinterpret_cast<std::uintptr_t>(code_memory_range.data());
      const auto end     = begin + code_memory_range.size();
      return !code_memory_range.empty() && address >= begin && address < end;
   }

   /// Chain to the previous disposition; synchronous ignored faults terminate instead of retrying forever.
   inline void chain_previous_signal_handler(int sig, siginfo_t* info, void* uap) {
      struct sigaction* prev_action;
      switch (sig) {
         case SIGSEGV: prev_action = &prev_signal_handler<SIGSEGV>; break;
         case SIGBUS: prev_action = &prev_signal_handler<SIGBUS>; break;
         case SIGFPE: prev_action = &prev_signal_handler<SIGFPE>; break;
         case SIGILL: prev_action = &prev_signal_handler<SIGILL>; break;
         default: std::abort();
      }
      if (prev_action->sa_handler == SIG_DFL ||
          (prev_action->sa_handler == SIG_IGN && fault_requires_chaining(sig, info, uap))) {
         // Returning to an ignored fault retries the same instruction. Restore termination for that case too.
         struct sigaction default_action = *prev_action;
         default_action.sa_handler = SIG_DFL;
         sigaction(sig, &default_action, nullptr);
         raise(sig);
      } else if (prev_action->sa_handler == SIG_IGN) {
         // Honor the ignored disposition when the available metadata does not identify a fault.
      } else if ((prev_action->sa_flags & SA_SIGINFO) && prev_action->sa_sigaction == &signal_handler) {
         signal(sig, SIG_DFL);
         raise(sig);
         std::abort();
      } else if (prev_action->sa_flags & SA_SIGINFO) {
         // FIXME: We need to be at least as strict as the original
         // flags and relax the mask as needed.
         prev_action->sa_sigaction(sig, info, uap);
      } else {
         prev_action->sa_handler(sig);
      }
   }

#if SYS_VM_SIGNAL_RETURN_LANDING
   /// Jump that signal_landing makes, recorded by the handler that returns into it.
   __attribute__((visibility("default"))) inline thread_local sigjmp_buf* landing_dest = nullptr;
   __attribute__((visibility("default"))) inline thread_local int         landing_value = 0;

   /// Where a handler that ran on the alternate signal stack resumes its thread: the jump to the VM signal frame.
   [[noreturn]] inline void signal_landing() { siglongjmp(*landing_dest, landing_value); }

   /// Points the interrupted context at signal_landing, to run on `sp` with every signal blocked; the VM signal frame
   /// restores the mask after the jump.
   inline void redirect_to_landing(void* uap, std::uintptr_t sp) {
      auto* const context = static_cast<ucontext_t*>(uap);
      sigfillset(&context->uc_sigmask);
#   if defined(__APPLE__)
      // Darwin's sigreturn sets the on-alternate-stack flag from uc_onstack, which a nested delivery leaves set; the
      // landing runs off the alternate stack.
      context->uc_onstack = 0;
#   endif
#   if defined(__APPLE__) && defined(__aarch64__)
      __darwin_arm_thread_state64_set_pc_fptr(context->uc_mcontext->__ss, &signal_landing);
      __darwin_arm_thread_state64_set_sp(context->uc_mcontext->__ss, reinterpret_cast<void*>(sp));
#   elif defined(__x86_64__)
      // x86_64 enters a function with the stack 8 bytes below 16-byte alignment, as a call leaves it.
      constexpr std::uintptr_t return_address_bytes = 8;
#      if defined(__APPLE__)
      context->uc_mcontext->__ss.__rip = reinterpret_cast<std::uintptr_t>(&signal_landing);
      context->uc_mcontext->__ss.__rsp = sp - return_address_bytes;
#      elif defined(__linux__)
      context->uc_mcontext.gregs[REG_RIP] = reinterpret_cast<greg_t>(&signal_landing);
      context->uc_mcontext.gregs[REG_RSP] = static_cast<greg_t>(sp - return_address_bytes);
#      else
#         error "SYS_VM_SIGNAL_RETURN_LANDING is not supported on this platform"
#      endif
#   else
#      error "SYS_VM_SIGNAL_RETURN_LANDING is not supported on this platform"
#   endif
   }
#endif

#if defined(__linux__)
   /// Linux's SS_AUTODISARM signal stack flag. glibc's <signal.h> lacks it, and <linux/signal.h> conflicts with it.
#   if defined(SS_AUTODISARM)
   inline constexpr int autodisarm_signal_stack_flag = SS_AUTODISARM;
#   else
   inline constexpr int autodisarm_signal_stack_flag = static_cast<int>(1u << 31);
#   endif

   /// An SS_AUTODISARM signal stack registration that the VM signal handler changed before jumping out.
   struct disarmed_signal_stack_registration {
      bool    pending      = false;
      stack_t registration = {};
   };
   /// Registration for the VM signal frame to put back after the handler's jump.
   __attribute__((visibility("default"))) inline thread_local disarmed_signal_stack_registration disarmed_signal_stack;

   /// Linux unregisters an SS_AUTODISARM signal stack while a handler runs on it and registers it again in sigreturn,
   /// which a jump out of the handler skips; glibc's fortified longjmp also refuses a jump down from a stack that is
   /// not reported as the signal stack. When the interrupted thread's registration has the flag, registers the stack
   /// again without it, in the kernel and in the context sigreturn restores; restore_disarmed_signal_stack() puts the
   /// flag back after the jump.
   inline void rearm_disarmed_signal_stack(void* uap) {
      if (!uap)
         return;
      stack_t& interrupted = static_cast<ucontext_t*>(uap)->uc_stack;
      if ((interrupted.ss_flags & autodisarm_signal_stack_flag) == 0 || (interrupted.ss_flags & SS_DISABLE) != 0)
         return;
      disarmed_signal_stack = { true, interrupted };
      interrupted.ss_flags &= ~autodisarm_signal_stack_flag;
      // The result is not checked: the kernel accepted this stack before, and Linux reports no thread on a disarmed
      // stack. Were it refused, the jump would go as without this step and the original still comes back after it.
      sigaltstack(&interrupted, nullptr);
   }

   /// Puts back the registration rearm_disarmed_signal_stack() changed; called by the VM signal frame after the jump.
   inline void restore_disarmed_signal_stack() {
      if (!disarmed_signal_stack.pending)
         return;
      disarmed_signal_stack.pending = false;
      if (sigaltstack(&disarmed_signal_stack.registration, nullptr) != 0) {
         const std::string message =
               detail::errno_message("failed to restore an SS_AUTODISARM alternate signal stack", errno);
         std::fprintf(stderr, "sys-vm: %s\n", message.c_str());
      }
   }
#endif

   /// Ends the handling of a signal with a jump to `dest` carrying `value`. On Linux, a handler on a stack that Linux
   /// disarmed for it first registers that stack again (rearm_disarmed_signal_stack). With
   /// SYS_VM_SIGNAL_RETURN_LANDING, a handler on the alternate signal stack records the jump and returns into
   /// signal_landing, which makes it.
   /// @return true: the handler returns.
   inline bool jump_out_of_signal_handler(sigjmp_buf* dest, int value, [[maybe_unused]] void* uap) {
#if defined(__linux__)
      rearm_disarmed_signal_stack(uap);
#endif
#if SYS_VM_SIGNAL_RETURN_LANDING
      stack_t current;
      if (uap && sigaltstack(nullptr, &current) == 0 && (current.ss_flags & SS_ONSTACK) != 0) {
         landing_dest  = dest;
         landing_value = value;
         // The landing runs below this frame: the handler's frames are dead once it returns.
         constexpr std::uintptr_t stack_alignment = 16;
         const std::uintptr_t     frame = reinterpret_cast<std::uintptr_t>(__builtin_frame_address(0));
         redirect_to_landing(uap, frame & ~(stack_alignment - 1));
         return true;
      }
#endif
      siglongjmp(*dest, value);
   }

   /// Returns true when an active VM signal frame handled the signal or false when it must be chained.
   inline bool handle_active_vm_signal(int sig, siginfo_t* info, void* uap, sigjmp_buf* dest) {
      const void* addr = info->si_addr;
      const void* const interrupted_pc = signal_instruction_pointer(uap);

      // neither range set means legacy catch-all behavior; useful for some of the old tests
      if (code_memory_range.empty() && memory_range.empty())
         return jump_out_of_signal_handler(dest, sig, uap);

      // a failure in the memory range is always jumped out of
      if (addr >= memory_range.data() && addr < memory_range.data() + memory_range.size())
         return jump_out_of_signal_handler(dest, sig, uap);

      // Generated code that faults in the guard below the mapped stack has overflowed it. Host code there is not
      // unwound: its frames may hold locks and destructors, so the fault is chained below.
      if (fault_is_synchronous(sig, info, uap) && addr >= stack_guard_range.data() &&
          addr < stack_guard_range.data() + stack_guard_range.size() && interrupted_pc &&
          pc_in_code_memory_range(interrupted_pc))
         return jump_out_of_signal_handler(dest, stack_overflow_jump, uap);

      // A synchronous fault whose address or interrupted PC lies in this thread's code arena is ours
      // whatever the process-wide timed-out flag says: the x86_64 timeout revokes the shared module's
      // code pages, and a peer thread's timed_run exit guard can clear the flag before it re-enables
      // them. Gating on the flag routed such a fault to the previous handler and aborted the process.
      // Matching the PC as well as si_addr is a superset of the revoked-page instruction fetch (where
      // both are equal), so a code-generation fault inside the arena now unwinds instead of aborting.
      // A signal sent with kill() or pthread_kill() is not a fault at that PC and keeps the handling
      // below, where a directed timeout signal is still honoured through the flag.
      if (fault_is_synchronous(sig, info, uap) &&
          (pc_in_code_memory_range(addr) || (interrupted_pc && pc_in_code_memory_range(interrupted_pc))))
         return jump_out_of_signal_handler(dest, sig, uap);

      const bool execution_timed_out = execution_has_timed_out();
      // SEGV/BUS/ILL can come from a revoked code page or from the directed AArch64 interruption signal.
      // On linux no SIGBUS handler is registered (see setup_signal_handler_impl()) so it will never occur here
      // An expired timeout never authorizes consuming or unwinding across an unowned host fault.
      if (fault_requires_chaining(sig, info, uap) ||
          ((sig == SIGSEGV || sig == SIGBUS || sig == SIGILL) && !execution_timed_out)) {
         return false;
      }
      if (execution_timed_out && active_timed_run_has_timed_out && !code_memory_range.empty() &&
          !pc_in_code_memory_range(interrupted_pc)) {
         // A directed AArch64 timeout signal can arrive while generated code is executing a host function.
         // Jumping across that host/libc frame is undefined and corrupts process state.  The safe behavior is to
         // consume this signal and let host code return to a cooperative check or a later VM interrupt point; making
         // the watchdog repeatedly re-signal from here is not async-signal-safe and does not fit this handler.
         return true;
      }
      // otherwise, jump out
      return jump_out_of_signal_handler(dest, sig, uap);
   }

   inline void signal_handler(int sig, siginfo_t* info, void* uap) {
      sigjmp_buf* dest = std::atomic_load(&signal_dest);

      if (dest) {
         if (!handle_active_vm_signal(sig, info, uap, dest)) {
            chain_previous_signal_handler(sig, info, uap);
            return;
         }
         return;
      }

      chain_previous_signal_handler(sig, info, uap);
   }

   template <int Sig>
   inline void install_signal_handler_once(const struct sigaction& sa) {
      struct sigaction current;
      sigaction(Sig, nullptr, &current);
      if ((current.sa_flags & SA_SIGINFO) && current.sa_sigaction == &signal_handler)
         return;
      sigaction(Sig, &sa, &prev_signal_handler<Sig>);
   }

   // only valid inside invoke_with_signal_handler.
   // This is a workaround for the fact that it
   // is currently unsafe to throw an exception through
   // a jit frame.
   template <typename F>
   inline void longjmp_on_exception(F&& f) {
      static_assert(std::is_trivially_destructible_v<std::decay_t<F>>,
                    "longjmp has undefined behavior when it bypasses destructors.");
      bool caught_exception = false;
      try {
         f();
      } catch (...) {
         saved_exception = std::current_exception();
         // Cannot safely longjmp from inside the catch,
         // as that will leak the exception.
         caught_exception = true;
      }
      if (caught_exception) {
         sigset_t block_mask;
         sigemptyset(&block_mask);
         sigaddset(&block_mask, SIGPROF);
         pthread_sigmask(SIG_BLOCK, &block_mask, nullptr);
         sigjmp_buf* dest = std::atomic_load(&signal_dest);
         siglongjmp(*dest, -1);
      }
   }

   template <typename E>
   [[noreturn]] inline void throw_(const char* msg) {
      saved_exception = std::make_exception_ptr(E{ msg });
      sigset_t block_mask;
      sigemptyset(&block_mask);
      sigaddset(&block_mask, SIGPROF);
      pthread_sigmask(SIG_BLOCK, &block_mask, nullptr);
      sigjmp_buf* dest = std::atomic_load(&signal_dest);
      siglongjmp(*dest, -1);
   }

   inline void setup_signal_handler_impl() {
      struct sigaction sa;
      sa.sa_sigaction = &signal_handler;
      sigemptyset(&sa.sa_mask);
      sigaddset(&sa.sa_mask, SIGPROF);
      // SA_ONSTACK: on the thread's alternate signal stack, which stack_allocator::run provides, the handler still
      // runs once the mapped stack is exhausted.
      sa.sa_flags = SA_NODEFER | SA_SIGINFO | SA_ONSTACK;
      install_signal_handler_once<SIGSEGV>(sa);
#ifndef __linux__
      install_signal_handler_once<SIGBUS>(sa);
#endif
      install_signal_handler_once<SIGFPE>(sa);
      // Apple Silicon may deliver disabled-JIT-page instruction fetches as SIGILL.
      if constexpr (sys_vm_has_aarch64_jit_backend) {
         install_signal_handler_once<SIGILL>(sa);
      }
   }

   inline void setup_signal_handler() {
      static int init_helper = (setup_signal_handler_impl(), 0);
      ignore_unused_variable_warning(init_helper);
      static_assert(std::atomic<sigjmp_buf*>::is_always_lock_free,
                    "Atomic pointers must be lock-free to be async signal safe.");
   }

   /// Call a function with a signal handler installed.  If this thread is
   /// signalled during the execution of f, the function e will be called with
   /// the signal number as an argument.  If f creates any automatic variables
   /// with non-trivial destructors, then it must mask the relevant signals
   /// during the lifetime of these objects or the behavior is undefined.
   ///
   /// signals handled: SIGSEGV, SIGBUS (except on Linux), SIGFPE, and SIGILL on AArch64
   ///
   /// A fault in stack_guard_range raises wasm_interpreter_exception instead of calling e.
   ///
   // Make this noinline to prevent possible corruption of the caller's local variables.
   // It's unlikely, but I'm not sure that it can definitely be ruled out if both
   // this and f are inlined and f modifies locals from the caller.
   template <typename F, typename E>
   [[gnu::noinline]] auto invoke_with_signal_handler(F&& f, E&& e, growable_allocator& code_allocator,
                                                     wasm_allocator* mem_allocator) {
      setup_signal_handler();
      sigjmp_buf dest;
      sigjmp_buf* volatile old_signal_handler = nullptr;
      // A host function may run another backend inside this call. Its spans replace ours for the
      // duration and ours must come back on every exit, or a later fault of this run no longer
      // matches and is declined. Saved before sigsetjmp so they survive the longjmp.
      const std::span<std::byte> old_code_memory_range = code_memory_range;
      const std::span<std::byte> old_memory_range      = memory_range;
      code_memory_range = code_allocator.get_code_span();
      memory_range      = mem_allocator ? mem_allocator->get_span() : std::span<std::byte>{};
      int sig;
      // Restore the mask ourselves instead of via sigsetjmp's savesigs: on macOS siglongjmp restores it
      // with the process-wide sigprocmask, which clobbers every thread's mask. Captured before sigsetjmp
      // so it survives the longjmp.
      sigset_t old_sigmask;
      pthread_sigmask(SIG_SETMASK, nullptr, &old_sigmask);
      if ((sig = sigsetjmp(dest, 0)) == 0) {
         // Note: Cannot use RAII, as non-trivial destructors w/ longjmp
         // have undefined behavior. [csetjmp.syn]
         //
         // Warning: The order of operations is critical here.
         // We also have to register signal_dest before unblocking
         // signals to make sure that only our signal handler is executed
         // if the caller has previously blocked signals.
         old_signal_handler = std::atomic_exchange(&signal_dest, &dest);
         sigset_t unblock_mask;
         sigemptyset(&unblock_mask);
         sigaddset(&unblock_mask, SIGSEGV);
         sigaddset(&unblock_mask, SIGBUS);
         sigaddset(&unblock_mask, SIGFPE);
         if constexpr (sys_vm_has_aarch64_jit_backend) {
            sigaddset(&unblock_mask, SIGILL);
         }
         sigaddset(&unblock_mask, SIGPROF);
         pthread_sigmask(SIG_UNBLOCK, &unblock_mask, nullptr);
         try {
            f();
            pthread_sigmask(SIG_SETMASK, &old_sigmask, nullptr);
            std::atomic_store(&signal_dest, old_signal_handler);
            code_memory_range = old_code_memory_range;
            memory_range      = old_memory_range;
         } catch (...) {
            pthread_sigmask(SIG_SETMASK, &old_sigmask, nullptr);
            std::atomic_store(&signal_dest, old_signal_handler);
            code_memory_range = old_code_memory_range;
            memory_range      = old_memory_range;
            throw;
         }
      } else {
#if defined(__linux__)
         restore_disarmed_signal_stack();
#endif
         pthread_sigmask(SIG_SETMASK, &old_sigmask, nullptr);
         std::atomic_store(&signal_dest, old_signal_handler);
         code_memory_range = old_code_memory_range;
         memory_range      = old_memory_range;
         if (sig == -1) {
            std::exception_ptr exception = std::move(saved_exception);
            saved_exception              = nullptr;
            std::rethrow_exception(exception);
         } else if (sig == stack_overflow_jump) {
            throw wasm_interpreter_exception{ stack_overflow_message };
         } else {
            e(sig);
         }
      }
   }

}} // namespace sysio::vm
