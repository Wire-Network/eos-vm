#include <sysio/vm/backend.hpp>

#include "wasm_module_builder.hpp"
#include <catch2/catch.hpp>

#include <pthread.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <string_view>
#include <type_traits>

#if SYS_VM_HAS_JIT_BACKEND

using namespace sysio::vm;

namespace {

/*
(module
  (type (;0;) (func))
  (import "env" "fail" (func (;0;) (type 0)))
  (import "env" "reenter" (func (;1;) (type 0)))
  (func (;2;) (type 0) call 0)
  (func (;3;) (type 0) unreachable)
  (func (;4;) (type 0) i32.const -1 i32.load drop)
  (func (;5;) (type 0) call 1)
  ;; Never called. Its 4000 locals make the worst-case stack too large for the caller's stack, so every call
  ;; into this module runs on the alternate stack.
  (func (;6;) (type 0) (local i64 ... 4000 times))
  (memory (;0;) 1)
  (export "host_throw" (func 2))
  (export "trap" (func 3))
  (export "fault" (func 4))
  (export "reenter" (func 5)))
*/
wasm_code alternate_stack_wasm = {
   0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
   // type section
   0x01, 0x04, 0x01, 0x60, 0x00, 0x00,
   // import section
   0x02, 0x1a, 0x02,
   0x03, 0x65, 0x6e, 0x76, 0x04, 0x66, 0x61, 0x69, 0x6c, 0x00, 0x00,
   0x03, 0x65, 0x6e, 0x76, 0x07, 0x72, 0x65, 0x65, 0x6e, 0x74, 0x65, 0x72, 0x00, 0x00,
   // function section
   0x03, 0x06, 0x05, 0x00, 0x00, 0x00, 0x00, 0x00,
   // memory section
   0x05, 0x03, 0x01, 0x00, 0x01,
   // export section
   0x07, 0x27, 0x04,
   0x0a, 0x68, 0x6f, 0x73, 0x74, 0x5f, 0x74, 0x68, 0x72, 0x6f, 0x77, 0x00, 0x02,
   0x04, 0x74, 0x72, 0x61, 0x70, 0x00, 0x03,
   0x05, 0x66, 0x61, 0x75, 0x6c, 0x74, 0x00, 0x04,
   0x07, 0x72, 0x65, 0x65, 0x6e, 0x74, 0x65, 0x72, 0x00, 0x05,
   // code section
   0x0a, 0x1e, 0x05,
   0x04, 0x00, 0x10, 0x00, 0x0b,
   0x03, 0x00, 0x00, 0x0b,
   0x08, 0x00, 0x41, 0x7f, 0x28, 0x02, 0x00, 0x1a, 0x0b,
   0x04, 0x00, 0x10, 0x01, 0x0b,
   0x05, 0x01, 0xa0, 0x1f, 0x7e, 0x0b
};

struct host_failure {};

/// How a call into the module ended.
enum class call_exit { returned, host_exception, trap, memory_fault, unexpected };

template <typename F>
call_exit exit_of(F&& f) {
   try {
      f();
   } catch (const host_failure&) {
      return call_exit::host_exception;
   } catch (const wasm_interpreter_exception&) {
      return call_exit::trap;
   } catch (const wasm_memory_exception&) {
      return call_exit::memory_fault;
   } catch (...) { return call_exit::unexpected; }
   return call_exit::returned;
}

/// A thread whose stack has a large unmapped hole directly above it.
///
/// mmap allocates top-down on Linux, so a mapping made while the thread runs lands in that hole or higher: above
/// the thread's stack. That is the layout in which glibc's fortified longjmp rejects a jump from the mapping back
/// to the thread's stack.
class low_stack_thread {
 public:
   low_stack_thread() {
      void* reservation = mmap(nullptr, stack_size + hole_size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      REQUIRE(reservation != MAP_FAILED);
      _stack = static_cast<char*>(reservation);
      REQUIRE(mprotect(_stack, stack_size, PROT_READ | PROT_WRITE) == 0);
      REQUIRE(munmap(_stack + stack_size, hole_size) == 0);
   }
   low_stack_thread(const low_stack_thread&)            = delete;
   low_stack_thread& operator=(const low_stack_thread&) = delete;
   ~low_stack_thread() { munmap(_stack, stack_size); }

   /// One past the highest address of the thread's stack.
   const char* stack_end() const { return _stack + stack_size; }

   /// Runs `f` to completion on the thread. `f` must not throw or use Catch2 assertions.
   template <typename F>
   void run(F&& f) {
      pthread_attr_t attr;
      REQUIRE(pthread_attr_init(&attr) == 0);
      REQUIRE(pthread_attr_setstack(&attr, _stack, stack_size) == 0);
      pthread_t thread;
      const int created = pthread_create(
            &thread, &attr,
            [](void* data) -> void* {
               (*static_cast<std::remove_reference_t<F>*>(data))();
               return nullptr;
            },
            &f);
      pthread_attr_destroy(&attr);
      REQUIRE(created == 0);
      REQUIRE(pthread_join(thread, nullptr) == 0);
   }

 private:
   static constexpr std::size_t stack_size = std::size_t{ 8 } * 1024 * 1024;
   static constexpr std::size_t hole_size  = std::size_t{ 4 } * 1024 * 1024 * 1024;

   char* _stack = nullptr;
};

} // namespace

// Each way generated code can stop early is a siglongjmp: a host function that throws, a trap raised by the
// generated code, a memory fault taken in the signal handler, and any of those ending a nested call.
TEST_CASE("Early exits from the alternate stack reach a caller whose stack lies below it", "[alternate_stack_exit]") {
   struct exit_host;
   using rhf_t     = registered_host_functions<exit_host>;
   using backend_t = backend<rhf_t, jit>;
   struct exit_host {
      backend_t*  bkend = nullptr;
      /// Frame of the last `fail` call, which runs on the stack the generated code uses. Kept as an integer: the
      /// frame is gone by the time the test compares it.
      std::uintptr_t host_call_frame = 0;

      void fail() {
         host_call_frame = reinterpret_cast<std::uintptr_t>(__builtin_frame_address(0));
         throw host_failure{};
      }
      void reenter() { bkend->call(*this, "env", "trap"); }
   };
   rhf_t::add<&exit_host::fail>("env", "fail");
   rhf_t::add<&exit_host::reenter>("env", "reenter");

   // Everything the module maps exists before the thread's stack is placed, so the hole above that stack is
   // still free for the alternate stack of each call.
   wasm_allocator wa;
   exit_host      host;
   backend_t      bkend(alternate_stack_wasm, host, &wa);
   host.bkend = &bkend;

   low_stack_thread thread;
   call_exit        host_throw = call_exit::unexpected;
   call_exit        trap       = call_exit::unexpected;
   call_exit        fault      = call_exit::unexpected;
   call_exit        reenter    = call_exit::unexpected;
   thread.run([&] {
      host_throw = exit_of([&] { bkend.call(host, "env", "host_throw"); });
      trap       = exit_of([&] { bkend.call(host, "env", "trap"); });
      fault      = exit_of([&] { bkend.call(host, "env", "fault"); });
      reenter    = exit_of([&] { bkend.call(host, "env", "reenter"); });
   });

#if defined(__linux__)
   // The generated code ran on a mapping above the thread's stack, not on that stack.
   REQUIRE(host.host_call_frame >= reinterpret_cast<std::uintptr_t>(thread.stack_end()));
#endif
   CHECK(host_throw == call_exit::host_exception);
   CHECK(trap == call_exit::trap);
   CHECK(fault == call_exit::memory_fault);
   CHECK(reenter == call_exit::trap);
}

namespace {

/// How a call that may exhaust its stack ended.
enum class overflow_exit { returned, stack_overflow, other_trap, unexpected };

template <typename F>
overflow_exit overflow_exit_of(F&& f) {
   try {
      f();
   } catch (const wasm_interpreter_exception& e) {
      return std::string_view(e.detail()) == stack_overflow_message ? overflow_exit::stack_overflow
                                                                     : overflow_exit::other_trap;
   } catch (...) { return overflow_exit::unexpected; }
   return overflow_exit::returned;
}

/// Stack each frame of the recursions below takes, at least.
constexpr std::size_t recursion_frame_size = 4096;
/// Never set; keeps the recursion below from being proven infinite.
volatile bool stop_consuming = false;
volatile std::uint64_t consumed_depth = 0;

/// Recurses until the stack it runs on is exhausted.
[[gnu::noinline]] std::uint64_t consume_stack(std::uint64_t depth) {
   volatile char frame[recursion_frame_size];
   frame[0] = static_cast<char>(depth);
   if (stop_consuming)
      return depth;
   return consume_stack(depth + 1) + frame[0];
}

/// Recurses until less than `margin` bytes of the mapped stack are left above its guard, then runs `f`.
[[gnu::noinline]] void descend_to_guard(std::ptrdiff_t margin, const std::function<void()>& f) {
   volatile char frame[recursion_frame_size];
   frame[0]                    = 0;
   // Integers: the frame and the guard are separate objects, so subtracting their pointers is undefined.
   const auto here      = reinterpret_cast<std::uintptr_t>(__builtin_frame_address(0));
   const auto guard_end = reinterpret_cast<std::uintptr_t>(stack_guard_range.data() + stack_guard_range.size());
   if (here > guard_end + static_cast<std::uintptr_t>(margin))
      descend_to_guard(margin, f);
   else
      f();
   frame[0] = 1;
}

/// Stack left above the guard when the nested module starts; less than its recursion needs.
constexpr std::ptrdiff_t nested_start_margin = 256 * 1024;
/// Recursion depth of the nested module: within the call depth limit, and deeper than nested_start_margin allows.
constexpr std::uint32_t nested_depth = 100;
/// i64 locals of each frame of the nested module.
constexpr std::uint32_t nested_locals = 512;

/// A module whose export "recurse"(n) calls itself n deep with `nested_locals` locals per frame. Its worst-case
/// stack fits in the caller's stack, so it runs on whatever stack calls it.
wasm_code make_nested_module() {
   namespace wmb = wasm_module_builder;
   using O       = opcodes;
   wmb::module_spec mod;
   mod.types = { { { types::i32 }, std::nullopt } };
   mod.functions.push_back({ 0,
                             { { nested_locals, types::i64 } },
                             wmb::concat({ wmb::op_index(O::get_local, 0), { O::if_, types::pseudo },
                                           wmb::op_index(O::get_local, 0), wmb::i32_const(1), { O::i32_sub },
                                           wmb::op_index(O::call, 0), { O::end, O::end } }) });
   mod.exports = { { "recurse", 0 } };
   return wmb::build(mod);
}

/// A module whose export "fault" loads past its memory. It runs on whatever stack calls it.
wasm_code make_fault_module() {
   namespace wmb = wasm_module_builder;
   using O       = opcodes;
   wmb::module_spec mod;
   mod.types        = { { {}, std::nullopt } };
   mod.functions    = { { 0, {}, wmb::concat({ wmb::i32_const(-1), { O::i32_load, 0x02, 0x00, O::drop, O::end } }) } };
   mod.memory_pages = 1;
   mod.exports      = { { "fault", 0 } };
   return wmb::build(mod);
}

/// A signal stack the test registers itself. Mapped while a low_stack_thread exists, it lies above that thread's stack.
class signal_stack {
 public:
   signal_stack() {
      _memory = mmap(nullptr, stack_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      REQUIRE(_memory != MAP_FAILED);
   }
   signal_stack(const signal_stack&)            = delete;
   signal_stack& operator=(const signal_stack&) = delete;
   ~signal_stack() { munmap(_memory, stack_bytes); }

   /// Registers this stack for the calling thread with `flags`.
   bool install(int flags) const {
      stack_t registration{};
      registration.ss_sp    = _memory;
      registration.ss_size  = stack_bytes;
      registration.ss_flags = flags;
      return sigaltstack(&registration, nullptr) == 0;
   }
   /// Unregisters the calling thread's signal stack. Apple's libc wants a size even for SS_DISABLE.
   static void uninstall() {
      stack_t disabled{};
      disabled.ss_size  = stack_bytes;
      disabled.ss_flags = SS_DISABLE;
      sigaltstack(&disabled, nullptr);
   }
   /// True when this stack is the calling thread's signal stack with `flags` set.
   bool installed(int flags) const {
      stack_t current;
      return sigaltstack(nullptr, &current) == 0 && (current.ss_flags & SS_DISABLE) == 0 &&
             current.ss_sp == _memory && (current.ss_flags & flags) == flags;
   }

 private:
   static constexpr std::size_t stack_bytes = 256 * 1024;
   void*                        _memory     = nullptr;
};

/// True when the calling thread has no signal stack.
bool no_signal_stack() {
   stack_t current;
   return sigaltstack(nullptr, &current) == 0 && (current.ss_flags & SS_DISABLE) != 0;
}

} // namespace

// Generated code that runs into the guard below the mapped stack ends the call with the stack overflow trap, again and
// again, on the main thread and on a fresh thread, and the thread keeps no alternate signal stack after.
TEST_CASE("Exhausting the mapped stack raises the stack overflow trap", "[alternate_stack_exit]") {
   struct guard_host;
   using rhf_t            = registered_host_functions<guard_host>;
   using backend_t        = backend<rhf_t, jit>;
   using nested_backend_t = backend<std::nullptr_t, jit>;
   struct guard_host {
      nested_backend_t* nested = nullptr;

      void exhaust() { consumed_depth = consume_stack(0); }
      void reenter() {
         descend_to_guard(nested_start_margin, [this]() { nested->call("env", "recurse", nested_depth); });
      }
   };
   rhf_t::add<&guard_host::exhaust>("env", "fail");
   rhf_t::add<&guard_host::reenter>("env", "reenter");

   wasm_allocator   wa;
   wasm_allocator   nested_wa;
   guard_host       host;
   backend_t        bkend(alternate_stack_wasm, host, &wa);
   wasm_code        nested_code = make_nested_module();
   nested_backend_t nested(nested_code, &nested_wa);
   host.nested = &nested;

   struct outcome {
      overflow_exit nested_alone       = overflow_exit::unexpected;
      overflow_exit code_overflow      = overflow_exit::unexpected;
      overflow_exit code_overflow_next = overflow_exit::unexpected;
      overflow_exit trap               = overflow_exit::unexpected;
      overflow_exit code_overflow_last = overflow_exit::unexpected;
      bool          signal_stack_off   = false;
   };
   auto run_all = [&](outcome& out) {
      out.nested_alone       = overflow_exit_of([&] { nested.call("env", "recurse", nested_depth); });
      out.code_overflow      = overflow_exit_of([&] { bkend.call(host, "env", "reenter"); });
      out.code_overflow_next = overflow_exit_of([&] { bkend.call(host, "env", "reenter"); });
      out.trap               = overflow_exit_of([&] { bkend.call(host, "env", "trap"); });
      out.code_overflow_last = overflow_exit_of([&] { bkend.call(host, "env", "reenter"); });
      out.signal_stack_off   = no_signal_stack();
   };
   auto check = [](const outcome& out) {
      CHECK(out.nested_alone == overflow_exit::returned);
      CHECK(out.code_overflow == overflow_exit::stack_overflow);
      CHECK(out.code_overflow_next == overflow_exit::stack_overflow);
      CHECK(out.trap == overflow_exit::other_trap);
      CHECK(out.code_overflow_last == overflow_exit::stack_overflow);
      CHECK(out.signal_stack_off);
   };

   outcome main_thread;
   run_all(main_thread);
   check(main_thread);

   low_stack_thread thread;
   outcome          fresh_thread;
   thread.run([&] { run_all(fresh_thread); });
   check(fresh_thread);
}

// A call that runs on the mapped stack and returns succeeds, and leaves the thread's signal stack as it found it: none,
// or the one the thread registered.
TEST_CASE("A run on the mapped stack leaves the thread's signal stack as it found it", "[alternate_stack_exit]") {
   struct quiet_host;
   using rhf_t     = registered_host_functions<quiet_host>;
   using backend_t = backend<rhf_t, jit>;
   struct quiet_host {
      void fail() {}
      void reenter() {}
   };
   rhf_t::add<&quiet_host::fail>("env", "fail");
   rhf_t::add<&quiet_host::reenter>("env", "reenter");

   wasm_allocator wa;
   quiet_host     host;
   backend_t      bkend(alternate_stack_wasm, host, &wa);

   struct outcome {
      call_exit first  = call_exit::unexpected;
      call_exit second = call_exit::unexpected;
      bool      kept   = false;
   };
   auto run_twice = [&](outcome& out, const std::function<bool()>& kept) {
      out.first  = exit_of([&] { bkend.call(host, "env", "reenter"); });
      out.second = exit_of([&] { bkend.call(host, "env", "reenter"); });
      out.kept   = kept();
   };
   auto check = [](const outcome& out) {
      CHECK(out.first == call_exit::returned);
      CHECK(out.second == call_exit::returned);
      CHECK(out.kept);
   };

   outcome main_thread;
   run_twice(main_thread, no_signal_stack);
   check(main_thread);

   low_stack_thread thread;
   outcome          fresh_thread;
   thread.run([&] { run_twice(fresh_thread, no_signal_stack); });
   check(fresh_thread);

   low_stack_thread own_stack_thread;
   signal_stack     own_stack;
   outcome          own_stack_run;
   bool             installed = false;
   own_stack_thread.run([&] {
      installed = own_stack.install(0);
      if (installed)
         run_twice(own_stack_run, [&] { return own_stack.installed(0); });
      signal_stack::uninstall();
   });
   REQUIRE(installed);
   check(own_stack_run);
}

// A signal stack a host function registers during a run on the mapped stack stays registered after the run.
TEST_CASE("A signal stack registered by a host function outlives the run", "[alternate_stack_exit]") {
   struct register_host;
   using rhf_t     = registered_host_functions<register_host>;
   using backend_t = backend<rhf_t, jit>;
   struct register_host {
      const signal_stack* stack     = nullptr;
      bool                installed = false;
      void                fail() { installed = stack->install(0); }
      void                reenter() {}
   };
   rhf_t::add<&register_host::fail>("env", "fail");
   rhf_t::add<&register_host::reenter>("env", "reenter");

   wasm_allocator   wa;
   register_host    host;
   backend_t        bkend(alternate_stack_wasm, host, &wa);
   low_stack_thread thread;
   signal_stack     own_stack;
   host.stack = &own_stack;

   call_exit exit = call_exit::unexpected;
   bool      kept = false;
   thread.run([&] {
      exit = exit_of([&] { bkend.call(host, "env", "host_throw"); });
      kept = own_stack.installed(0);
      signal_stack::uninstall();
   });
   REQUIRE(host.installed);
   CHECK(exit == call_exit::returned);
   CHECK(kept);
}

#if defined(__linux__)
// Linux unregisters a signal stack registered with SS_AUTODISARM while a handler runs on it. A trap taken on such a
// stack, which lies above the stack of the call it ends, still reaches the caller, and leaves the registration as the
// thread made it: on the caller's stack, on the mapped stack, and when the mapped stack is exhausted.
TEST_CASE("A trap taken on a caller's SS_AUTODISARM signal stack keeps that registration", "[alternate_stack_exit]") {
   struct guard_host;
   using rhf_t            = registered_host_functions<guard_host>;
   using backend_t        = backend<rhf_t, jit>;
   using nested_backend_t = backend<std::nullptr_t, jit>;
   struct guard_host {
      nested_backend_t* nested = nullptr;

      void fail() {}
      void reenter() {
         descend_to_guard(nested_start_margin, [this]() { nested->call("env", "recurse", nested_depth); });
      }
   };
   rhf_t::add<&guard_host::fail>("env", "fail");
   rhf_t::add<&guard_host::reenter>("env", "reenter");

   wasm_allocator   wa;
   wasm_allocator   nested_wa;
   wasm_allocator   fault_wa;
   guard_host       host;
   backend_t        bkend(alternate_stack_wasm, host, &wa);
   wasm_code        nested_code = make_nested_module();
   nested_backend_t nested(nested_code, &nested_wa);
   wasm_code        fault_code = make_fault_module();
   nested_backend_t caller_stack_fault(fault_code, &fault_wa);
   host.nested = &nested;

   constexpr int    autodisarm = static_cast<int>(1u << 31); // SS_AUTODISARM, which glibc's <signal.h> lacks
   low_stack_thread thread;
   signal_stack     own_stack;
   bool             installed      = false;
   call_exit        fault_on_caller = call_exit::unexpected;
   call_exit        fault_on_mapped = call_exit::unexpected;
   overflow_exit    overflow        = overflow_exit::unexpected;
   bool             kept_after_fault_on_caller = false;
   bool             kept_after_fault_on_mapped = false;
   bool             kept_after_overflow        = false;
   thread.run([&] {
      installed = own_stack.install(autodisarm);
      if (installed) {
         fault_on_caller            = exit_of([&] { caller_stack_fault.call("env", "fault"); });
         kept_after_fault_on_caller = own_stack.installed(autodisarm);
         fault_on_mapped            = exit_of([&] { bkend.call(host, "env", "fault"); });
         kept_after_fault_on_mapped = own_stack.installed(autodisarm);
         overflow                   = overflow_exit_of([&] { bkend.call(host, "env", "reenter"); });
         kept_after_overflow        = own_stack.installed(autodisarm);
      }
      signal_stack::uninstall();
   });
   REQUIRE(installed);
   CHECK(fault_on_caller == call_exit::memory_fault);
   CHECK(kept_after_fault_on_caller);
   CHECK(fault_on_mapped == call_exit::memory_fault);
   CHECK(kept_after_fault_on_mapped);
   CHECK(overflow == overflow_exit::stack_overflow);
   CHECK(kept_after_overflow);
}
#endif

// A host function that exhausts the mapped stack is not unwound: its fault goes to the previous disposition, which
// here ends the process, so the call runs in a child process.
TEST_CASE("A host function that exhausts the mapped stack is not unwound", "[alternate_stack_exit]") {
   struct exhaust_host;
   using rhf_t     = registered_host_functions<exhaust_host>;
   using backend_t = backend<rhf_t, jit>;
   struct exhaust_host {
      void exhaust() { consumed_depth = consume_stack(0); }
      void reenter() {}
   };
   rhf_t::add<&exhaust_host::exhaust>("env", "fail");
   rhf_t::add<&exhaust_host::reenter>("env", "reenter");

   wasm_allocator wa;
   exhaust_host   host;
   backend_t      bkend(alternate_stack_wasm, host, &wa);

   const pid_t child = fork();
   REQUIRE(child >= 0);
   if (child == 0) {
      // The expected fault writes no core file.
      const rlimit no_core = { 0, 0 };
      setrlimit(RLIMIT_CORE, &no_core);
      try {
         bkend.call(host, "env", "host_throw");
      } catch (...) {}
      _exit(EXIT_SUCCESS);
   }
   int status = 0;
   REQUIRE(waitpid(child, &status, 0) == child);
   REQUIRE(WIFSIGNALED(status));
   CHECK((WTERMSIG(status) == SIGSEGV || WTERMSIG(status) == SIGBUS));
}

#endif
