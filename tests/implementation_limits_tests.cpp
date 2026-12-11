#include <algorithm>
#include <vector>
#include <iterator>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>

#include <catch2/catch.hpp>

#include <sysio/vm/backend.hpp>
#include "wasm_config.hpp"
#include "utils.hpp"
#include "wasm_module_builder.hpp"

using namespace sysio;
using namespace sysio::vm;

void host_call() {}

#include "implementation_limits.hpp"

namespace {

wasm_code implementation_limits_wasm_code{
   implementation_limits_wasm + 0,
   implementation_limits_wasm + sizeof(implementation_limits_wasm)};

struct dynamic_options {
   std::uint32_t max_call_depth;
};

}

BACKEND_TEST_CASE( "Test call depth", "[call_depth]") {
   wasm_allocator wa;
   using rhf_t     = sysio::vm::registered_host_functions<standalone_function_t>;
   using backend_t = sysio::vm::backend<rhf_t, TestType>;

   rhf_t::add<&host_call>("env", "host.call");

   backend_t bkend(implementation_limits_wasm_code, get_wasm_allocator());

   rhf_t::resolve(bkend.get_module());

   CHECK(!bkend.call_with_return("env", "call", (uint32_t)250));
   CHECK_THROWS_AS(bkend.call("env", "call", (uint32_t)251), std::exception);
   CHECK(!bkend.call_with_return("env", "call.indirect", (uint32_t)250));
   CHECK_THROWS_AS(bkend.call("env", "call.indirect", (uint32_t)251), std::exception);
   // The host call is added to the recursive function, so we have one fewer frames
   CHECK(!bkend.call_with_return("env", "call.host", (uint32_t)249));
   CHECK_THROWS_AS(bkend.call("env", "call.host", (uint32_t)250), std::exception);
   CHECK(!bkend.call_with_return("env", "call.indirect.host", (uint32_t)249));
   CHECK_THROWS_AS(bkend.call("env", "call.indirect.host", (uint32_t)250), std::exception);
}

BACKEND_TEST_CASE( "Test call depth dynamic", "[call_depth]") {
   wasm_allocator wa;
   using rhf_t     = sysio::vm::registered_host_functions<standalone_function_t>;
   using backend_t = sysio::vm::backend<rhf_t, TestType, dynamic_options>;
   rhf_t::add<&host_call>("env", "host.call");

   backend_t bkend(implementation_limits_wasm_code, nullptr, dynamic_options{151});
   bkend.set_wasm_allocator(&wa);
   bkend.initialize(nullptr);

   rhf_t::resolve(bkend.get_module());

   CHECK(!bkend.call_with_return("env", "call", (uint32_t)150));
   CHECK_THROWS_AS(bkend.call("env", "call", (uint32_t)151), std::exception);
   CHECK(!bkend.call_with_return("env", "call.indirect", (uint32_t)150));
   CHECK_THROWS_AS(bkend.call("env", "call.indirect", (uint32_t)151), std::exception);
   // The host call is added to the recursive function, so we have one fewer frames
   CHECK(!bkend.call_with_return("env", "call.host", (uint32_t)149));
   CHECK_THROWS_AS(bkend.call("env", "call.host", (uint32_t)150), std::exception);
   CHECK(!bkend.call_with_return("env", "call.indirect.host", (uint32_t)149));
   CHECK_THROWS_AS(bkend.call("env", "call.indirect.host", (uint32_t)150), std::exception);

   bkend.initialize(nullptr, dynamic_options{51});

   CHECK(!bkend.call_with_return("env", "call", (uint32_t)50));
   CHECK_THROWS_AS(bkend.call("env", "call", (uint32_t)51), std::exception);
   CHECK(!bkend.call_with_return("env", "call.indirect", (uint32_t)50));
   CHECK_THROWS_AS(bkend.call("env", "call.indirect", (uint32_t)51), std::exception);
   // The host call is added to the recursive function, so we have one fewer frames
   CHECK(!bkend.call_with_return("env", "call.host", (uint32_t)49));
   CHECK_THROWS_AS(bkend.call("env", "call.host", (uint32_t)50), std::exception);
   CHECK(!bkend.call_with_return("env", "call.indirect.host", (uint32_t)49));
   CHECK_THROWS_AS(bkend.call("env", "call.indirect.host", (uint32_t)50), std::exception);

   // Very large call depth requires dynamically allocating a new stack
   bkend.initialize(nullptr, dynamic_options{1024*1024});

   CHECK(!bkend.call_with_return("env", "call", (uint32_t)1024*1024 - 1));
}

BACKEND_TEST_CASE("Call depth limits of zero, one and two are enforced alike", "[call_depth]") {
   wasm_allocator wa;
   using rhf_t     = sysio::vm::registered_host_functions<standalone_function_t>;
   using backend_t = sysio::vm::backend<rhf_t, TestType, dynamic_options>;
   rhf_t::add<&host_call>("env", "host.call");

   backend_t bkend(implementation_limits_wasm_code, nullptr, dynamic_options{ 251 });
   bkend.set_wasm_allocator(&wa);
   rhf_t::resolve(bkend.get_module());

   // A limit of N allows N frames, the exported function's included; "call"(n) runs n + 1 frames.
   bkend.initialize(nullptr, dynamic_options{ 0 });
   CHECK_THROWS_AS(bkend.call("env", "call", uint32_t{ 0 }), std::exception);
   CHECK_THROWS_AS(bkend.call("env", "call", uint32_t{ 1 }), std::exception);
   bkend.initialize(nullptr, dynamic_options{ 1 });
   CHECK(!bkend.call_with_return("env", "call", uint32_t{ 0 }));
   CHECK_THROWS_AS(bkend.call("env", "call", uint32_t{ 1 }), std::exception);
   bkend.initialize(nullptr, dynamic_options{ 2 });
   CHECK(!bkend.call_with_return("env", "call", uint32_t{ 1 }));
   CHECK_THROWS_AS(bkend.call("env", "call", uint32_t{ 2 }), std::exception);

   // Every JIT reports the exhausted call depth as the same stack overflow trap.
   if constexpr (TestType::is_jit) {
      std::string detail;
      try {
         bkend.call("env", "call", uint32_t{ 2 });
      } catch (const wasm_interpreter_exception& e) { detail = e.detail(); }
      CHECK(detail == stack_overflow_message);
   }
}

// A host function's frame takes a level of the call depth, like a function of the module's, whether a module function
// calls it or the embedder calls it directly; a call it makes back into the module needs one more, and gives it back
// whether it runs or fails. Arguments are checked before the call depth.
BACKEND_TEST_CASE("Host functions that call back into the module take a call-depth level", "[call_depth]") {
   struct reentry_host;
   using rhf_t     = sysio::vm::registered_host_functions<reentry_host>;
   using backend_t = sysio::vm::backend<rhf_t, TestType, dynamic_options>;
   struct reentry_host {
      backend_t*  bkend             = nullptr;
      bool        nested_ran        = false;
      bool        second_nested_ran = false;
      std::string wrong_args_detail;
      /// Calls the module's leaf function and returns whether the call ran.
      bool call_leaf() {
         try {
            bkend->call(*this, "env", "leaf");
            return true;
         } catch (const sysio::vm::exception&) { return false; }
      }
      /// Calls the leaf twice, recording whether each call ran.
      void reenter() {
         nested_ran        = call_leaf();
         second_nested_ran = call_leaf();
      }
      /// Calls the leaf with an argument it does not take, recording the failure.
      void reenter_wrong_args() {
         try {
            bkend->call(*this, "env", "leaf", uint32_t{ 0 });
         } catch (const sysio::vm::exception& e) { wrong_args_detail = e.detail(); }
      }
   };
   rhf_t::template add<&reentry_host::reenter>("env", "reenter");
   rhf_t::template add<&reentry_host::reenter_wrong_args>("env", "reenter_wrong_args");

   namespace wmb = wasm_module_builder;
   using O       = opcodes;
   // Functions 0 and 1 are the imports; 2 is a leaf; 3 calls import 0.
   std::vector<uint8_t> wasm =
         wmb::build({ .types     = { { {}, std::nullopt } },
                      .imports   = { { "env", "reenter", 0 }, { "env", "reenter_wrong_args", 0 } },
                      .functions = { { 0, {}, { O::end } }, { 0, {}, { O::call, 0, O::end } } },
                      .exports   = { { "reenter", 0 },
                                     { "reenter_wrong_args", 1 },
                                     { "leaf", 2 },
                                     { "via_module", 3 } } });
   wasm_allocator wa;
   reentry_host   host;
   backend_t      bkend(wasm, nullptr, dynamic_options{ 251 });
   host.bkend = &bkend;
   bkend.set_wasm_allocator(&wa);
   rhf_t::resolve(bkend.get_module());

   struct reentry_case {
      const char*   entry;
      std::uint32_t limit;
      bool          nested_runs;
   };
   // Frames: the host function directly, then the leaf; or the module function, the host function and the leaf.
   const std::vector<reentry_case> cases = {
      { "reenter", 1, false }, { "reenter", 2, true }, { "via_module", 2, false }, { "via_module", 3, true },
   };
   for (const reentry_case& c : cases) {
      INFO(c.entry << " at limit " << c.limit);
      bkend.initialize(&host, dynamic_options{ c.limit });
      host.nested_ran        = !c.nested_runs;
      host.second_nested_ran = !c.nested_runs;
      CHECK_NOTHROW(bkend.call(host, "env", c.entry));
      CHECK(host.nested_ran == c.nested_runs);
      CHECK(host.second_nested_ran == c.nested_runs);
      if constexpr (TestType::is_jit) {
         const char*   context   = reinterpret_cast<const char*>(&bkend.get_context());
         std::uint32_t remaining = 0;
         std::memcpy(&remaining, context + jit_execution_context<rhf_t>::remaining_call_depth_offset(),
                     sizeof(remaining));
         CHECK(remaining == c.limit);
      }
   }

   // With no level left, a call with arguments its function does not take fails on its arguments.
   bkend.initialize(&host, dynamic_options{ 1 });
   CHECK_NOTHROW(bkend.call(host, "env", "reenter_wrong_args"));
   CHECK(host.wrong_args_detail == "wrong number of arguments");
}

#if SYS_VM_HAS_JIT_BACKEND
// At the largest limit, a host function's call back into the module takes one level and gives it back. Both entries
// dispatch straight to imports, so no native stack is sized for the limit.
TEST_CASE("A call back into the module at the largest call depth limit takes one level", "[call_depth]") {
   struct counter_host;
   using rhf_t     = sysio::vm::registered_host_functions<counter_host>;
   using backend_t = sysio::vm::backend<rhf_t, jit, dynamic_options>;
   using context_t = jit_execution_context<rhf_t>;
   struct counter_host {
      backend_t*    bkend      = nullptr;
      std::uint32_t seen_depth = 0;
      /// The context's call-depth counter.
      std::uint32_t remaining() const {
         std::uint32_t value = 0;
         std::memcpy(&value,
                     reinterpret_cast<const char*>(&bkend->get_context()) + context_t::remaining_call_depth_offset(),
                     sizeof(value));
         return value;
      }
      void reenter() { bkend->call(*this, "env", "observe"); }
      void observe() { seen_depth = remaining(); }
   };
   rhf_t::add<&counter_host::reenter>("env", "reenter");
   rhf_t::add<&counter_host::observe>("env", "observe");
   constexpr std::uint32_t largest_limit = std::numeric_limits<std::uint32_t>::max();

   namespace wmb = wasm_module_builder;
   std::vector<uint8_t> wasm = wmb::build({ .types   = { { {}, std::nullopt } },
                                            .imports = { { "env", "reenter", 0 }, { "env", "observe", 0 } },
                                            .exports = { { "reenter", 0 }, { "observe", 1 } } });
   wasm_allocator wa;
   counter_host   host;
   backend_t      bkend(wasm, nullptr, dynamic_options{ largest_limit });
   host.bkend = &bkend;
   bkend.set_wasm_allocator(&wa);
   bkend.initialize(&host);
   rhf_t::resolve(bkend.get_module());

   CHECK_NOTHROW(bkend.call(host, "env", "reenter"));
   CHECK(host.seen_depth == largest_limit - 1);
   CHECK(host.remaining() == largest_limit);
}
#endif

#if SYS_VM_HAS_JIT_BACKEND
// The interpreter allocates its call stack for the whole limit up front, so it is not run at this limit here. The
// x86_64 JIT reserves, without committing, hundreds of GiB of native stack for it; the AArch64 JIT, whose frames take
// more, would reserve terabytes, so on AArch64 only the kept limit is checked and the budget arithmetic below.
TEST_CASE("The largest call depth limit is kept, and a shallow call runs under it", "[call_depth]") {
   wasm_allocator wa;
   using rhf_t     = sysio::vm::registered_host_functions<standalone_function_t>;
   using backend_t = sysio::vm::backend<rhf_t, jit, dynamic_options>;
   using context_t = jit_execution_context<rhf_t>;
   rhf_t::add<&host_call>("env", "host.call");
   constexpr std::uint32_t largest_limit = std::numeric_limits<std::uint32_t>::max();

   backend_t bkend(implementation_limits_wasm_code, nullptr, dynamic_options{ largest_limit });
   bkend.set_wasm_allocator(&wa);
   bkend.initialize(nullptr);
   rhf_t::resolve(bkend.get_module());

#if !SYS_VM_HAS_AARCH64_JIT_BACKEND
   CHECK(!bkend.call_with_return("env", "call", uint32_t{ 250 }));
   CHECK(!bkend.call_with_return("env", "call.indirect", uint32_t{ 250 }));
#endif
   const char*   context   = reinterpret_cast<const char*>(&bkend.get_context());
   std::uint32_t remaining = 0;
   std::memcpy(&remaining, context + context_t::remaining_call_depth_offset(), sizeof(remaining));
   CHECK(remaining == largest_limit);

#if !SYS_VM_HAS_AARCH64_JIT_BACKEND
   // Ten live operands per frame: the native stack reserved for the whole limit is hundreds of GiB, more than the
   // memory of most hosts, and is only reserved, not committed.
   namespace wmb = wasm_module_builder;
   std::vector<uint8_t> operands_wasm =
         wmb::build({ .types     = { { {}, std::nullopt } },
                      .functions = { { 0, {},
                                       wmb::concat({ wmb::repeat(wmb::i32_const(0), 10),
                                                     wmb::repeat({ opcodes::drop }, 10), { opcodes::end } }) } },
                      .exports   = { { "operands", 0 } } });
   backend<std::nullptr_t, jit, dynamic_options> operands(operands_wasm, nullptr, dynamic_options{ largest_limit });
   operands.set_wasm_allocator(&wa);
   operands.initialize(nullptr);
   CHECK_NOTHROW(operands("env", "operands"));
#endif
}
#endif

TEST_CASE("Native stack budgets for the largest call depth limit do not wrap", "[call_depth]") {
   // The largest limit plus the entry level.
   constexpr std::size_t levels = std::size_t{ std::numeric_limits<std::uint32_t>::max() } + 1;
   constexpr std::size_t slot   = sizeof(native_value);
   CHECK(x86_64_native_stack_bytes(3, levels, 2) == ((3 + 2) * levels + 2 + 4) * slot);
   CHECK_THROWS_AS(x86_64_native_stack_bytes(std::uint64_t{ 1 } << 32, levels, 0), wasm_bad_alloc);
   CHECK_THROWS_AS(x86_64_native_stack_bytes(std::numeric_limits<std::uint64_t>::max() - 1, 1, 0), wasm_bad_alloc);
#if SYS_VM_HAS_AARCH64_JIT_BACKEND
   CHECK(aarch64_native_stack_bytes(3, 1, levels) == aarch64_native_stack_bytes(3, 1, 1) * levels);
   CHECK_THROWS_AS(aarch64_native_stack_bytes(std::uint64_t{ 1 } << 32, 1, levels), wasm_bad_alloc);
#endif
}
