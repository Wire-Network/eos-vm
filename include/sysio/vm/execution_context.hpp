#pragma once

#include <sysio/vm/allocator.hpp>
#include <sysio/vm/config.hpp>
#include <sysio/vm/constants.hpp>
#include <sysio/vm/exceptions.hpp>
#include <sysio/vm/execution_interface.hpp>
#include <sysio/vm/host_function.hpp>
#include <sysio/vm/opcodes.hpp>
#include <sysio/vm/signals.hpp>
#include <sysio/vm/types.hpp>
#include <sysio/vm/utils.hpp>
#include <sysio/vm/wasm_stack.hpp>

#if SYS_VM_HAS_AARCH64_JIT_BACKEND
#   include <sysio/vm/aarch64.hpp>
#endif

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <optional>
#include <signal.h>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>

// OSX requires _XOPEN_SOURCE to #include <ucontext.h>
#ifdef __APPLE__
#   ifndef _XOPEN_SOURCE
#      define _XOPEN_SOURCE 700
#   endif
#endif
#include <ucontext.h>

namespace sysio { namespace vm {

   struct null_host_functions {
      template <typename... A>
      void operator()(A&&...) const {
         SYS_VM_ASSERT(false, wasm_interpreter_exception,
                       "Should never get here because it's impossible to link a module "
                       "that imports any host functions, when no host functions are available");
      }
   };

   namespace detail {
      template <typename HostFunctions>
      struct host_type {
         using type = typename HostFunctions::host_type_t;
      };
      template <>
      struct host_type<std::nullptr_t> {
         using type = std::nullptr_t;
      };

      template <typename HF>
      using host_type_t = typename host_type<HF>::type;

      template <typename HostFunctions>
      struct type_converter {
         using type = typename HostFunctions::type_converter_t;
      };
      template <>
      struct type_converter<std::nullptr_t> {
         using type = sysio::vm::type_converter<std::nullptr_t, sysio::vm::execution_interface>;
      };

      template <typename HF>
      using type_converter_t = typename type_converter<HF>::type;

      template <typename HostFunctions>
      struct host_invoker {
         using type = HostFunctions;
      };
      template <>
      struct host_invoker<std::nullptr_t> {
         using type = null_host_functions;
      };
      template <typename HF>
      using host_invoker_t = typename host_invoker<HF>::type;
   } // namespace detail

   template <typename Derived, typename Host, bool IsJit>
   class execution_context_base {
      using host_type = detail::host_type_t<Host>;

    public:
      Derived& derived() { return static_cast<Derived&>(*this); }
      execution_context_base() {}
      execution_context_base(module* m) : _mod(m) {}

      inline void initialize_globals() {
         if constexpr (IsJit) {
            return initialize_globals_impl(*_mod->jit_mod);
         } else {
            return initialize_globals_impl(*_mod);
         }
      }

      template <typename Module>
      inline void initialize_globals_impl(const Module& mod) {
         SYS_VM_ASSERT(_globals.empty(), wasm_memory_exception, "initialize_globals called on non-empty _globals");
         _globals.reserve(mod.globals.size());
         for (uint32_t i = 0; i < mod.globals.size(); i++) { _globals.emplace_back(mod.globals[i].init); }
      }

      inline int32_t grow_linear_memory(int32_t pages) {
         if constexpr (IsJit) {
            return grow_linear_memory_impl(*_mod->jit_mod, pages);
         } else {
            return grow_linear_memory_impl(*_mod, pages);
         }
      }

      template <typename Module>
      inline int32_t grow_linear_memory_impl(const Module& mod, int32_t pages) {
         const int32_t sz = _wasm_alloc->get_current_page();
         if (pages < 0) {
            if (sz + pages < 0)
               return -1;
            _wasm_alloc->free<char>(-pages);
         } else {
            if (!mod.memories.size() || _max_pages - sz < static_cast<uint32_t>(pages) ||
                (mod.memories[0].limits.flags && (static_cast<int32_t>(mod.memories[0].limits.maximum) - sz < pages)))
               return -1;
            _wasm_alloc->alloc<char>(pages);
         }
         return sz;
      }

      inline int32_t current_linear_memory() const { return _wasm_alloc->get_current_page(); }
      inline void    exit(std::error_code err = std::error_code()) {
         // FIXME: system_error?
         _error_code = err;
         throw wasm_exit_exception{ "Exiting" };
      }

      inline void        set_module(module* mod) { _mod = mod; }
      inline module&     get_module() { return *_mod; }
      inline void        set_wasm_allocator(wasm_allocator* alloc) { _wasm_alloc = alloc; }
      inline auto        get_wasm_allocator() { return _wasm_alloc; }
      inline char*       linear_memory() { return _linear_memory; }
      inline auto&       get_operand_stack() { return _os; }
      inline const auto& get_operand_stack() const { return _os; }
      inline auto        get_interface() { return execution_interface{ _linear_memory, &_os }; }
      void               set_max_pages(std::uint32_t max_pages) {
         _max_pages = std::min(max_pages, static_cast<std::uint32_t>(vm::max_pages));
      }

      inline std::error_code get_error_code() const { return _error_code; }

      template <typename Module>
      inline void reset(Module& mod) {
         SYS_VM_ASSERT(_mod->error == nullptr, wasm_interpreter_exception, _mod->error);

         // Reset the capacity of underlying memory used by operand stack if it is
         // greater than initial_stack_size
         _os.reset_capacity();

         _linear_memory = _wasm_alloc->get_base_ptr<char>();
         if (mod.memories.size()) {
            SYS_VM_ASSERT(mod.memories[0].limits.initial <= _max_pages, wasm_bad_alloc,
                          "Cannot allocate initial linear memory.");
            _wasm_alloc->reset(mod.memories[0].limits.initial);
         } else
            _wasm_alloc->reset();

         for (uint32_t i = 0; i < mod.data.size(); i++) {
            const auto& data_seg         = mod.data[i];
            uint32_t    offset           = data_seg.offset.value.i32; // force to unsigned
            auto        available_memory = mod.memories[0].limits.initial * static_cast<uint64_t>(page_size);
            auto        required_memory  = static_cast<uint64_t>(offset) + data_seg.data.size();
            SYS_VM_ASSERT(required_memory <= available_memory, wasm_memory_exception, "data out of range");
            auto addr = _linear_memory + offset;
            if (data_seg.data.size())
               memcpy((char*)(addr), data_seg.data.data(), data_seg.data.size());
         }

         // Globals can be different from one WASM code to another.
         // Need to clear _globals at the start of an execution.
         _globals.clear();
         _globals.reserve(mod.globals.size());
         for (uint32_t i = 0; i < mod.globals.size(); i++) { _globals.emplace_back(mod.globals[i].init); }
      }

      template <typename Visitor, typename... Args>
      inline std::optional<operand_stack_elem> execute(host_type* host, Visitor&& visitor, const std::string_view func,
                                                       Args&&... args) {
         uint32_t func_index = _mod->get_exported_function(func);
         return derived().execute(host, std::forward<Visitor>(visitor), func_index, std::forward<Args>(args)...);
      }

      template <typename Visitor, typename... Args>
      inline void execute_start(host_type* host, Visitor&& visitor) {
         if (_mod->start != std::numeric_limits<uint32_t>::max())
            derived().execute(host, std::forward<Visitor>(visitor), _mod->start);
      }

    protected:
      template <typename Func_type, typename... Args>
      static void type_check_args(const Func_type& ft, Args&&...) {
         SYS_VM_ASSERT(sizeof...(Args) == ft.param_types.size(), wasm_interpreter_exception,
                       "wrong number of arguments");
         uint32_t i = 0;
         SYS_VM_ASSERT(
               (... && (to_wasm_type_v<detail::type_converter_t<Host>, std::decay_t<Args>> == ft.param_types.at(i++))),
               wasm_interpreter_exception, "unexpected argument type");
      }

      /// Raises the trap for a fault in generated code. SIGFPE comes from an integer division, which the
      /// interpreter reports as wasm_interpreter_exception.
      static void handle_signal(int sig) {
         switch (sig) {
            case SIGFPE: throw wasm_interpreter_exception{ "integer divide by zero or overflow" };
            case SIGSEGV:
            case SIGBUS:
            case SIGILL: break;
            default:
               /* TODO fix this */
               assert(!"??????");
         }
         throw wasm_memory_exception{ "wasm memory out-of-bounds" };
      }

      char*                        _linear_memory = nullptr;
      module*                      _mod           = nullptr;
      wasm_allocator*              _wasm_alloc;
      uint32_t                     _max_pages = max_pages;
      detail::host_invoker_t<Host> _rhf;
      std::error_code              _error_code;
      operand_stack                _os;
      std::vector<init_expr>       _globals;
   };

   struct jit_visitor {
      template <typename T>
      jit_visitor(T&&) {}
   };

   template <typename Host>
   class null_execution_context : public execution_context_base<null_execution_context<Host>, Host, false> {
      using base_type = execution_context_base<null_execution_context<Host>, Host, false>;

    public:
      null_execution_context() {}
      null_execution_context(module& m, std::uint32_t max_call_depth) : base_type(&m) {}
   };

   template <bool EnableBacktrace>
   struct frame_info_holder {};
   template <>
   struct frame_info_holder<true> {
      void* volatile _bottom_frame = nullptr;
      void* volatile _top_frame    = nullptr;
   };

   /// Native stack, in bytes, that x86_64 generated code entered with `arg_count` arguments uses across `call_levels`
   /// nested calls: per level, a frame pointer, a return address and `maximum_stack` slots, plus the entry arguments
   /// and scratch slots.
   /// @throws wasm_bad_alloc when the size overflows.
   inline std::size_t x86_64_native_stack_bytes(uint64_t maximum_stack, std::size_t call_levels,
                                                std::size_t arg_count) {
      constexpr std::size_t frame_slots   = 2; // frame pointer and return address
      constexpr std::size_t scratch_slots = 4;
      std::size_t level_slots = 0;
      std::size_t slots       = 0;
      std::size_t bytes       = 0;
      const bool  overflow    = __builtin_add_overflow(maximum_stack, frame_slots, &level_slots) ||
                            __builtin_mul_overflow(level_slots, call_levels, &slots) ||
                            __builtin_add_overflow(slots, arg_count + scratch_slots, &slots) ||
                            __builtin_mul_overflow(slots, sizeof(native_value), &bytes);
      SYS_VM_ASSERT(!overflow, wasm_bad_alloc, "x86_64 JIT native stack size overflows");
      return bytes;
   }

   template <typename Host, bool EnableBacktrace = false>
   class jit_execution_context
       : public frame_info_holder<EnableBacktrace>,
         public execution_context_base<jit_execution_context<Host, EnableBacktrace>, Host, true> {
      using base_type = execution_context_base<jit_execution_context<Host, EnableBacktrace>, Host, true>;
      using host_type = detail::host_type_t<Host>;

    public:
      using base_type::_error_code;
      using base_type::_globals;
      using base_type::_mod;
      using base_type::_rhf;
      using base_type::base_type;
      using base_type::execute;
      using base_type::get_interface;
      using base_type::get_operand_stack;
      using base_type::handle_signal;
      using base_type::linear_memory;

      jit_execution_context() {}

      jit_execution_context(module& m, std::uint32_t max_call_depth)
          : base_type(&m), _remaining_call_depth(max_call_depth) {}

      void set_max_call_depth(std::uint32_t max_call_depth) { _remaining_call_depth = max_call_depth; }

      /// Returns the byte offset used by JIT backends that update call depth inline.
#if defined(__clang__)
#   pragma clang diagnostic push
#   pragma clang diagnostic ignored "-Winvalid-offsetof"
#elif defined(__GNUC__)
#   pragma GCC diagnostic push
#   pragma GCC diagnostic ignored "-Winvalid-offsetof"
#endif
      static constexpr std::size_t remaining_call_depth_offset() {
         return offsetof(jit_execution_context, _remaining_call_depth);
      }
#if SYS_VM_HAS_AARCH64_JIT_BACKEND
      /// Returns the byte offset of the timeout flag pointer the AArch64 JIT polls.
      static constexpr std::size_t timeout_flag_offset() { return offsetof(jit_execution_context, _timeout_flag); }
#endif
#if defined(__clang__)
#   pragma clang diagnostic pop
#elif defined(__GNUC__)
#   pragma GCC diagnostic pop
#endif

      inline native_value call_host_function(native_value* stack, uint32_t index) {
         const auto& ft         = _mod->jit_mod->get_function_type(index);
         uint32_t    num_params = ft.param_types.size();
#ifndef NDEBUG
         uint32_t original_operands = get_operand_stack().size();
#endif
         for (uint32_t i = 0; i < ft.param_types.size(); ++i) {
            switch (ft.param_types[i]) {
               case i32: get_operand_stack().push(i32_const_t{ stack[num_params - i - 1].i32 }); break;
               case i64: get_operand_stack().push(i64_const_t{ stack[num_params - i - 1].i64 }); break;
               case f32: get_operand_stack().push(f32_const_t{ stack[num_params - i - 1].f32 }); break;
               case f64: get_operand_stack().push(f64_const_t{ stack[num_params - i - 1].f64 }); break;
               default: assert(!"Unexpected type in param_types.");
            }
         }
         _rhf(_host, get_interface(), _mod->jit_mod->import_functions[index]);
         native_value result{ uint64_t{ 0 } };
         // guarantee that the junk bits are zero, to avoid problems.
         auto set_result = [&result](auto val) { std::memcpy(&result, &val, sizeof(val)); };
         if (ft.return_count) {
            operand_stack_elem el = get_operand_stack().pop();
            switch (ft.return_type) {
               case i32: set_result(el.to_ui32()); break;
               case i64: set_result(el.to_ui64()); break;
               case f32: set_result(el.to_f32()); break;
               case f64: set_result(el.to_f64()); break;
               default: assert(!"Unexpected function return type.");
            }
         }

         assert(get_operand_stack().size() == original_operands);
         return result;
      }

      inline void reset() {
         base_type::reset(*(_mod->jit_mod));
         get_operand_stack().eat(0);
      }

      template <typename... Args>
      inline std::optional<operand_stack_elem> execute(host_type* host, jit_visitor, uint32_t func_index,
                                                       Args&&... args) {
         auto saved_host                 = _host;
         auto saved_os_size              = get_operand_stack().size();
         auto saved_remaining_call_depth = _remaining_call_depth;
         const bool saved_executing      = _executing;
#if SYS_VM_HAS_AARCH64_JIT_BACKEND
         const std::atomic<bool>* const saved_timeout_flag = _timeout_flag;
#endif
         auto g                          = scope_guard([&]() {
            _host                 = saved_host;
            _remaining_call_depth = saved_remaining_call_depth;
            _executing            = saved_executing;
#if SYS_VM_HAS_AARCH64_JIT_BACKEND
            _timeout_flag = saved_timeout_flag;
#endif
            get_operand_stack().eat(saved_os_size);
         });

         _host = host;
#if SYS_VM_HAS_AARCH64_JIT_BACKEND
         _timeout_flag = active_timed_run_has_timed_out ? active_timed_run_has_timed_out : &never_timed_out;
#endif

         SYS_VM_ASSERT(func_index < _mod->jit_mod->get_imported_functions_size() + _mod->jit_mod->functions.size(),
                       wasm_interpreter_exception, "cannot execute function, function not found");
         // The arguments are checked before the call depth, as in the interpreter.
         const auto& ft = _mod->jit_mod->get_function_type(func_index);
         this->type_check_args(ft, std::forward<Args>(args)...); // args not modified by type_check_args
         // The entry frame takes one level of the call depth, as in the interpreter. Called from a host function of an
         // active run, the field holds the levels left to that host function's frame, its own included.
         if (_executing) {
            SYS_VM_ASSERT(_remaining_call_depth > 1, wasm_interpreter_exception, stack_overflow_message);
            --_remaining_call_depth;
         }
         SYS_VM_ASSERT(_remaining_call_depth != 0, wasm_interpreter_exception, stack_overflow_message);
         _executing = true;
         native_value result;

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-value"
         // Calling execute() with no `args` (i.e. `execute(host_type,jit_visitor,uint32_t)`) results in a "statement
         // has no effect [-Werror=unused-value]" warning on this line. Dissable warning.
         native_value args_raw[] = { transform_arg(std::forward<Args>(args))... };
#pragma GCC diagnostic pop

         try {
            if (func_index < _mod->jit_mod->get_imported_functions_size()) {
               std::reverse(args_raw + 0, args_raw + sizeof...(Args));
               result = call_host_function(args_raw, func_index);
            } else {
#if SYS_VM_HAS_AARCH64_JIT_BACKEND
               // Generated code and the host functions it calls run in the default floating-point mode, as x86_64
               // loads the default MXCSR; the caller's mode comes back however the run ends.
               const uint64_t caller_fpcr = read_fpcr();
               write_fpcr(default_fpcr);
               auto restore_fpcr = scope_guard{ [caller_fpcr]() { write_fpcr(caller_fpcr); } };
#elif SYS_VM_HAS_JIT_BACKEND && SYS_VM_TARGET_X86_64
               // The entry trampoline loads the default MXCSR and restores the caller's when generated code returns; a
               // trap leaves past that restore, so the caller's mode comes back here however the run ends.
               const uint32_t caller_mxcsr = read_mxcsr();
               auto           restore_mxcsr = scope_guard{ [caller_mxcsr]() { write_mxcsr(caller_mxcsr); } };
#endif
               stack_allocator alt_stack(native_stack_bytes(sizeof...(Args)));
               using jit_fn_type =
                     std::conditional_t<sys_vm_has_aarch64_jit_backend, native_value (*)(void*, void*, native_value*),
                                        native_value (*)(void*, void*)>;
               auto fn = reinterpret_cast<jit_fn_type>(
                     _mod->jit_mod->jit_code_offset[func_index - _mod->jit_mod->get_imported_functions_size()] +
                     _mod->allocator._code_base);

               // The signal frame is set up on the stack the generated code runs on, so every siglongjmp out of
               // generated code, a host call or the signal handler stays on that stack.
               auto run_generated_code = [&]() {
                  vm::invoke_with_signal_handler(
                        [&]() { result = execute<sizeof...(Args)>(args_raw, fn, this, base_type::linear_memory()); },
                        &handle_signal, _mod->allocator, base_type::get_wasm_allocator());
               };

               if constexpr (EnableBacktrace) {
                  sigset_t block_mask;
                  sigemptyset(&block_mask);
                  sigaddset(&block_mask, SIGPROF);
                  pthread_sigmask(SIG_BLOCK, &block_mask, nullptr);
                  auto restore = scope_guard{ [this, &block_mask] {
                     this->_top_frame    = nullptr;
                     this->_bottom_frame = nullptr;
                     pthread_sigmask(SIG_UNBLOCK, &block_mask, nullptr);
                  } };

                  alt_stack.run(run_generated_code);
               } else {
                  alt_stack.run(run_generated_code);
               }
            }
         } catch (wasm_exit_exception&) { return {}; }

         if (!ft.return_count)
            return {};
         else
            switch (ft.return_type) {
               case i32: return { i32_const_t{ result.i32 } };
               case i64: return { i64_const_t{ result.i64 } };
               case f32: return { f32_const_t{ result.f32 } };
               case f64: return { f64_const_t{ result.f64 } };
               default: assert(!"Unexpected function return type");
            }
         __builtin_unreachable();
      }

#if SYS_VM_HAS_JIT_PROFILE
      int backtrace(void** out, int count, void* uc) const {
         static_assert(EnableBacktrace);
         void* end = this->_top_frame;
         if (end == nullptr)
            return 0;
         void* rbp;
         int   i = 0;
         if (this->_bottom_frame) {
            rbp = this->_bottom_frame;
         } else if (count != 0) {
            if (uc) {
#   ifdef __APPLE__
               auto rip = reinterpret_cast<unsigned char*>(static_cast<ucontext_t*>(uc)->uc_mcontext->__ss.__rip);
               rbp      = reinterpret_cast<void*>(static_cast<ucontext_t*>(uc)->uc_mcontext->__ss.__rbp);
               auto rsp = reinterpret_cast<void*>(static_cast<ucontext_t*>(uc)->uc_mcontext->__ss.__rsp);
#   elif defined __FreeBSD__
               auto rip = reinterpret_cast<unsigned char*>(static_cast<ucontext_t*>(uc)->uc_mcontext.mc_rip);
               rbp      = reinterpret_cast<void*>(static_cast<ucontext_t*>(uc)->uc_mcontext.mc_rbp);
               auto rsp = reinterpret_cast<void*>(static_cast<ucontext_t*>(uc)->uc_mcontext.mc_rsp);
#   else
               auto rip = reinterpret_cast<unsigned char*>(static_cast<ucontext_t*>(uc)->uc_mcontext.gregs[REG_RIP]);
               rbp      = reinterpret_cast<void*>(static_cast<ucontext_t*>(uc)->uc_mcontext.gregs[REG_RBP]);
               auto rsp = reinterpret_cast<void*>(static_cast<ucontext_t*>(uc)->uc_mcontext.gregs[REG_RSP]);
#   endif
               out[i++] = rip;
               // If we were interrupted in the function prologue or epilogue,
               // avoid dropping the parent frame.
               auto code_base = reinterpret_cast<const unsigned char*>(_mod->allocator.get_code_start());
               auto code_end  = code_base + _mod->allocator._code_size;
               if (rip >= code_base && rip < code_end && count > 1) {
                  // function prologue
                  if (*reinterpret_cast<const unsigned char*>(rip) == 0x55) {
                     if (rip != *static_cast<void**>(rsp)) { // Ignore fake frame set up for softfloat calls
                        out[i++] = *static_cast<void**>(rsp);
                     }
                  } else if (rip[0] == 0x48 && rip[1] == 0x89 && (rip[2] == 0xe5 || rip[2] == 0x27)) {
                     if ((rip - 1) != static_cast<void**>(rsp)[1]) { // Ignore fake frame set up for softfloat calls
                        out[i++] = static_cast<void**>(rsp)[1];
                     }
                  }
                  // function epilogue
                  else if (rip[0] == 0xc3) {
                     out[i++] = *static_cast<void**>(rsp);
                  }
               }
            } else {
               rbp = __builtin_frame_address(0);
            }
         }
         while (i < count) {
            void* rip = static_cast<void**>(rbp)[1];
            if (rbp == end)
               break;
            out[i++] = rip;
            rbp      = *static_cast<void**>(rbp);
         }
         return i;
      }
#endif

#if SYS_VM_HAS_JIT_BACKEND
      static constexpr bool async_backtrace() { return EnableBacktrace; }
#endif

      inline int32_t get_global_i32(uint32_t index) { return _globals[index].value.i32; }

      inline int64_t get_global_i64(uint32_t index) { return _globals[index].value.i64; }

      inline uint32_t get_global_f32(uint32_t index) { return _globals[index].value.f32; }

      inline uint64_t get_global_f64(uint32_t index) { return _globals[index].value.f64; }

      inline void set_global_i32(uint32_t index, int32_t value) { _globals[index].value.i32 = value; }

      inline void set_global_i64(uint32_t index, int64_t value) { _globals[index].value.i64 = value; }

      inline void set_global_f32(uint32_t index, uint32_t value) { _globals[index].value.f32 = value; }

      inline void set_global_f64(uint32_t index, uint64_t value) { _globals[index].value.f64 = value; }

    protected:
      /// Native stack, in bytes, for generated code entered with `arg_count` arguments and running to the call-depth
      /// limit.
      std::size_t native_stack_bytes(std::size_t arg_count) const {
         const std::size_t call_levels = std::size_t{ _remaining_call_depth } + 1;
#if SYS_VM_HAS_AARCH64_JIT_BACKEND
         (void)arg_count; // The entry arguments stay on the caller's stack.
         return aarch64_native_stack_bytes(_mod->maximum_stack, _mod->maximum_param_count, call_levels);
#else
         return x86_64_native_stack_bytes(_mod->maximum_stack, call_levels, arg_count);
#endif
      }

      template <typename T>
      native_value transform_arg(T&& value) {
         // make sure that the garbage bits are always zero.
         native_value result;
         std::memset(&result, 0, sizeof(result));
         auto tc                = detail::type_converter_t<Host>{ _host, get_interface() };
         auto transformed_value = detail::resolve_result(tc, std::decay_t<T>(std::forward<T>(value))).data;
         std::memcpy(&result, &transformed_value, sizeof(transformed_value));
         return result;
      }

#if SYS_VM_HAS_JIT_BACKEND && SYS_VM_TARGET_X86_64
      /// Reads the SSE control and status register.
      static uint32_t read_mxcsr() {
         uint32_t value = 0;
         asm volatile("stmxcsr %0" : "=m"(value));
         return value;
      }

      /// Writes the SSE control and status register.
      static void write_mxcsr(uint32_t value) { asm volatile("ldmxcsr %0" : : "m"(value)); }

      /* TODO abstract this and clean this up a bit, this really doesn't belong here */
      template <int Count>
      static native_value execute(native_value* data, native_value (*fun)(void*, void*), jit_execution_context* context,
                                  void* linear_memory) {
         static_assert(sizeof(native_value) == 8, "8-bytes expected for native_value");
         native_value result;
         unsigned     stack_check = context->_remaining_call_depth;
         // TODO refactor this whole thing to not need all of this, should be generated from the backend
         // currently ignoring register c++17 warning
         register void* caller_sp asm("r12") = nullptr;
         // 0x1f80 is the default MXCSR value
#   define ASM_CODE(before, after)                                                                                     \
      asm volatile(                                                                                                    \
            "mov %%rsp, %[caller_sp]; "                                                                                \
            "sub $0x98, %%rsp; " /* red-zone + 24 bytes*/                                                              \
            "mov %[caller_sp], (%%rsp); "                                                                              \
            "stmxcsr 16(%%rsp); "                                                                                      \
            "mov $0x1f80, %%rax; "                                                                                     \
            "mov %%rax, 8(%%rsp); "                                                                                    \
            "ldmxcsr 8(%%rsp); "                                                                                       \
            "mov %[Count], %%rax; "                                                                                    \
            "test %%rax, %%rax; "                                                                                      \
            "jz 2f; "                                                                                                  \
            "1: "                                                                                                      \
            "movq (%[data]), %%r8; "                                                                                   \
            "lea 8(%[data]), %[data]; "                                                                                \
            "pushq %%r8; "                                                                                             \
            "dec %%rax; "                                                                                              \
            "jnz 1b; "                                                                                                 \
            "2: " before "callq *%[fun]; " after "add %[StackOffset], %%rsp; "                                         \
            "ldmxcsr 16(%%rsp); "                                                                                      \
            "mov (%%rsp), %%rsp; " /* Force explicit register allocation, because otherwise it's too hard to get the   \
                                      clobbers right. */                                                               \
            : [result] "=&a"(result), /* output, reused as a scratch register */                                       \
              [data] "+d"(data), [fun] "+c"(fun), /* input only, but may be clobbered */                               \
              [caller_sp] "+r"(caller_sp)         /* scratch */                                                        \
            : [context] "D"(context), [linear_memory] "S"(linear_memory), [StackOffset] "n"(Count * 8),                \
              [Count] "n"(Count), "b"(stack_check) /* input */                                                         \
            : "memory", "cc", /* clobber */        /* call clobbered registers, that are not otherwise used */         \
              /*"rax", "rcx", "rdx", "rsi", "rdi",*/ "r8", "r9", "r10", "r11", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", \
              "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "mm0",     \
              "mm1", "mm2", "mm3", "mm4", "mm5", "mm6", "mm6", "st", "st(1)", "st(2)", "st(3)", "st(4)", "st(5)",      \
              "st(6)", "st(7)");
         if constexpr (!EnableBacktrace) {
            ASM_CODE("", "");
         } else {
            ASM_CODE("movq %%rbp, 8(%[context]); ", "xor %[fun], %[fun]; "
                                                    "mov %[fun], 8(%[context]); ");
         }
#   undef ASM_CODE
         return result;
      }
#endif

#if SYS_VM_HAS_AARCH64_JIT_BACKEND
      /**
       * Minimal AArch64 trampoline.
       *
       * The production x86_64 path has a full argument-marshalling assembly trampoline. The
       * Apple Silicon backend receives a native_value argument array directly and keeps all
       * WASM scalar values in general-purpose registers.
       */
      template <int Count>
      static native_value execute(native_value*          data, native_value (*fun)(void*, void*, native_value*),
                                  jit_execution_context* context, void* linear_memory) {
         static_assert(sizeof(native_value) == 8, "8-bytes expected for native_value");
         native_value           result;
         register void*         arg0 asm("x0")   = context;
         register void*         arg1 asm("x1")   = linear_memory;
         register native_value* arg2 asm("x2")   = data;
         register void*         target asm("x9") = reinterpret_cast<void*>(fun);

         asm volatile("blr x9\n"
                      : "+r"(arg0), "+r"(arg1), "+r"(arg2), "+r"(target)
                      :
                      : "memory", "cc", "x3", "x4", "x5", "x6", "x7", "x8", "x10", "x11", "x12", "x13", "x14", "x15",
                        "x16", "x17",
#   if !defined(__APPLE__)
                        "x18",
#   endif
                        "x30", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
                        "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
                        "v27", "v28", "v29", "v30", "v31");
         std::memcpy(&result, &arg0, sizeof(result));
         return result;
      }

      /// FPCR for generated code: round to nearest, no flush-to-zero, alternate or default-NaN modes, traps disabled.
      static constexpr uint64_t default_fpcr = 0;

      /// Reads the floating-point control register.
      static uint64_t read_fpcr() {
         uint64_t value = 0;
         asm volatile("mrs %0, fpcr" : "=r"(value));
         return value;
      }

      /// Writes the floating-point control register.
      static void write_fpcr(uint64_t value) { asm volatile("msr fpcr, %0" : : "r"(value)); }

      /// Timeout flag of a run outside any timed_run; never set.
      static inline const std::atomic<bool> never_timed_out{ false };
      static_assert(sizeof(std::atomic<bool>) == 1 && std::atomic<bool>::is_always_lock_free,
                    "AArch64 JIT reads the timeout flag as one byte");
#endif

      host_type* _host                 = nullptr;
      /// Call-depth levels left. During a run, generated code and host functions see the levels left to the active
      /// frame, its own included; the x86_64 JIT stores its counter here before each host call.
      uint32_t   _remaining_call_depth = 0;
      /// True while execute() runs, so a call from a host function takes a level below the host function's frame.
      bool       _executing            = false;
#if SYS_VM_HAS_AARCH64_JIT_BACKEND
      /// Timeout flag of the timed_run executing this context's generated code, or `never_timed_out`.
      const std::atomic<bool>* _timeout_flag = &never_timed_out;
#endif
   };

   template <typename Host>
   class execution_context : public execution_context_base<execution_context<Host>, Host, false> {
      using base_type = execution_context_base<execution_context<Host>, Host, false>;
      using host_type = detail::host_type_t<Host>;

    public:
      using base_type::_error_code;
      using base_type::_globals;
      using base_type::_mod;
      using base_type::_rhf;
      using base_type::get_interface;
      using base_type::get_operand_stack;
      using base_type::handle_signal;
      using base_type::linear_memory;

      execution_context() : base_type(), _halt(exit_t{}) {}

      execution_context(module& m, uint32_t max_call_depth)
          : base_type(&m), _base_allocator{ max_call_depth * sizeof(activation_frame) },
            _as{ max_call_depth, _base_allocator }, _halt(exit_t{}) {}

      void set_max_call_depth(uint32_t max_call_depth) {
         static_assert(std::is_trivially_move_assignable_v<call_stack>,
                       "This is seriously broken if call_stack move assignment might use the existing memory");
         std::size_t mem_size = max_call_depth * sizeof(activation_frame);
         if (mem_size > _base_allocator.mem_size) {
            _base_allocator = bounded_allocator{ mem_size };
            _as             = call_stack{ max_call_depth, _base_allocator };
         } else if (max_call_depth != _as.capacity()) {
            _base_allocator.index = 0;
            _as                   = call_stack{ max_call_depth, _base_allocator };
         }
      }

      inline void call(uint32_t index) {
         // TODO validate index is valid
         if (index < _mod->get_imported_functions_size()) {
            // TODO validate only importing functions
            const auto& ft = _mod->types[_mod->imports[index].type.func_t];
            type_check(ft);
            inc_pc();
            push_call(activation_frame{ nullptr, 0 });
            _rhf(_state.host, get_interface(), _mod->import_functions[index]);
            pop_call();
         } else {
            // const auto& ft = _mod->types[_mod->functions[index - _mod->get_imported_functions_size()]];
            // type_check(ft);
            push_call(index);
            setup_locals(index);
            set_pc(_mod->get_function_pc(index));
         }
      }

      void print_stack() {
         std::cout << "STACK { ";
         for (int i = 0; i < get_operand_stack().size(); i++) {
            std::cout << "(" << i << ")";
            visit(overloaded{ [&](i32_const_t el) { std::cout << "i32:" << el.data.ui << ", "; },
                              [&](i64_const_t el) { std::cout << "i64:" << el.data.ui << ", "; },
                              [&](f32_const_t el) { std::cout << "f32:" << el.data.f << ", "; },
                              [&](f64_const_t el) { std::cout << "f64:" << el.data.f << ", "; },
                              [&](auto el) { std::cout << "(INDEX " << el.index() << "), "; } },
                  get_operand_stack().get(i));
         }
         std::cout << " }\n";
      }

      inline uint32_t           table_elem(uint32_t i) { return _mod->tables[0].table[i]; }
      inline void               push_operand(operand_stack_elem el) { get_operand_stack().push(std::move(el)); }
      inline operand_stack_elem get_operand(uint32_t index) const {
         return get_operand_stack().get(_last_op_index + index);
      }
      inline void eat_operands(uint32_t index) { get_operand_stack().eat(index); }
      inline void compact_operand(uint32_t index) { get_operand_stack().compact(index); }
      inline void set_operand(uint32_t index, const operand_stack_elem& el) {
         get_operand_stack().set(_last_op_index + index, el);
      }
      inline uint32_t         current_operands_index() const { return get_operand_stack().current_index(); }
      inline void             push_call(activation_frame&& el) { _as.push(std::move(el)); }
      inline activation_frame pop_call() { return _as.pop(); }
      inline uint32_t         call_depth() const { return _as.size(); }
      template <bool Should_Exit = false>
      inline void push_call(uint32_t index) {
         opcode* return_pc = static_cast<opcode*>(&_halt);
         if constexpr (!Should_Exit)
            return_pc = _state.pc + 1;

         _as.push(activation_frame{ return_pc, _last_op_index });
         _last_op_index = get_operand_stack().size() - _mod->get_function_type(index).param_types.size();
      }

      inline void apply_pop_call(uint32_t num_locals, uint16_t return_count) {
         const auto& af = _as.pop();
         _state.pc      = af.pc;
         _last_op_index = af.last_op_index;
         if (return_count)
            compact_operand(get_operand_stack().size() - num_locals - 1);
         else
            eat_operands(get_operand_stack().size() - num_locals);
      }
      inline operand_stack_elem  pop_operand() { return get_operand_stack().pop(); }
      inline operand_stack_elem& peek_operand(size_t i = 0) { return get_operand_stack().peek(i); }
      inline operand_stack_elem  get_global(uint32_t index) {
         SYS_VM_ASSERT(index < _mod->globals.size(), wasm_interpreter_exception, "global index out of range");
         SYS_VM_ASSERT(index < _globals.size(), wasm_interpreter_exception,
                       "index for _globals out of range in get_global for interpreter");
         const auto& gl = _mod->globals[index];
         switch (gl.type.content_type) {
            case types::i32: return i32_const_t{ _globals[index].value.i32 };
            case types::i64: return i64_const_t{ _globals[index].value.i64 };
            case types::f32: return f32_const_t{ _globals[index].value.f32 };
            case types::f64: return f64_const_t{ _globals[index].value.f64 };
            default: throw wasm_interpreter_exception{ "invalid global type" };
         }
      }

      inline void set_global(uint32_t index, const operand_stack_elem& el) {
         SYS_VM_ASSERT(index < _mod->globals.size(), wasm_interpreter_exception, "global index out of range");
         SYS_VM_ASSERT(index < _globals.size(), wasm_interpreter_exception, "index for _globals out of range");
         auto& gl = _mod->globals[index];
         SYS_VM_ASSERT(gl.type.mutability, wasm_interpreter_exception, "global is not mutable");
         visit(overloaded{ [&](const i32_const_t& i) {
                             SYS_VM_ASSERT(gl.type.content_type == types::i32, wasm_interpreter_exception,
                                           "expected i32 global type");
                             _globals[index].value.i32 = i.data.ui;
                          },
                           [&](const i64_const_t& i) {
                              SYS_VM_ASSERT(gl.type.content_type == types::i64, wasm_interpreter_exception,
                                            "expected i64 global type");
                              _globals[index].value.i64 = i.data.ui;
                           },
                           [&](const f32_const_t& f) {
                              SYS_VM_ASSERT(gl.type.content_type == types::f32, wasm_interpreter_exception,
                                            "expected f32 global type");
                              _globals[index].value.f32 = f.data.ui;
                           },
                           [&](const f64_const_t& f) {
                              SYS_VM_ASSERT(gl.type.content_type == types::f64, wasm_interpreter_exception,
                                            "expected f64 global type");
                              _globals[index].value.f64 = f.data.ui;
                           },
                           [](auto) { throw wasm_interpreter_exception{ "invalid global type" }; } },
               el);
      }

      inline bool is_true(const operand_stack_elem& el) {
         bool ret_val = false;
         visit(overloaded{ [&](const i32_const_t& i32) { ret_val = i32.data.ui; },
                           [&](auto) { throw wasm_invalid_element{ "should be an i32 type" }; } },
               el);
         return ret_val;
      }

      inline void type_check(const func_type& ft) {
         for (uint32_t i = 0; i < ft.param_types.size(); i++) {
            const auto& op = peek_operand((ft.param_types.size() - 1) - i);
            visit(overloaded{ [&](const i32_const_t&) {
                                SYS_VM_ASSERT(ft.param_types[i] == types::i32, wasm_interpreter_exception,
                                              "function param type mismatch");
                             },
                              [&](const f32_const_t&) {
                                 SYS_VM_ASSERT(ft.param_types[i] == types::f32, wasm_interpreter_exception,
                                               "function param type mismatch");
                              },
                              [&](const i64_const_t&) {
                                 SYS_VM_ASSERT(ft.param_types[i] == types::i64, wasm_interpreter_exception,
                                               "function param type mismatch");
                              },
                              [&](const f64_const_t&) {
                                 SYS_VM_ASSERT(ft.param_types[i] == types::f64, wasm_interpreter_exception,
                                               "function param type mismatch");
                              },
                              [&](auto) { throw wasm_interpreter_exception{ "function param invalid type" }; } },
                  op);
         }
      }

      inline opcode* get_pc() const { return _state.pc; }
      inline void    set_relative_pc(uint32_t pc_offset) { _state.pc = _mod->code[0].code + pc_offset; }
      inline void    set_pc(opcode* pc) { _state.pc = pc; }
      inline void    inc_pc(uint32_t offset = 1) { _state.pc += offset; }
      inline void    exit(std::error_code err = std::error_code()) {
         _error_code    = err;
         _state.pc      = &_halt;
         _state.exiting = true;
      }

      inline void reset() {
         base_type::reset(*_mod);
         _state = execution_state{};
         get_operand_stack().eat(_state.os_index);
         _as.eat(_state.as_index);
      }

      template <typename Visitor, typename... Args>
      inline std::optional<operand_stack_elem> execute_func_table(host_type* host, Visitor&& visitor,
                                                                  uint32_t table_index, Args&&... args) {
         return execute(host, std::forward<Visitor>(visitor), table_elem(table_index), std::forward<Args>(args)...);
      }

      template <typename Visitor, typename... Args>
      inline std::optional<operand_stack_elem> execute(host_type* host, Visitor&& visitor, const std::string_view func,
                                                       Args&&... args) {
         uint32_t func_index = _mod->get_exported_function(func);
         return execute(host, std::forward<Visitor>(visitor), func_index, std::forward<Args>(args)...);
      }

      template <typename Visitor, typename... Args>
      inline void execute_start(host_type* host, Visitor&& visitor) {
         if (_mod->start != std::numeric_limits<uint32_t>::max())
            execute(host, std::forward<Visitor>(visitor), _mod->start);
      }

      template <typename Visitor, typename... Args>
      inline std::optional<operand_stack_elem> execute(host_type* host, Visitor&& visitor, uint32_t func_index,
                                                       Args&&... args) {
         SYS_VM_ASSERT(func_index < _mod->get_functions_total(), wasm_interpreter_exception,
                       "cannot execute function, function not found");

         auto last_last_op_index = _last_op_index;

         // save the state of the original calling context
         execution_state saved_state = _state;

         _state.host     = host;
         _state.as_index = _as.size();
         _state.os_index = get_operand_stack().size();

         auto cleanup = scope_guard([&]() {
            get_operand_stack().eat(_state.os_index);
            _as.eat(_state.as_index);
            _state = saved_state;

            _last_op_index = last_last_op_index;
         });

         this->type_check_args(_mod->get_function_type(func_index), std::forward<Args>(args)...); // args not modified
         push_args(std::forward<Args>(args)...);
         push_call<true>(func_index);

         if (func_index < _mod->get_imported_functions_size()) {
            _rhf(_state.host, get_interface(), _mod->import_functions[func_index]);
         } else {
            _state.pc = _mod->get_function_pc(func_index);
            setup_locals(func_index);
            vm::invoke_with_signal_handler([&]() { execute(std::forward<Visitor>(visitor)); }, &handle_signal,
                                           _mod->allocator, base_type::get_wasm_allocator());
         }

         if (_mod->get_function_type(func_index).return_count && !_state.exiting) {
            return pop_operand();
         } else {
            return {};
         }
      }

      inline void jump(uint32_t pop_info, uint32_t new_pc) {
         set_relative_pc(new_pc);
         if ((pop_info & 0x80000000u)) {
            const auto& op = pop_operand();
            eat_operands(get_operand_stack().size() - ((pop_info & 0x7FFFFFFFu) - 1));
            push_operand(op);
         } else {
            eat_operands(get_operand_stack().size() - pop_info);
         }
      }

      // This isn't async-signal-safe.  Cross fingers and hope for the best.
      // It's only used for profiling.
      int backtrace(void** data, int limit, void* uc) const {
         int out = 0;
         if (limit != 0) {
            data[out++] = _state.pc;
         }
         for (int i = 0; out < limit && i < _as.size(); ++i) { data[out++] = _as.get_back(i).pc; }
         return out;
      }

    private:
      template <typename... Args>
      void push_args(Args&&... args) {
         auto tc = detail::type_converter_t<Host>{ _host, get_interface() };
         (void)tc;
         (..., push_operand(detail::resolve_result(tc, std::decay_t<Args>(std::forward<Args>(args)))));
      }

      inline void setup_locals(uint32_t index) {
         const auto& fn = _mod->code[index - _mod->get_imported_functions_size()];
         for (uint32_t i = 0; i < fn.locals.size(); i++) {
            for (uint32_t j = 0; j < fn.locals[i].count; j++) switch (fn.locals[i].type) {
                  case types::i32: push_operand(i32_const_t{ (uint32_t)0 }); break;
                  case types::i64: push_operand(i64_const_t{ (uint64_t)0 }); break;
                  case types::f32: push_operand(f32_const_t{ (uint32_t)0 }); break;
                  case types::f64: push_operand(f64_const_t{ (uint64_t)0 }); break;
                  default: throw wasm_interpreter_exception{ "invalid function param type" };
               }
         }
      }

#define CREATE_TABLE_ENTRY(NAME, CODE) &&ev_label_##NAME,
#define CREATE_LABEL(NAME, CODE)                                                                                       \
   ev_label_##NAME : std::forward<Visitor>(visitor)(ev_variant->template get<sysio::vm::SYS_VM_OPCODE_T(NAME)>());     \
   ev_variant = _state.pc;                                                                                             \
   goto* dispatch_table[ev_variant->index()];
#define CREATE_EXIT_LABEL(NAME, CODE) ev_label_##NAME : return;
#define CREATE_EMPTY_LABEL(NAME, CODE) ev_label_##NAME : throw wasm_interpreter_exception{ "empty operand" };

      template <typename Visitor>
      void execute(Visitor&& visitor) {
         static void* dispatch_table[] = {
            SYS_VM_CONTROL_FLOW_OPS(CREATE_TABLE_ENTRY) SYS_VM_BR_TABLE_OP(CREATE_TABLE_ENTRY) SYS_VM_RETURN_OP(
                  CREATE_TABLE_ENTRY) SYS_VM_CALL_OPS(CREATE_TABLE_ENTRY) SYS_VM_CALL_IMM_OPS(CREATE_TABLE_ENTRY)
                  SYS_VM_PARAMETRIC_OPS(CREATE_TABLE_ENTRY) SYS_VM_VARIABLE_ACCESS_OPS(CREATE_TABLE_ENTRY)
                        SYS_VM_MEMORY_OPS(CREATE_TABLE_ENTRY) SYS_VM_I32_CONSTANT_OPS(CREATE_TABLE_ENTRY)
                              SYS_VM_I64_CONSTANT_OPS(CREATE_TABLE_ENTRY) SYS_VM_F32_CONSTANT_OPS(CREATE_TABLE_ENTRY)
                                    SYS_VM_F64_CONSTANT_OPS(CREATE_TABLE_ENTRY) SYS_VM_COMPARISON_OPS(
                                          CREATE_TABLE_ENTRY) SYS_VM_NUMERIC_OPS(CREATE_TABLE_ENTRY)
                                          SYS_VM_CONVERSION_OPS(CREATE_TABLE_ENTRY) SYS_VM_EXIT_OP(CREATE_TABLE_ENTRY)
                                                SYS_VM_EMPTY_OPS(CREATE_TABLE_ENTRY)
                                                      SYS_VM_ERROR_OPS(CREATE_TABLE_ENTRY) &&
            __ev_last
         };
         auto* ev_variant = _state.pc;
         goto* dispatch_table[ev_variant->index()];
         while (1) {
            SYS_VM_CONTROL_FLOW_OPS(CREATE_LABEL);
            SYS_VM_BR_TABLE_OP(CREATE_LABEL);
            SYS_VM_RETURN_OP(CREATE_LABEL);
            SYS_VM_CALL_OPS(CREATE_LABEL);
            SYS_VM_CALL_IMM_OPS(CREATE_LABEL);
            SYS_VM_PARAMETRIC_OPS(CREATE_LABEL);
            SYS_VM_VARIABLE_ACCESS_OPS(CREATE_LABEL);
            SYS_VM_MEMORY_OPS(CREATE_LABEL);
            SYS_VM_I32_CONSTANT_OPS(CREATE_LABEL);
            SYS_VM_I64_CONSTANT_OPS(CREATE_LABEL);
            SYS_VM_F32_CONSTANT_OPS(CREATE_LABEL);
            SYS_VM_F64_CONSTANT_OPS(CREATE_LABEL);
            SYS_VM_COMPARISON_OPS(CREATE_LABEL);
            SYS_VM_NUMERIC_OPS(CREATE_LABEL);
            SYS_VM_CONVERSION_OPS(CREATE_LABEL);
            SYS_VM_EXIT_OP(CREATE_EXIT_LABEL);
            SYS_VM_EMPTY_OPS(CREATE_EMPTY_LABEL);
            SYS_VM_ERROR_OPS(CREATE_LABEL);
         __ev_last:
            throw wasm_interpreter_exception{ "should never reach here" };
         }
      }

#undef CREATE_EMPTY_LABEL
#undef CREATE_LABEL
#undef CREATE_TABLE_ENTRY

      struct execution_state {
         host_type* host     = nullptr;
         uint32_t   as_index = 0;
         uint32_t   os_index = 0;
         opcode*    pc       = nullptr;
         bool       exiting  = false;
      };

      bounded_allocator _base_allocator = { (constants::max_call_depth + 1) * sizeof(activation_frame) };
      execution_state   _state;
      uint32_t          _last_op_index = 0;
      call_stack        _as            = { _base_allocator };
      opcode            _halt;
      host_type*        _host = nullptr;
   };
}} // namespace sysio::vm
