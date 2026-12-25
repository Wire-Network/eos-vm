#pragma once

#include <sysio/vm/config.hpp>
#include <sysio/vm/constants.hpp>
#include <sysio/vm/exceptions.hpp>
#include <sysio/vm/span.hpp>
#include <sysio/vm/stack_switch.hpp>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <signal.h>
#include <sys/mman.h>
#if defined(__APPLE__) && defined(__aarch64__)
#   include <pthread.h>
#endif
#include <unistd.h>

#if defined(__APPLE__) && defined(__aarch64__) && !defined(MAP_JIT)
#   error "Apple Silicon sys-vm-jit requires MAP_JIT support"
#endif

namespace sysio { namespace vm {
   namespace detail {
#if defined(__APPLE__) && defined(__aarch64__)
      /// True when executable JIT pages use Apple's per-thread write-protection API.
      inline constexpr bool use_apple_jit_write_protect = true;
#else
      /// True when executable JIT pages use Apple's per-thread write-protection API.
      inline constexpr bool use_apple_jit_write_protect = false;
#endif

      /// Returns the platform-specific executable-memory mapping flags for JIT segments.
      inline int jit_segment_flags() {
         int flags = MAP_PRIVATE | MAP_ANONYMOUS;
#if defined(__APPLE__) && defined(__aarch64__)
         flags |= MAP_JIT;
#endif
         return flags;
      }

      /// Returns the initial JIT segment protection for the current platform.
      inline int jit_segment_protection() {
#if defined(__APPLE__) && defined(__aarch64__)
         return PROT_READ | PROT_WRITE | PROT_EXEC;
#else
         return PROT_READ | PROT_WRITE;
#endif
      }

      /// Returns the protection of JIT pages after code emission. They stay readable:
      /// jit_execution_context::backtrace() reads the instruction a profiling signal interrupted.
      inline int executable_code_protection() {
#if defined(__APPLE__) && defined(__aarch64__)
         return PROT_READ | PROT_WRITE | PROT_EXEC;
#else
         return PROT_READ | PROT_EXEC;
#endif
      }

      /// Toggles Apple Silicon's per-thread JIT write protection. Other platforms are no-ops.
      inline void set_jit_write_protect(bool enabled) {
#if defined(__APPLE__) && defined(__aarch64__)
         pthread_jit_write_protect_np(enabled);
#else
         (void)enabled;
#endif
      }

      /// Opens and closes the Apple Silicon per-thread JIT write window for generated-code updates.
      class jit_write_scope {
       public:
         /// Opens a per-thread JIT write window on Apple Silicon.
         jit_write_scope() { set_jit_write_protect(false); }

         /// Restores per-thread JIT write protection before generated code can execute.
         ~jit_write_scope() { set_jit_write_protect(true); }

         jit_write_scope(const jit_write_scope&)            = delete;
         jit_write_scope& operator=(const jit_write_scope&) = delete;
      };

      /// Flushes the instruction cache for generated or patched native code.
      inline void flush_instruction_cache(void* begin, std::size_t size) {
         auto* first = static_cast<char*>(begin);
         __builtin___clear_cache(first, first + size);
      }
   } // namespace detail

   class bounded_allocator {
    public:
      bounded_allocator(size_t size) {
         mem_size = size;
         raw      = std::unique_ptr<uint8_t[]>(new uint8_t[mem_size]);
      }
      template <typename T>
      T* alloc(size_t size = 1) {
         SYS_VM_ASSERT((sizeof(T) * size) + index <= mem_size, wasm_bad_alloc, "wasm failed to allocate native");
         T* ret = (T*)(raw.get() + index);
         index += sizeof(T) * size;
         return ret;
      }

      template <typename T>
      void reclaim(const T* ptr, size_t size = 0) { /* noop for now */ }

      void free() {
         SYS_VM_ASSERT(index > 0, wasm_double_free, "double free");
         index = 0;
      }
      void                       reset() { index = 0; }
      size_t                     mem_size;
      std::unique_ptr<uint8_t[]> raw;
      size_t                     index = 0;
   };

   /// Inaccessible guard region below the mapped stack the generated code is running on, on this thread; empty when
   /// it runs on the caller's stack. A fault in it is a stack overflow.
   __attribute__((visibility("default"))) inline thread_local std::span<std::byte> stack_guard_range;

   namespace detail {
      /// Bytes of inaccessible guard below a mapped stack, so an overflow faults instead of reaching other memory.
      /// Matches the Linux kernel's default stack guard gap, and is a multiple of every supported page size.
      inline constexpr std::size_t stack_guard_size = std::size_t{ 1024 } * 1024;
      /// Smallest alternate signal stack this library maps for a thread.
      inline constexpr std::size_t min_signal_stack_size = std::size_t{ 64 } * 1024;

      /// The message of a strerror_r() that fills `buffer` and returns a status (XSI, Apple).
      inline const char* strerror_r_message(int, const char* buffer) { return buffer; }
      /// The message of a strerror_r() that returns it (GNU).
      inline const char* strerror_r_message(const char* message, const char*) { return message; }

      /// `step` followed by the description and number of `error_number`, for an exception or a log line.
      inline std::string errno_message(std::string_view step, int error_number) {
         constexpr std::size_t description_bytes = 256;
         char                  buffer[description_bytes] = {};
         const char* const     description =
               strerror_r_message(::strerror_r(error_number, buffer, sizeof(buffer)), buffer);
         return std::string(step) + ": " + description + " (errno " + std::to_string(error_number) + ")";
      }

      /// Alternate signal stack of the calling thread, mapped on first use above a guard and unmapped when the thread
      /// exits. The VM signal handler runs on it, so it can still run once a mapped stack is exhausted.
      class thread_signal_stack {
       public:
         thread_signal_stack() = default;
         thread_signal_stack(const thread_signal_stack&)            = delete;
         thread_signal_stack& operator=(const thread_signal_stack&) = delete;
         /// Unmaps the stack, unless the kernel may still deliver signals onto it: then it reports that and leaves it
         /// mapped.
         ~thread_signal_stack() {
            if (_mapping == nullptr)
               return;
            if (const int error_number = unregister()) {
               const std::string message =
                     errno_message("failed to unregister the alternate signal stack at thread exit", error_number);
               std::fprintf(stderr, "sys-vm: %s; it stays mapped\n", message.c_str());
               return;
            }
            ::munmap(_mapping, _mapping_size);
         }

         /// Registers this stack as the calling thread's alternate signal stack, unless the thread has one already.
         /// @return true when it registered it; the caller then calls release().
         /// @throws wasm_bad_alloc naming the step that failed and its errno.
         bool acquire() {
            stack_t current;
            if (::sigaltstack(nullptr, &current) != 0)
               throw wasm_bad_alloc{ errno_message("failed to query the alternate signal stack", errno) };
            if ((current.ss_flags & SS_DISABLE) == 0)
               return false;
            if (_mapping == nullptr)
               map();
            stack_t stack{};
            stack.ss_sp   = stack_bottom();
            stack.ss_size = stack_size();
            if (::sigaltstack(&stack, nullptr) != 0)
               throw wasm_bad_alloc{ errno_message("failed to register the alternate signal stack", errno) };
            return true;
         }

         /// Unregisters the stack acquire() registered. A refusal leaves it registered and mapped, which is safe, so it
         /// is reported on stderr instead of failing the run.
         void release() {
            if (const int error_number = unregister()) {
               const std::string message =
                     errno_message("failed to unregister the alternate signal stack after a run", error_number);
               std::fprintf(stderr, "sys-vm: %s; it stays registered\n", message.c_str());
            }
         }

       private:
         /// Unregisters this stack if it is the calling thread's alternate signal stack; one that a host function
         /// registered in its place stays.
         /// @return 0, or the errno of the query or unregistration the kernel refused.
         int unregister() {
            stack_t current;
            if (::sigaltstack(nullptr, &current) != 0)
               return errno;
            if ((current.ss_flags & SS_DISABLE) != 0 || current.ss_sp != stack_bottom())
               return 0;
            // Apple's libc refuses any request smaller than its MINSIGSTKSZ, SS_DISABLE included.
            stack_t disabled{};
            disabled.ss_sp    = stack_bottom();
            disabled.ss_size  = stack_size();
            disabled.ss_flags = SS_DISABLE;
            return ::sigaltstack(&disabled, nullptr) == 0 ? 0 : errno;
         }

         void map() {
            const std::size_t pagesize       = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
            const std::size_t requested_size = std::max(static_cast<std::size_t>(SIGSTKSZ), min_signal_stack_size);
            const std::size_t size           = ((requested_size + pagesize - 1) & ~(pagesize - 1)) + stack_guard_size;
            void*             mapping    = ::mmap(nullptr, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (mapping == MAP_FAILED)
               throw wasm_bad_alloc{ errno_message("failed to map the alternate signal stack", errno) };
            if (::mprotect(static_cast<char*>(mapping) + stack_guard_size, size - stack_guard_size,
                           PROT_READ | PROT_WRITE) != 0) {
               const int error_number = errno;
               ::munmap(mapping, size);
               throw wasm_bad_alloc{ errno_message("failed to make the alternate signal stack writable",
                                                   error_number) };
            }
            _mapping      = mapping;
            _mapping_size = size;
         }

         /// Lowest address of the stack, above its guard.
         void* stack_bottom() const { return static_cast<char*>(_mapping) + stack_guard_size; }
         /// Bytes of the stack, its guard excluded.
         std::size_t stack_size() const { return _mapping_size - stack_guard_size; }

         void*       _mapping      = nullptr;
         std::size_t _mapping_size = 0;
      };

      /// The calling thread's alternate signal stack.
      __attribute__((visibility("default"))) inline thread_local thread_signal_stack signal_stack;
   } // namespace detail

   /// Conditionally maps a new stack, above an inaccessible guard, with room below the generated code's frames for host
   /// functions. When the required size fits in the caller's stack, maps nothing and top() returns nullptr.
   class stack_allocator {
    public:
      /// Stack kept for host functions below the generated code's frames; also the largest size run on the caller's
      /// stack.
      static constexpr std::size_t host_stack_size = std::size_t{ 4 } * 1024 * 1024;

      /// Maps a stack of `min_size` bytes, rounded up to whole pages, plus host_stack_size, above a guard of
      /// detail::stack_guard_size bytes, when `min_size` exceeds host_stack_size.
      /// @throws wasm_bad_alloc when that size overflows or the stack cannot be mapped.
      explicit stack_allocator(std::size_t min_size) {
         if (min_size > host_stack_size) {
            const std::size_t pagesize     = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
            std::size_t       rounded      = 0;
            std::size_t       size         = 0;
            std::size_t       mapping_size = 0;
            SYS_VM_ASSERT(!__builtin_add_overflow(min_size, pagesize - 1, &rounded) &&
                                !__builtin_add_overflow(rounded & ~(pagesize - 1), host_stack_size, &size) &&
                                !__builtin_add_overflow(size, detail::stack_guard_size, &mapping_size),
                          wasm_bad_alloc, "native stack size overflows");
            int flags = MAP_PRIVATE | MAP_ANONYMOUS;
#ifdef MAP_STACK
            flags |= MAP_STACK;
#endif
#ifdef MAP_NORESERVE
            // The stack is sized for the deepest call chain the depth limit allows; only what a run touches is used.
            flags |= MAP_NORESERVE;
#endif
            void* mapping = ::mmap(nullptr, mapping_size, PROT_NONE, flags, -1, 0);
            if (mapping == MAP_FAILED)
               throw wasm_bad_alloc{ detail::errno_message("failed to map the native stack", errno) };
            void* stack = static_cast<char*>(mapping) + detail::stack_guard_size;
            if (::mprotect(stack, size, PROT_READ | PROT_WRITE) != 0) {
               const int error_number = errno;
               ::munmap(mapping, mapping_size);
               throw wasm_bad_alloc{ detail::errno_message("failed to make the native stack writable", error_number) };
            }
            _ptr  = stack;
            _size = size;
         }
      }
      stack_allocator(const stack_allocator&)            = delete;
      stack_allocator& operator=(const stack_allocator&) = delete;
      ~stack_allocator() {
         if (_ptr) {
            ::munmap(static_cast<char*>(_ptr) - detail::stack_guard_size, detail::stack_guard_size + _size);
         }
      }
      void* top() const {
         if (_ptr) {
            return static_cast<char*>(_ptr) + _size;
         } else {
            return nullptr;
         }
      }

      /// Runs `f` on this stack when one was mapped, otherwise on the caller's stack.
      ///
      /// An exception `f` throws is rethrown on the caller's stack. A `siglongjmp` out of `f` must target a
      /// `sigsetjmp` called inside `f`: glibc's fortified longjmp aborts on a jump down to another stack.
      /// While `f` runs on the mapped stack, stack_guard_range names its guard and the thread has an alternate signal
      /// stack. In AddressSanitizer builds the switch is announced to ASan (see call_on_switched_stack).
      template <typename F>
      void run(F&& f) {
#if SYS_VM_TARGET_X86_64 || SYS_VM_HAS_AARCH64_JIT_BACKEND
         if (_ptr) {
            const bool                 registered_signal_stack = detail::signal_stack.acquire();
            const std::span<std::byte> previous_guard_range    = stack_guard_range;
            stack_guard_range = { static_cast<std::byte*>(_ptr) - detail::stack_guard_size, detail::stack_guard_size };
            // The switch carries no unwind information, so nothing may propagate through it.
            std::exception_ptr error;
            auto               guarded = [&]() noexcept {
               try {
                  f();
               } catch (...) { error = std::current_exception(); }
            };
            call_on_switched_stack(_ptr, _size, guarded, [this](stack_switch_entry entry, void* data) {
               call_on_stack(static_cast<char*>(top()) - saved_sp_slot_size, entry, data);
            });
            stack_guard_range = previous_guard_range;
            if (registered_signal_stack) {
               detail::signal_stack.release();
            }
            if (error) {
               std::rethrow_exception(std::move(error));
            }
            return;
         }
#endif
         // Only the JIT backends need the mapped stack, and a target without one cannot switch to it.
         f();
      }

    private:
#if SYS_VM_TARGET_X86_64 || SYS_VM_HAS_AARCH64_JIT_BACKEND
      /// Bytes kept at the top of the stack for the caller's stack pointer; a multiple of the ABI stack alignment.
      static constexpr std::ptrdiff_t saved_sp_slot_size = 16;
#endif

#if SYS_VM_TARGET_X86_64
      /// Calls `fn(data)` with the stack pointer at `new_sp`, then returns on the caller's stack.
      /// `new_sp` is 16-byte aligned and its slot holds the caller's stack pointer during the call.
      [[gnu::noinline]] static void call_on_stack(void* new_sp, void (*fn)(void*), void* data) {
         asm volatile("mov %%rsp, (%[new_sp]); "
                      "mov %[new_sp], %%rsp; "
                      "callq *%[fn]; "
                      "mov (%%rsp), %%rsp; "      /* fn returns with rsp back at new_sp */
                      : [fn] "+a"(fn), "+D"(data) /* inputs the call may clobber */
                      : [new_sp] "r"(new_sp)
                      : "memory", "cc", "rcx", "rdx", "rsi", "r8", "r9", "r10", "r11", "xmm0", "xmm1", "xmm2", "xmm3",
                        "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14",
                        "xmm15", "mm0", "mm1", "mm2", "mm3", "mm4", "mm5", "mm6", "mm7", "st", "st(1)", "st(2)",
                        "st(3)", "st(4)", "st(5)", "st(6)", "st(7)");
      }
#elif SYS_VM_HAS_AARCH64_JIT_BACKEND
      /// Calls `fn(data)` with the stack pointer at `new_sp`, then returns on the caller's stack.
      /// `new_sp` is 16-byte aligned and its slot holds the caller's stack pointer during the call.
      [[gnu::noinline]] static void call_on_stack(void* new_sp, void (*fn)(void*), void* data) {
         register void* arg0 asm("x0")   = data;
         register void* target asm("x9") = reinterpret_cast<void*>(fn);
         // x20 is callee-saved, so it still addresses the saved stack pointer after the call.
         register void* switched_sp asm("x20") = new_sp;
         asm volatile("mov x11, sp\n"
                      "str x11, [x20]\n"
                      "mov sp, x20\n"
                      "blr x9\n"
                      "ldr x11, [x20]\n"
                      "mov sp, x11\n"
                      : "+r"(arg0), "+r"(target)
                      : "r"(switched_sp)
                      : "memory", "cc", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x10", "x11", "x12", "x13",
                        "x14", "x15", "x16", "x17",
#   if !defined(__APPLE__)
                        "x18",
#   endif
                        "x30", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
                        "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
                        "v27", "v28", "v29", "v30", "v31");
      }
#endif

      /// Lowest usable address of the mapped stack, just above its guard; nullptr when nothing was mapped.
      void*       _ptr  = nullptr;
      /// Usable bytes above `_ptr`.
      std::size_t _size = 0;
   };

   class contiguous_allocator {
    public:
      template <std::size_t align_amt>
      static constexpr size_t align_offset(size_t offset) {
         return (offset + align_amt - 1) & ~(align_amt - 1);
      }

      static std::size_t align_to_page(std::size_t offset) {
         std::size_t pagesize = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
         return (offset + pagesize - 1) & ~(pagesize - 1);
      }

      contiguous_allocator(size_t size) {
         _size = align_to_page(size);
         _base = (char*)mmap(NULL, _size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
         SYS_VM_ASSERT(_base != MAP_FAILED, wasm_bad_alloc, "mmap failed.");
      }
      ~contiguous_allocator() { munmap(_base, align_to_page(_size)); }

      template <typename T>
      T* alloc(size_t size = 0) {
         _offset        = align_offset<alignof(T)>(_offset);
         size_t aligned = (sizeof(T) * size) + _offset;
         if (aligned > _size) {
            size_t new_size = align_to_page(aligned);
            char*  new_base = (char*)mmap(NULL, new_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            SYS_VM_ASSERT(new_base != MAP_FAILED, wasm_bad_alloc, "mmap failed.");
            memcpy(new_base, _base, _size);
            munmap(_base, _size);
            _size = new_size;
            _base = new_base;
         }
         T* ptr  = (T*)(_base + _offset);
         _offset = aligned;
         return ptr;
      }
      template <typename T>
      void reclaim(const T* ptr, size_t size = 0) { /* noop for now */ }
      void free() { /* noop for now */ }

    private:
      size_t _offset = 0;
      size_t _size   = 0;
      char*  _base;
   };

   class jit_allocator {
      static constexpr std::size_t segment_size = std::size_t{ 1024u } * 1024u * 1024u;

    public:
      // allocates page aligned memory with executable permission
      void* alloc(std::size_t size) {
         std::lock_guard l{ _mutex };
         size      = round_to_page(size);
         auto best = free_blocks_by_size.lower_bound(size);
         if (best == free_blocks_by_size.end()) {
            best = allocate_segment(size);
         }
         if (best->first > size) {
            best = split_block(best, size);
         }
         transfer_node(free_blocks, allocated_blocks, best->second);
         best = transfer_node(free_blocks_by_size, allocated_blocks_by_size, *best);
         return best->second;
      }
      // ptr must be previously allocated by a call to alloc
      void free(void* ptr) noexcept {
         std::lock_guard l{ _mutex };
         auto            pos = transfer_node(allocated_blocks, free_blocks, ptr);
         transfer_node(allocated_blocks_by_size, free_blocks_by_size, { pos->second, pos->first });

         // merge the freed block with adjacent free blocks
         if (pos != free_blocks.begin()) {
            auto prev = pos;
            --prev;
            pos = maybe_consolidate_blocks(prev, pos);
         }
         auto next = pos;
         ++next;
         if (next != free_blocks.end()) {
            maybe_consolidate_blocks(pos, next);
         }
      }
      static jit_allocator& instance() {
         static jit_allocator the_jit_allocator;
         return the_jit_allocator;
      }

    private:
      struct segment {
         segment(void* base, std::size_t size) : base(base), size(size) {}
         segment(segment&& other) : base(other.base), size(other.size) {
            other.base = nullptr;
            other.size = 0;
         }
         segment& operator=(const segment& other) = delete;
         ~segment() {
            if (base) {
               ::munmap(base, size);
            }
         }
         void*       base;
         std::size_t size;
      };
      using block = std::pair<std::size_t, void*>;
      struct by_size {
         using is_transparent = void;
         bool operator()(const block& lhs, const block& rhs) const {
            return lhs.first < rhs.first || (lhs.first == rhs.first && std::less<void*>{}(lhs.second, rhs.second));
         }
         bool operator()(const block& lhs, std::size_t rhs) const { return lhs.first < rhs; }
         bool operator()(std::size_t lhs, const block& rhs) const { return lhs < rhs.first; }
      };
      std::vector<segment>         _segments;
      std::set<block, by_size>     free_blocks_by_size;
      std::set<block, by_size>     allocated_blocks_by_size;
      std::map<void*, std::size_t> free_blocks;
      std::map<void*, std::size_t> allocated_blocks;
      std::mutex                   _mutex;
      using blocks_by_size_t = std::set<block, by_size>;
      using blocks_t         = std::map<void*, size_t>;

      // moves an element from one associative container to another
      // @pre key must be present in from, but not in to
      template <typename C>
      static typename C::iterator transfer_node(C& from, C& to, typename C::key_type key) noexcept {
         auto node = from.extract(key);
         assert(node);
         auto [pos, inserted, _] = to.insert(std::move(node));
         assert(inserted);
         return pos;
      }

      blocks_by_size_t::iterator allocate_segment(std::size_t min_size) {
         std::size_t size = std::max(min_size, segment_size);
         // Apple Silicon requires MAP_JIT at mapping creation time; other platforms keep the existing RW-to-RX flow.
         void* base = mmap(nullptr, size, detail::jit_segment_protection(), detail::jit_segment_flags(), -1, 0);
         SYS_VM_ASSERT(base != MAP_FAILED, wasm_bad_alloc, "failed to allocate jit segment");
         segment s{ base, size };
         _segments.emplace_back(std::move(s));
         bool success = false;
         auto guard_1 = scope_guard{ [&] {
            if (!success) {
               _segments.pop_back();
            }
         } };
         auto pos2    = free_blocks_by_size.insert({ size, base }).first;
         auto guard_2 = scope_guard{ [&] {
            if (!success) {
               free_blocks_by_size.erase(pos2);
            }
         } };
         free_blocks.insert({ base, size });
         success = true;
         return pos2;
      }

      blocks_by_size_t::iterator split_block(blocks_by_size_t::iterator pos, std::size_t size) {
         bool success = false;
         auto new1    = free_blocks_by_size.insert({ size, pos->second }).first;
         auto guard1  = scope_guard{ [&] {
            if (!success) {
               free_blocks_by_size.erase(new1);
            }
         } };
         auto new2   = free_blocks_by_size.insert({ pos->first - size, static_cast<char*>(pos->second) + size }).first;
         auto guard2 = scope_guard{ [&] {
            if (!success) {
               free_blocks_by_size.erase(new2);
            }
         } };
         free_blocks.insert({ new2->second, new2->first });
         // the rest is nothrow
         free_blocks_by_size.erase(pos);
         free_blocks[new1->second] = new1->first;
         success                   = true;
         return new1;
      }

      blocks_t::iterator maybe_consolidate_blocks(blocks_t::iterator lhs, blocks_t::iterator rhs) noexcept {
         if (static_cast<char*>(lhs->first) + lhs->second == rhs->first) {
            // merge blocks in free_blocks_by_size
            auto node = free_blocks_by_size.extract({ lhs->second, lhs->first });
            assert(node);
            node.value().first += rhs->second;
            free_blocks_by_size.insert(std::move(node));
            free_blocks_by_size.erase({ rhs->second, rhs->first });
            // merge the blocks in free_blocks
            lhs->second += rhs->second;
            free_blocks.erase(rhs);
            return lhs;
         } else {
            return rhs;
         }
      }

      static std::size_t round_to_page(std::size_t offset) {
         std::size_t pagesize = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
         return (offset + pagesize - 1) & ~(pagesize - 1);
      }
   };

   class growable_allocator {
    public:
      static constexpr size_t max_memory_size = 1024 * 1024 * 1024; // 1GB
      template <std::size_t align_amt>
      static constexpr size_t align_offset(size_t offset) {
         return (offset + align_amt - 1) & ~(align_amt - 1);
      }

      static std::size_t align_to_page(std::size_t offset) {
         std::size_t pagesize = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
         assert(max_memory_size % page_size == 0);
         return (offset + pagesize - 1) & ~(pagesize - 1);
      }

      growable_allocator() {}

      // size in bytes
      explicit growable_allocator(size_t size) {
         SYS_VM_ASSERT(size <= max_memory_size, wasm_bad_alloc, "Too large initial memory size");
         use_default_memory();
      }

      void use_default_memory() {
         SYS_VM_ASSERT(_base == nullptr, wasm_bad_alloc, "default memory already allocated");

         // uses mmap for big memory allocation
         _base = (char*)mmap(NULL, max_memory_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
         SYS_VM_ASSERT(_base != MAP_FAILED, wasm_bad_alloc, "failed to mmap for default memory.");
         _capacity = max_memory_size;
      }

      // size in bytes
      void use_fixed_memory(size_t size) {
         SYS_VM_ASSERT(0 < size && size <= max_memory_size, wasm_bad_alloc, "Too large or 0 fixed memory size");
         SYS_VM_ASSERT(_base == nullptr, wasm_bad_alloc, "Fixed memory already allocated");

         _base = (char*)mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
         SYS_VM_ASSERT(_base != MAP_FAILED, wasm_bad_alloc, "mmap in use_fixed_memory failed.");
         _capacity = size;
      }

      ~growable_allocator() {
         if (_code_disabled.load(std::memory_order_acquire)) {
            enable_code(_is_jit);
         }
         if (_base != nullptr) {
            munmap(_base, _capacity);
         }
         if (_is_jit && _code_base) {
            jit_allocator::instance().free(_code_base);
         }
      }

      // TODO use Outcome library
      template <typename T>
      T* alloc(size_t size = 0) {
         static_assert(max_memory_size % alignof(T) == 0, "alignment must divide max_memory_size.");
         SYS_VM_ASSERT(_capacity % alignof(T) == 0, wasm_bad_alloc, "alignment must divide _capacity.");
         _offset = align_offset<alignof(T)>(_offset);
         // Evaluating the inequality in this form cannot cause integer overflow.
         // Once this assertion passes, the rest of the function is safe.
         SYS_VM_ASSERT((_capacity - _offset) / sizeof(T) >= size, wasm_bad_alloc, "Allocated too much memory");
         size_t aligned = (sizeof(T) * size) + _offset;
         SYS_VM_ASSERT(aligned <= _capacity, wasm_bad_alloc, "Allocated too much memory after aligned");

         T* ptr  = (T*)(_base + _offset);
         _offset = aligned;
         if (_offset > _largest_offset) {
            _largest_offset = _offset;
         }
         return ptr;
      }

      void* start_code() {
         _offset = align_to_page(_offset);
         return _base + _offset;
      }
      template <bool IsJit>
      void end_code(void* code_base) {
         assert((char*)code_base >= _base);
         assert((char*)code_base <= (_base + _offset));
         _offset    = align_to_page(_offset);
         _code_base = (char*)code_base;
         _code_size = _offset - ((char*)code_base - _base);
         if constexpr (IsJit) {
            auto& jit_alloc       = jit_allocator::instance();
            void* executable_code = jit_alloc.alloc(_code_size);
            if constexpr (detail::use_apple_jit_write_protect) {
               detail::jit_write_scope write_scope;
               std::memcpy(executable_code, _code_base, _code_size);
            } else {
               int err = mprotect(executable_code, _code_size, PROT_READ | PROT_WRITE);
               SYS_VM_ASSERT(err == 0, wasm_bad_alloc, "mprotect failed");
               std::memcpy(executable_code, _code_base, _code_size);
            }
            detail::flush_instruction_cache(executable_code, _code_size);
            _code_base = (char*)executable_code;
            SYS_VM_ASSERT(enable_code(IsJit), wasm_bad_alloc, "mprotect failed");
            _is_jit = true;
            _offset = (char*)code_base - _base;
         }
      }

      /// Sets protection on code pages to allow them to be executed.
      bool enable_code(bool is_jit) {
         if (is_jit) {
            if constexpr (detail::use_apple_jit_write_protect) {
               if (_code_disabled.load(std::memory_order_acquire)) {
                  detail::set_jit_write_protect(false);
                  int err = mprotect(_code_base, _code_size, detail::executable_code_protection());
                  detail::set_jit_write_protect(true);
                  if (err != 0)
                     return false;
                  _code_disabled.store(false, std::memory_order_release);
               }
               return true;
            } else {
               int err = mprotect(_code_base, _code_size, detail::executable_code_protection());
               if (err != 0)
                  return false;
               _code_disabled.store(false, std::memory_order_release);
               return true;
            }
         } else {
            int err = mprotect(_code_base, _code_size, PROT_READ | PROT_WRITE);
            if (err != 0)
               return false;
            _code_disabled.store(false, std::memory_order_release);
            return true;
         }
      }
      /// Makes code pages unexecutable so the deadline timer can interrupt execution.
      bool disable_code() {
         if constexpr (detail::use_apple_jit_write_protect) {
            if (_is_jit) {
               // MAP_JIT pages are controlled by Apple's per-thread write-protection view and cannot be
               // treated as reliably revoked executable memory. AArch64 JIT timeouts use generated polls.
               return false;
            }
         }
         int err = mprotect(_code_base, _code_size, PROT_NONE);
         if (err != 0)
            return false;
         _code_disabled.store(true, std::memory_order_release);
         return true;
      }

      /// Returns true when generated code pages are currently protected as inaccessible.
      bool code_disabled() const { return _code_disabled.load(std::memory_order_acquire); }

      const void* get_code_start() const { return _code_base; }

      span<std::byte> get_code_span() const { return { (std::byte*)_code_base, _code_size }; }

      /* different semantics than free,
       * the memory must be at the end of the most recently allocated block.
       */
      template <typename T>
      void reclaim(const T* ptr, size_t size = 0) {
         SYS_VM_ASSERT(_offset / sizeof(T) >= size, wasm_bad_alloc, "reclaimed too much memory");
         SYS_VM_ASSERT(size == 0 || (char*)(ptr + size) == (_base + _offset), wasm_bad_alloc,
                       "reclaiming memory must be strictly LIFO");
         if (size != 0)
            _offset = ((char*)ptr - _base);
      }

      size_t largest_used_size() { return align_to_page(_largest_offset); }

      /*
       * Finalize the memory by unmapping any excess pages, this means that the allocator will no longer grow
       */
      void finalize() {
         if (_capacity != _offset) {
            std::size_t final_size = align_to_page(_offset);
            if (final_size < _capacity) { // final_size can grow to _capacity after align_to_page.
                                          // make sure no 0 size passed to munmap
               SYS_VM_ASSERT(munmap(_base + final_size, _capacity - final_size) == 0, wasm_bad_alloc,
                             "failed to finalize growable_allocator");
               _capacity = _offset = final_size;
               if (final_size == 0) {
                  // _base became invalid after munmap if final_size is 0 so
                  // set it to nullptr to avoid being used
                  _base = nullptr;
               }
            }
         }
      }

      void free() { SYS_VM_ASSERT(false, wasm_bad_alloc, "unimplemented"); }

      void release_base_memory() {
         if (_base != nullptr) {
            SYS_VM_ASSERT(munmap(_base, _capacity) == 0, wasm_bad_alloc, "failed to release base memory");
            _base = nullptr;
         }
      }

      void reset() { _offset = 0; }

      size_t                _offset         = 0;
      size_t                _largest_offset = 0;
      size_t                _capacity       = 0;
      char*                 _base           = nullptr;
      char*                 _code_base      = nullptr;
      size_t                _code_size      = 0;
      bool                  _is_jit         = false;
      uint32_t              timed_run_in_progress{ 0 }; // runs of this module inside timed_run; guarded by timed_run_transition_mutex
      std::atomic<bool>     _code_disabled{ false };
   };

   template <typename T>
   class fixed_stack_allocator {
    private:
      T*     raw      = nullptr;
      size_t max_size = 0;

    public:
      template <typename U>
      void free() {
         munmap(raw, max_memory);
      }
      fixed_stack_allocator(size_t max_size) : max_size(max_size) {
         raw = (T*)mmap(NULL, max_memory, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
         SYS_VM_ASSERT(raw != MAP_FAILED, wasm_bad_alloc, "mmap failed to alloca pages");
         mprotect(raw, max_size * sizeof(T), PROT_READ | PROT_WRITE);
      }
      inline T* get_base_ptr() const { return raw; }
   };

   class wasm_allocator {
    private:
      char*   raw  = nullptr;
      int32_t page = 0;

    public:
      template <typename T>
      void alloc(size_t size = 1 /*in pages*/) {
         if (size == 0)
            return;
         SYS_VM_ASSERT(page >= 0, wasm_bad_alloc, "require memory to allocate");
         SYS_VM_ASSERT(size + page <= max_pages, wasm_bad_alloc, "exceeded max number of pages");
         int err = mprotect(raw + (page_size * page), (page_size * size), PROT_READ | PROT_WRITE);
         SYS_VM_ASSERT(err == 0, wasm_bad_alloc, "mprotect failed");
         T* ptr = (T*)(raw + (page_size * page));
         memset(ptr, 0, page_size * size);
         page += size;
      }
      template <typename T>
      void free(std::size_t size) {
         if (size == 0)
            return;
         SYS_VM_ASSERT(page >= 0, wasm_bad_alloc, "require memory to deallocate");
         SYS_VM_ASSERT(size <= static_cast<uint32_t>(page), wasm_bad_alloc, "freed too many pages");
         page -= size;
         int err = mprotect(raw + (page_size * page), (page_size * size), PROT_NONE);
         SYS_VM_ASSERT(err == 0, wasm_bad_alloc, "mprotect failed");
      }
      wasm_allocator() {
         std::size_t syspagesize = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
         raw = (char*)mmap(NULL, max_memory + 2 * syspagesize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
         SYS_VM_ASSERT(raw != MAP_FAILED, wasm_bad_alloc, "mmap failed to alloca pages");
         int err = mprotect(raw, syspagesize, PROT_READ);
         SYS_VM_ASSERT(err == 0, wasm_bad_alloc, "mprotect failed");
         raw += syspagesize;
         page = 0;
      }
      ~wasm_allocator() {
         std::size_t syspagesize = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
         munmap(raw - syspagesize,
                max_memory + 2 * syspagesize); // raw is never null after wasm_allocator is constructed
      }
      // Initializes the memory controlled by the allocator.
      //
      // \post get_current_page() == new_pages
      // \post all allocated pages are zero-filled.
      void reset(uint32_t new_pages) {
         if (page >= 0) {
            memset(raw, '\0', page_size * page); // zero the memory
         } else {
            std::size_t syspagesize = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
            int         err         = mprotect(raw - syspagesize, syspagesize, PROT_READ);
            SYS_VM_ASSERT(err == 0, wasm_bad_alloc, "mprotect failed");
            page = 0;
         }
         if (new_pages > static_cast<uint32_t>(page)) {
            alloc<char>(new_pages - page);
         } else if (new_pages < static_cast<uint32_t>(page)) {
            free<char>(page - new_pages);
         }
      }

      // Signal no memory defined
      void reset() {
         if (page >= 0) {
            std::size_t syspagesize = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
            memset(raw, '\0', page_size * page); // zero the memory
            int err = mprotect(raw - syspagesize, page_size * page + syspagesize, PROT_NONE);
            SYS_VM_ASSERT(err == 0, wasm_bad_alloc, "mprotect failed");
         }
         page = -1;
      }

      template <typename T>
      inline T* get_base_ptr() const {
         return reinterpret_cast<T*>(raw);
      }
      template <typename T>
      inline T* create_pointer(uint32_t offset) {
         return reinterpret_cast<T*>(raw + offset);
      }
      inline int32_t get_current_page() const { return page; }
      bool           is_in_region(char* p) { return p >= raw && p < raw + max_memory; }

      span<std::byte> get_span() const {
         const std::size_t syspagesize = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
         return { (std::byte*)raw - syspagesize, max_memory + 2 * syspagesize };
      }
   };
}} // namespace sysio::vm
