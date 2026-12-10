// Gives a Linux test executable the sigaltstack() of Apple's libc, which refuses with ENOMEM any request whose ss_size
// is below Apple's MINSIGSTKSZ, SS_DISABLE included. A request these tests make that passes here also passes on Apple.

#include <cerrno>
#include <cstddef>

#include <signal.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace {

/// MINSIGSTKSZ of Apple's <sys/signal.h>.
constexpr std::size_t apple_min_signal_stack_size = 32768;

} // namespace

/// Replaces libc's sigaltstack() for this executable.
extern "C" int sigaltstack(const stack_t* __restrict ss, stack_t* __restrict old_ss) noexcept {
   if (ss != nullptr && ss->ss_size < apple_min_signal_stack_size) {
      errno = ENOMEM;
      return -1;
   }
   return static_cast<int>(::syscall(SYS_sigaltstack, ss, old_ss));
}
