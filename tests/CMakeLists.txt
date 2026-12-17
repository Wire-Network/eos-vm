# #############
# Defines unit tests, spec tests and fuzz tests for sys-vm.
# ############

enable_testing()
include(FetchContent)
include(CheckCXXSourceCompiles)

set(CATCH_BUILD_TESTING OFF CACHE BOOL "Disable Catch2 self-tests")
set(CATCH_INSTALL_DOCS OFF CACHE BOOL "Disable Catch2 documentation install")
set(CATCH_INSTALL_HELPERS OFF CACHE BOOL "Disable Catch2 helper install")

FetchContent_Declare(
   Catch2
   GIT_REPOSITORY https://github.com/catchorg/Catch2.git
   GIT_TAG v2.13.10
)
FetchContent_MakeAvailable(Catch2)

list(APPEND CMAKE_MODULE_PATH "${catch2_SOURCE_DIR}/contrib")
include(Catch)

# OPTIONS
option(ENABLE_TESTS "enable building of unit tests, spec tests." ON)
option(SOFTFLOAT_GENERATE_SPEC_TESTS "Regenerate specs if tooling is available." OFF)

# OPTION DEPS
cmake_dependent_option(ENABLE_FUZZ_TESTS "enable fuzz testing" OFF "ENABLE_TESTS" ON)

# CONFIG FILE GENERATION
configure_file(wasm_config.hpp.in ${CMAKE_CURRENT_BINARY_DIR}/wasm_config.hpp)

# GLOBAL CONFIG
include_directories(${CMAKE_CURRENT_BINARY_DIR})
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/spec")

set(WASM_SPEC_TESTS_LOCATION "" CACHE STRING "The location of the webassembly spec tests.")
set(WASM_BIN_DIR ${CMAKE_BINARY_DIR}/wasms)

find_program(WAST2JSON wast2json)

# TODO: Remove?
# add_subdirectory(memory_tests)

if(ENABLE_FUZZ_TESTS)
   add_subdirectory(fuzz)
endif()

if(ENABLE_SPEC_TESTS)
   # SPECS: Setup tooling to generate
   # These tests require manual maintenance
   set(SPEC_TESTS)

   macro(add_spec_test_impl name source)
      list(APPEND SPEC_TESTS ${CMAKE_CURRENT_SOURCE_DIR}/spec/${name}_tests.cpp)
      if(SOFTFLOAT_GENERATE_SPEC_TESTS AND WAST2JSON)
         add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/spec/${name}.json
            COMMAND ${WAST2JSON} --no-check ${source} -o ${name}.json && mv ${name}.json ${CMAKE_CURRENT_BINARY_DIR}/spec/${name}.json
            WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/wasms
            DEPENDS ${source}
         )
         add_custom_command(OUTPUT ${CMAKE_CURRENT_SOURCE_DIR}/spec/${name}_tests.cpp
            COMMAND spec_test_generator ${CMAKE_CURRENT_BINARY_DIR}/spec/${name}.json > ${CMAKE_CURRENT_SOURCE_DIR}/spec/${name}_tests.cpp
            DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/spec/${name}.json spec_test_generator)
         message("Generating: ${name}_tests.cpp")
      else()
         message("Using existing: ${name}_tests.cpp")
      endif()
   endmacro()

   macro(add_spec_test name)
      if(WASM_SPEC_TESTS_LOCATION)
         add_spec_test_impl(${name} ${WASM_SPEC_TESTS_LOCATION}/${name}.wast)
      else()
         list(APPEND SPEC_TESTS ${CMAKE_CURRENT_SOURCE_DIR}/spec/${name}_tests.cpp)
         message("Using existing: ${name}_tests.cpp")
      endif()
   endmacro()



   foreach(testcase address align binary binary-leb128 block br br_if br_table break-drop call_indirect
      call const conversions custom data elem
      endianness f32 f32_bitwise f32_cmp f64 f64_bitwise f64_cmp
      fac float_exprs float_literals float_memory float_misc forward
      func func_ptrs globals i32 i64 if int_exprs int_literals labels left-to-right
      load local_get local_set local_tee loop memory
      memory_redundancy memory_grow memory_size memory_trap names nop return
      select stack start store switch traps type typecheck
      unreachable unreached-invalid unwind
      utf8-custom-section-id utf8-import-field utf8-import-module
   )
      add_spec_test(${testcase})
   endforeach()

   add_spec_test_impl(e_block ${CMAKE_CURRENT_SOURCE_DIR}/spec/extra/block.wast)
   add_spec_test_impl(e_function ${CMAKE_CURRENT_SOURCE_DIR}/spec/extra/function.wast)
   add_spec_test_impl(e_globals ${CMAKE_CURRENT_SOURCE_DIR}/spec/extra/globals.wast)
   add_spec_test_impl(e_locals ${CMAKE_CURRENT_SOURCE_DIR}/spec/extra/locals.wast)
   add_spec_test_impl(e_memory ${CMAKE_CURRENT_SOURCE_DIR}/spec/extra/memory.wast)
   add_spec_test_impl(e_module ${CMAKE_CURRENT_SOURCE_DIR}/spec/extra/module.wast)
   add_spec_test_impl(e_table ${CMAKE_CURRENT_SOURCE_DIR}/spec/extra/table.wast)

   add_executable(sys_vm_spec_tests main.cpp ${SPEC_TESTS})
   setup_vm_target(sys_vm_spec_tests)
   target_link_libraries(sys_vm_spec_tests sys-vm Catch2::Catch2)
   target_include_directories(
      sys_vm_spec_tests
      PUBLIC
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/../include
      ${CMAKE_CURRENT_BINARY_DIR}/spec
   )

   target_compile_definitions(
      sys_vm_spec_tests
      PUBLIC
      -DCATCH_CONFIG_NO_POSIX_SIGNALS
   )

   catch_discover_tests(sys_vm_spec_tests)

   # SPECS: Download `known-good` specs from Github
   if(NOT SOFTFLOAT_GENERATE_SPEC_TESTS)
      include(ExternalProject)
      message(NOTICE "Fetching sys_vm_test_wasms...")
      ExternalProject_Add(
         sys_vm_test_wasms
         PREFIX ${WASM_BIN_DIR}-prefix
         GIT_REPOSITORY "https://github.com/wire-network/wire-sys-vm-test-wasms.git"
         GIT_PROGRESS 1
         SOURCE_DIR ${WASM_BIN_DIR}
         BINARY_DIR ${WASM_BIN_DIR}
         UPDATE_DISCONNECTED 0
         BUILD_ALWAYS 0
         DOWNLOAD_ONLY 1
         LOG_DOWNLOAD 1
         USES_TERMINAL_DOWNLOAD 1
         CONFIGURE_COMMAND ""
         BUILD_COMMAND ""
         INSTALL_COMMAND ""
      )
   endif()

   # SPEC GENERATOR
   add_executable(spec_test_generator ${CMAKE_CURRENT_SOURCE_DIR}/spec_test_generator/spec_test_generator.cpp)
   setup_vm_target(spec_test_generator)
endif()

add_executable(unit_tests main.cpp
   allocator_tests.cpp
   sysio_max_nested_structures_tests.cpp
   guarded_ptr_tests.cpp
   varint_tests.cpp
   variant_tests.cpp
   host_functions_tests.cpp
   host_call_operand_tests.cpp
   preconditions_tests.cpp
   allow_code_after_function_end_tests.cpp
   allow_invalid_empty_local_set_tests.cpp
   allow_u32_limits_flags_tests.cpp
   allow_zero_blocktype_tests.cpp
   forbid_export_mutable_globals_tests.cpp
   max_br_table_elements_tests.cpp
   max_code_bytes_tests.cpp
   max_func_local_bytes_tests.cpp
   max_linear_memory_init_tests.cpp
   max_local_sets_tests.cpp
   max_memory_offset_tests.cpp
   max_mutable_globals_tests.cpp
   max_nested_structures_tests.cpp
   max_pages_tests.cpp
   max_section_elements_tests.cpp
   max_table_elements_tests.cpp
   null_tests.cpp
   reentry_tests.cpp
   signals_tests.cpp
   signal_chaining_tests.cpp
   jit_revoked_code_tests.cpp
   stack_restriction_tests.cpp
   watchdog_tests.cpp
   implementation_limits_tests.cpp
   instantiation_tests.cpp
   aarch64_jit_tests.cpp
   host_call_timeout_tests.cpp
   backend_tests.cpp
   unreachable_call_tests.cpp
   native_frame_tests.cpp
   call_timeout_tests.cpp
   branch_reach_tests.cpp
   fp_control_tests.cpp
   call_indirect_type_tests.cpp
   import_count_tests.cpp
   unreachable_stack_tests.cpp
   runtime_parity_tests.cpp
   stack_switch_tests.cpp
   vector_tests.cpp)
setup_vm_target(unit_tests)
target_link_libraries(unit_tests sys-vm Catch2::Catch2)
target_compile_definitions(unit_tests PUBLIC -DCATCH_CONFIG_NO_POSIX_SIGNALS)

set(SYS_VM_CMAKE_REQUIRED_INCLUDES ${CMAKE_REQUIRED_INCLUDES})
set(CMAKE_REQUIRED_INCLUDES "${PROJECT_SOURCE_DIR}/include")
check_cxx_source_compiles([=[
#include <sysio/vm/config.hpp>
#if !SYS_VM_HAS_AARCH64_JIT_BACKEND
#error AArch64 JIT backend is disabled.
#endif
int main() { return 0; }
]=] SYS_VM_HAS_AARCH64_JIT_BACKEND_FOR_BENCHMARK)
set(CMAKE_REQUIRED_INCLUDES ${SYS_VM_CMAKE_REQUIRED_INCLUDES})
unset(SYS_VM_CMAKE_REQUIRED_INCLUDES)

if(SYS_VM_HAS_AARCH64_JIT_BACKEND_FOR_BENCHMARK)
   add_executable(aarch64_jit_benchmark aarch64_jit_benchmark.cpp)
   setup_vm_target(aarch64_jit_benchmark)
   target_link_libraries(aarch64_jit_benchmark sys-vm)
endif()

# Its own executable, so every sys-vm longjmp in it is the fortified one whatever the build type. The check lives
# in glibc and is chosen where longjmp is called, which for a header-only library is the test itself.
add_executable(fortified_exit_tests main.cpp alternate_stack_exit_tests.cpp)
setup_vm_target(fortified_exit_tests)
target_link_libraries(fortified_exit_tests sys-vm Catch2::Catch2)
target_compile_definitions(fortified_exit_tests PUBLIC -DCATCH_CONFIG_NO_POSIX_SIGNALS)
target_compile_options(fortified_exit_tests PRIVATE -O2 -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=2)

# Timing tests check their limit only after the work returns; the CTest timeout stops one whose work regresses. The
# exit tests take it too, so a run that stops making progress fails instead of stalling the suite.
set(UNIT_TESTS_TIMING_TIMEOUT_SECONDS 60)

# The same tests with the VM signal handler leaving the alternate signal stack through sigreturn, and with sigaltstack()
# refusing requests smaller than Apple's MINSIGSTKSZ, as on Apple.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
   add_executable(signal_landing_exit_tests main.cpp alternate_stack_exit_tests.cpp apple_sigaltstack_rule.cpp)
   setup_vm_target(signal_landing_exit_tests)
   target_link_libraries(signal_landing_exit_tests sys-vm Catch2::Catch2)
   target_compile_definitions(signal_landing_exit_tests PUBLIC -DCATCH_CONFIG_NO_POSIX_SIGNALS
                              -DSYS_VM_SIGNAL_RETURN_LANDING=1)
   target_compile_options(signal_landing_exit_tests PRIVATE -O2 -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=2)
   catch_discover_tests(signal_landing_exit_tests PROPERTIES TIMEOUT ${UNIT_TESTS_TIMING_TIMEOUT_SECONDS})
endif()

# The popcnt tests with the x86_64 JIT's fallback for CPUs without the instruction.
add_executable(popcnt_fallback_tests main.cpp runtime_parity_tests.cpp)
setup_vm_target(popcnt_fallback_tests)
target_link_libraries(popcnt_fallback_tests sys-vm Catch2::Catch2)
target_compile_definitions(popcnt_fallback_tests PUBLIC -DCATCH_CONFIG_NO_POSIX_SIGNALS -DSYS_VM_TEST_POPCNT_FALLBACK)
catch_discover_tests(popcnt_fallback_tests TEST_SPEC "[popcnt]")

# UNIT_TESTS: Discover
# Tests tagged [large_memory] commit gigabytes of memory, so CTest runs them one at a time.
catch_discover_tests(unit_tests TEST_SPEC "~[timing]~[large_memory]")
catch_discover_tests(unit_tests TEST_SPEC "[timing]~[large_memory]"
                     PROPERTIES TIMEOUT ${UNIT_TESTS_TIMING_TIMEOUT_SECONDS})
catch_discover_tests(unit_tests TEST_SPEC "[large_memory]"
                     PROPERTIES RUN_SERIAL TRUE TIMEOUT ${UNIT_TESTS_TIMING_TIMEOUT_SECONDS})
catch_discover_tests(fortified_exit_tests PROPERTIES TIMEOUT ${UNIT_TESTS_TIMING_TIMEOUT_SECONDS})
