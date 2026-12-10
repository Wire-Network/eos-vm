/**
 *  @file
 *  @copyright defined in eos/LICENSE.txt
 */
#include <sysio/vm/allocator.hpp>

#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>

#include <string>

// Catch2 reports an exception by its what(), which for a sys-vm exception names only its type; the detail names the
// failure.
CATCH_TRANSLATE_EXCEPTION(const sysio::vm::exception& e) { return std::string(e.what()) + ": " + e.detail(); }

sysio::vm::wasm_allocator wa;
