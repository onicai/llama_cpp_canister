# Claude Instructions for llama_cpp_canister

## Project Overview

This is a C++ canister for running llama.cpp on the Internet Computer (ICP), built with icpp-pro.

## Filesystem Architecture

**Important:** ICP canisters do NOT have access to a traditional host filesystem. Instead, icpp-pro provides a virtual filesystem backed by stable memory through:

- [ic-wasi-polyfill](https://github.com/wasm-forge/ic-wasi-polyfill)
- [wasi2ic](https://github.com/wasm-forge/wasi2ic)

**Key characteristics:**
- Standard file operations (`fopen`, `std::ifstream`, etc.) work on mainnet
- Files persist across canister upgrades (stored in stable memory)
- No access to host OS filesystem (`/etc/passwd`, etc. don't exist)
- The virtual filesystem is contained entirely within the canister's stable memory

**Security implications:**
- Path traversal attacks cannot escape to the host system
- File operations are sandboxed within the canister's virtual filesystem
- Controllers already have full access to all canister data, so path traversal by controllers is not a privilege escalation

## Build Commands

```bash
# Activate conda environment
source /opt/miniconda3/etc/profile.d/conda.sh && conda activate llama_cpp_canister

# Build native executable (for unit tests)
icpp build-native

# Build WASM (for deployment)
icpp build-wasm

# Deploy to local network
icp network start -d
icp deploy -e local -y

# Deploy to IC mainnet
icp deploy -e production -y
```

## Testing

### Unit Tests (Native MockIC)

Location: `native/test_*.cpp`

**Pattern:**
```cpp
#include "../src/your_module.h"
#include "mock_ic.h"

void test_your_module(MockIC &mockIC) {
    std::string my_principal{MOCKIC_CONTROLLER};
    bool silent_on_trap = true;

    // Test format: name, function, input_hex, expected_output_hex, silent, principal
    mockIC.run_test(
        std::string(__func__) + ": " + "test description",
        your_canister_function,
        "4449444c...",  // Candid-encoded input (hex)
        "4449444c...",  // Candid-encoded expected output (hex)
        silent_on_trap,
        my_principal
    );
}
```

**Generating Candid hex strings:**
```bash
# Encode input
didc encode '(record { filename = "test.bin"; chunksize = 1024 : nat64; offset = 0 : nat64 })'

# Decode output (for debugging)
didc decode 4449444c...
```

**Running unit tests:**
```bash
make test-llm-native
```

It builds and runs `./build-native/mockic.exe` under `icpp run-native`, icpp-pro's memory
guard. Never run `mockic.exe` directly: natively nothing caps its memory, so a bug that
allocates without limit fills the host's memory within minutes. Over `NATIVE_MAX_GB` (4 GB; a healthy run
peaks at ~1.8 GB), the guard kills it, prints an ERROR and fails the run, in CI too.

**Adding a new test file:**
1. Create `native/test_yourmodule.cpp` and `native/test_yourmodule.h`
2. Add include to `native/main.cpp`
3. Call your test function from `main()`

### Smoke Tests (Python pytest)

Location: `test/test_*.py`

**Pattern:**
```python
from pathlib import Path
from icpp.smoketest import call_canister_api

ICP_YAML_PATH = Path(__file__).parent / "../icp.yaml"
CANISTER_NAME = "llama_cpp"

def test__your_test_name(network: str, principal: str) -> None:
    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="your_canister_method",
        canister_argument='(record { field = "value" })',
        network=network,
    )
    expected_response = '(variant { Ok = ... })'
    assert response == expected_response
```

**Running smoke tests:**

Since icpp-pro 6.0.0, pytest must be told which icp identity to run as — it
never reads or writes the machine-wide active identity (`icp identity default`).
Most endpoints are controller-only, so it must be the identity that deployed the
canister.

```bash
# Once: create the two test identities (plaintext, so icpp-pro can export the
# key and sign locally). `make test-llm-wasm` does this for you.
icp identity new llama-cpp-testing --storage plaintext
icp identity new llama-cpp-other-user --storage plaintext   # never a controller

# Deploy first, as the identity the tests will call as
icp network start -d
icp deploy -e local -y --identity llama-cpp-testing

# Run specific test
pytest -vv --network local --identity llama-cpp-testing test/test_files.py::test__your_test_name

# Run all tests in a file
pytest -vv --network local --identity llama-cpp-testing test/test_files.py
```

`--identity` can be replaced by exporting `ICPP_PRO_TEST_IDENTITY`.

**Available fixtures (from conftest.py):**
- `network` - "local" or "production"
- `identity` - Name of the identity the tests run as
- `principal` - That identity's principal
- `identity_default` - Dict with the session identity's info (name kept for backwards compat; it is NOT an identity called `default`)
- `identity_anonymous` - Dict with anonymous identity info; makes a test's calls run as anonymous
- `identity_non_controller` - Dict with a second, non-controller identity's info (project fixture, see `test/conftest.py`). Pass its `identity` to `call_canister_api(..., identity=...)` to call as an authenticated but unauthorized caller

## Code Patterns

### Shared Constants

Define in `src/utils.h` for reuse across modules:
```cpp
// Security limits to prevent unbounded memory allocation from user input
const uint64_t MAX_CHUNK_SIZE = 2 * 1024 * 1024; // ICP message size limit
const uint64_t MAX_FILENAME_SIZE = 4096;         // Linux PATH_MAX
const uint64_t MAX_SHA256_SIZE = 64;             // SHA256 hex string length
```

### Input Validation

Always validate user input before allocation or use:
```cpp
if (chunksize > MAX_CHUNK_SIZE) {
    ic_api.to_wire(CandidTypeVariant{
        "Err", CandidTypeVariant{
                   "Other", CandidTypeText{
                                std::string(__func__) + ": chunksize " +
                                std::to_string(chunksize) + " exceeds limit " +
                                std::to_string(MAX_CHUNK_SIZE)}}});
    return;
}
```

### Error Response Format

Use nested variants for errors:
```cpp
ic_api.to_wire(CandidTypeVariant{
    "Err", CandidTypeVariant{"Other", CandidTypeText{"Error message"}}});
```

### Controller Check

Most sensitive endpoints require controller access:
```cpp
void your_function() {
    IC_API ic_api(CanisterQuery{std::string(__func__)}, false);
    if (!is_caller_a_controller(ic_api)) return;
    // ... rest of function
}
```

## File Structure

```
llama_cpp_canister/
├── src/                    # Source files
│   ├── *.cpp / *.h        # Canister implementation
│   └── utils.h            # Shared constants and utilities
├── native/                 # Native unit tests
│   ├── main.cpp           # Test runner entry point
│   ├── test_*.cpp/h       # Test files
│   └── mock_ic.h          # MockIC framework (from icpp)
├── test/                   # Python smoke tests
│   ├── conftest.py        # pytest fixtures
│   └── test_*.py          # Smoke test files
├── build-native/           # Native build output
├── build/                  # WASM build output
└── icp.yaml               # icp-cli configuration
```

## Upstream icpp-pro process

This repo is part of the icpp-pro repo family; the multi-repo
feature-development and release process lives in
`../icpp-pro/README-feature-guide.md`.

- **icpp-pro version pins** (bumped in lockstep at every icpp-pro release,
  verified by `make -C ../icpp-pro check-sibling-pins`):
  - `requirements.txt` — `icpp-pro==X.Y.Z` (hard pin: icpp-pro decides the
    wasm bytes, so a bump changes the wasm hash)
  - `docker/docker-compose.yml` — the `icpp: &icpp "X.Y.Z"` anchor AND the
    `name: &base_name "llama-cpp-canister-build:icpp-X.Y.Z"` literal
  - `scripts/requirements.txt` — black/pylint/mypy at icpp-pro's versions
- **Role in icpp-pro's tiered sibling verification**: `make test-llm-native`
  is the cheap leg of `make -C ../icpp-pro siblings-verify-api`; wasm-affecting
  icpp-pro changes additionally run
  `make docker-build-wasm test-llm-wasm-prebuilt` (the release tier).
- An icpp-pro version bump changes the wasm hash, so it goes through this repo's
  own release process (`.claude/skills/llama_cpp_canister-release`).

## Upstream llama.cpp first

The canister runs what regular llama.cpp can do; the fork does not add capabilities of its own.
Before changing `src/llama_cpp_onicai_fork`, or writing canister code around a llama.cpp
capability, check whether upstream llama.cpp already provides it:

- an API in `include/llama.h`, or a helper in `common/`;
- a CLI flag in `common/arg.cpp` (note which tools it is registered for);
- how `llama-server`, `llama-embedding` or `llama-cli` do it.

Check both the fork's base and upstream master:
`git -C src/llama_cpp_onicai_fork fetch upstream`, then `git log` or `git grep` on
`upstream/master`. If upstream has it, use it the way upstream does: the same flags and the same
call sequence, with the canister-side code in `src/`.

An `ICPP-PATCH` in the fork is only for what the IC or wasm forces: no threads, no host files,
the instruction limits, logging into the canister log, state that persists across calls. When
one seems needed, say in the PR why upstream cannot do it, and get the maintainer's approval
before the fork commit.

Every fork commit, and the upstream changes to handle at the next llama.cpp upgrade, are
listed in "The next upgrade" in `README-contributors-guide.md`: keep that list current when
you add a fork commit.

## Workflow for Adding Security Fixes

For a flaw in a released version, first read "Security vulnerabilities" in
`README-Release-Guide.md`: the flaw stays private until its advisory is published, and
nothing about it, the fix included, is pushed before that section allows it.

1. **Add constants** to `src/utils.h` if needed
2. **Implement validation** in the relevant `.cpp` file
3. **Add unit test** to appropriate `native/test_*.cpp`
4. **Build and run unit tests**: `make test-llm-native`
5. **Add smoke test** to appropriate `test/test_*.py`
6. **Deploy and run smoke tests**: `icp deploy -e local -y --identity llama-cpp-testing && pytest -vv --network local --identity llama-cpp-testing test/test_*.py`

## Tips

- MockIC hex strings can differ in field ordering - run test first to get actual output
- `didc` tool is essential for encoding/decoding Candid
- Smoke tests depend on canister state - order of tests matters