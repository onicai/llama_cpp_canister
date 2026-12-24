---
name: new-feature-development
description: End-to-end lifecycle for adding a new capability to llama_cpp_canister — design, implement, test, document, and verify with no regressions
disable-model-invocation: false
user-invocable: true
allowed-tools: Bash, Read, Edit, Write, AskUserQuestion, Skill
---

# New Feature Development for llama_cpp_canister

A repeatable lifecycle for adding a new capability (endpoint, timer, config,
etc.) to the canister. It generalizes the project's "Workflow for Adding
Security Fixes" (see `CLAUDE.md`). Follow the steps in order; **reuse existing
patterns** rather than inventing new ones.

The recurring cycle-balance monitor (`src/cycle_balance.{h,cpp}`,
`native/test_cycle_balance.cpp`, `test/test_cycle_balance.py`) is a reference
example that was built with exactly this lifecycle — copy its shape.

## 1. Explore precedents first

Before writing anything, find the closest existing feature and copy its
structure. Known good templates in this repo:

- **Recurring timer** → `src/cache_cleanup.{h,cpp}` (start/stop, idempotent
  re-arm, worker that does NOT construct its own `IC_API`) and
  `src/cycle_balance.{h,cpp}`.
- **Admin RBAC gating** → `src/auth.h`: `has_admin_query_role` /
  `has_admin_update_role` (+ `*_or_whitelisted` for user-facing endpoints) and
  `send_access_denied_api_error`.
- **Simple endpoints** → `src/health.cpp`, `src/whoami.cpp`,
  `src/max_tokens.cpp`.
- **Persistent state** → plain `static` / global C++ variables (orthogonal
  persistence; see `src/auth.cpp`, `src/max_tokens.cpp`). Note: timer state and
  plain globals are wiped on upgrade unless saved, as `src/settings.{h,cpp}` does.

Use the `Explore` subagent to locate the right precedent if unsure.

## 2. Clarify requirements with the user

Resolve open design questions BEFORE coding (use `AskUserQuestion`):
- Lifecycle: operator-driven start endpoint vs auto-start? (Existing timers are
  operator-driven. `canister_post_upgrade` in `src/settings.cpp` re-arms the cleanup
  timer when it was running.)
- Return shape and error behavior (e.g. what to return when a feature is "off").
- Naming convention (most endpoints are snake_case; RBAC ones are camelCase).

## 3. Create a feature branch

```bash
git fetch origin && git checkout -b feature/<name> origin/main
```

Use `fix/`, `docs/` or `chore/` instead of `feature/` where it fits. CI ignores branches
named `release/v*`.

## 4. Implement

- New `src/<feature>.{h,cpp}`. Each endpoint is a free function whose name
  matches the `.did` method; export it via `WASM_SYMBOL_EXPORTED("canister_query <name>")`
  or `"canister_update <name>"` in the header.
- First line of every endpoint: `IC_API ic_api(CanisterQuery{std::string(__func__)}, false);`
  (or `CanisterUpdate`). Gate sensitive endpoints with the `has_admin_*` helpers
  and `send_access_denied_api_error`.
- Timer callbacks run inside `canister_global_timer`'s `IC_API` frame and MUST
  NOT construct their own `IC_API` — call raw `ic0.h` imports for system calls,
  and `IC_API::time()` (static) for time.
- Add types + service methods to `src/llama_cpp.did`. Reuse existing result
  types (`ApiError`, `StatusCodeRecordResult`) where they fit.
- `icpp.toml` auto-globs `src/*.cpp` and `native/*.cpp` — no build-config edit
  needed for new files.

### A feature that needs a fork change

Check upstream llama.cpp first ("Upstream llama.cpp first" in `CLAUDE.md`). If an
`ICPP-PATCH` is still needed, it is a separate commit on the fork's `onicai` branch (get
the maintainer's approval first), followed by a `version_fork.env` bump. Every fork
commit has to be carried over at the next llama.cpp upgrade, so add it to "The next
upgrade" in `README-contributors-guide.md`, with the check that proves it survived (a
grep and the test that fails without it), as item 6 there does for the laya
layer-window patch.

## 5. Test

- **Native MockIC**: `native/test_<feature>.{cpp,h}`; wire `#include` + call
  into `native/main.cpp`. For expected Candid hex of error variants, reuse the
  ACTUAL C++ output (the type-table ordering differs from `didc`'s — see the
  `ACCESS_DENIED_API_ERROR` constant). Tip: the MockIC seeds a deterministic
  cycle balance of 3'000'000'000'000 and lets you pin time with
  `ic0mock_set_time_override`.
- **pytest smoke**: `test/test_<feature>.py`; add it to the `test_paths` list in
  `scripts/qa_deploy_and_pytest.py` so it runs in the full QA scenario. Compare
  responses with the `norm()` helper from `test/candid_compat.py` (the tests
  route `call_canister_api` through it): icp-cli wraps records over indented lines
  and omits dfx's trailing `;` before `}`, so assert `response == norm(expected)`.
- Clean `.canister_cache` between repeated native runs — leftover files make
  filesystem-touching tests (e.g. cache_cleanup) non-deterministic.

### Test completeness review (always)

Before the PR is opened, review whether the tests cover the change, independently of the
tests you just wrote: a reviewer (a fresh agent, given the diff and the test files, not your
conclusions) lists every behaviour the change adds or alters and, for each, the test that
exercises it (`file:function`) or NONE. In the canister, look in particular at:

- every input that can reach a `throw` or an abort: a throw traps here, even when upstream
  catches it (guide class 1); an `Err` an app depends on needs a test that asserts it;
- what must survive an upgrade (files, caches, settings, roles) and the cost of a call
  against the instruction limit;
- each error message a user can get, with the exact text.

Add the missing tests, or list in the PR why one is not needed. The review's table goes
into the PR description.

## Only write what was verified

PR descriptions, docs, release notes, commit messages and code comments state only what was
checked: a test, a measurement, a grep or the source read. When something was not checked,
leave it out or say so ("not measured", "not verified", "likely, because ..."). Do not
generalise one measurement ("cheaper") past the workload it covered, and do not give a cause
for a result unless an experiment isolated it.

## 6. Document

Add a README section explaining what the feature does, its operator-driven
lifecycle, the required admin roles, and copy-pasteable `icp canister call`
examples (including any "off"/error responses).

## 7. Verify — targeted

```bash
source /opt/miniconda3/etc/profile.d/conda.sh && conda activate llama_cpp_canister

# Format the new files with the repo's clang-format:
"$HOME/.icpp/wasi-sdk/wasi-sdk-25.0/bin/clang-format" --style=file -i src/<feature>.* native/test_<feature>.*

# Native unit tests (under icpp run-native's memory guard; never run mockic.exe directly):
make test-llm-native

# WASM build + local deploy (regenerates declarations):
# Deploy as the identity the tests call as: since icpp-pro 6.0.0 pytest is told
# which identity to run as, and a canister's controller is whoever deployed it.
# `make test-llm-wasm` creates it; otherwise:
#   icp identity new llama-cpp-testing --storage plaintext
export ICPP_PRO_TEST_IDENTITY=llama-cpp-testing
icpp build-wasm
icp network start -d
icp deploy -e local -y --identity "$ICPP_PRO_TEST_IDENTITY"

# Exercise the new endpoints:
icp canister call llama_cpp <new_endpoint> '()' -e local --identity "$ICPP_PRO_TEST_IDENTITY"

# New smoke tests:
pytest -vv --network local --identity "$ICPP_PRO_TEST_IDENTITY" test/test_<feature>.py
```

## 8. Verify — full regression

```bash
make all-static   # cpp-format + python format/lint/type
make test-llm-native   # native MockIC
make test-llm-wasm     # qa_deploy_and_pytest (deploys tiny model, runs pytest suites)
# or all three at once:
make all-tests
```
`make all-tests` should end with "Congratulations, everything passed!".

Note: `make test-llm-wasm` (and the qwen2 walkthrough below) require
`python -m scripts.upload` to load a model. If that step fails with
`404 .../api/v3/.../query` (an icp_core agent vs replica mismatch), the
upload tooling is broken in your environment — the model-dependent suites can't
run until it's fixed. The native, static, and icp-based smoke suites
(`call_canister_api` shells out to icp, so they still work) remain valid.

## 9. Verify — full README walkthrough

Deploy the qwen2 model following the exact README "Getting Started" steps
(download → deploy → top-up cycles → upload+verify sha256 → load_model →
set_max_tokens → new_chat → run_update until `generated_eog = true`), then
exercise the new feature on the live, model-loaded canister. Confirms no
regression in the inference path. Also run:
```bash
pytest -vv --network local --identity "$ICPP_PRO_TEST_IDENTITY" test/test_canister_functions.py
pytest -vv --network local --identity "$ICPP_PRO_TEST_IDENTITY" test/test_qwen2.py
```

## 10. Commit

A single-line subject, then an `Assisted-by: <model name>` trailer
naming the model that helped, no `Co-Authored-By` trailer, never `--no-verify`. The
same holds for commits in `src/llama_cpp_onicai_fork` (its `AGENTS.md` asks for the
trailer too).

```bash
git add -A && git commit -m "<concise single-line summary>" -m "Assisted-by: <model name>"
```

## 11. Review and open the pull request

Before every push to the PR, on a larger change run `/simplify` first. Then run
the reviews of the README's Contributing section in this order, each until it
has nothing left to address:

1. `/code-review` on the branch diff.
2. `/security-review` on the branch diff.

Commit the fixes they make, then push and open the PR into `main`
(`git push -u origin HEAD`, `gh pr create`); its description lists
what each review found and what was done about it. A vulnerability in a released version is
handled as "Security vulnerabilities" in `README-Release-Guide.md` says: read it before you
push or post anything about the flaw. CodeRabbit also reviews the PR on GitHub,
except one that fixes such a vulnerability:
handle its comments with `/coderabbit:autofix`. It never blocks a merge.
When the change touches `CLAUDE.md`, skills or other instruction files, also run
`/claude-api prompt-audit` on them.

## 12. CI and merge

`cicd-linux` (static checks, and the wasm QA against the Docker-built wasm) and `cicd-mac`
(the native exact-token tests) start on a push that changes the paths they list; each takes
45 to 55 minutes. When the pull request changes code, tests, or a build or deploy file
(`wasi-shims/`, `icp.yaml` and `version_clang.txt` too, which the workflows do not list), both
must be green on its head, or on an earlier commit since which only docs or skills changed
(`git diff --stat <sha> HEAD`). When the paths kept one from starting, start it on the branch:
`gh workflow run <cicd-linux.yml or cicd-mac.yml> --repo onicai/llama_cpp_canister --ref <branch>`.
That run tests the branch's tip: wait for it by the URL the command prints.

Wait for the runs in the background, one wait per run:

```bash
gh run list --repo onicai/llama_cpp_canister --commit <full sha>
gh run watch --exit-status --interval 60 --repo onicai/llama_cpp_canister <run id>
```

Use the maintainer's own wait tool instead when their instructions describe one. A non-zero
exit is not yet a red run: the watch also ends on a failed API call. Read `gh run view <run id> --repo onicai/llama_cpp_canister --json status,conclusion`,
and start the wait again unless the status is `completed`.
Fix what fails, and review the fix before you push it.

Squash-merge, and only when the maintainer approved this pull request's merge. Otherwise stop at the
ready pull request and ask.
