---
name: llama_cpp_canister-release-test
description: Test a published llama_cpp_canister release zip end-to-end, in CI by default (Qwen3-0.6B default flow)
disable-model-invocation: false
user-invocable: true
argument-hint: [release-tag]
allowed-tools: Bash, Read, AskUserQuestion
---

# Test llama_cpp_canister Release

Tests that a release zip contains everything needed and works end-to-end, using the
**Qwen3-0.6B** default flow (v0.13.0+).

## In CI (the default)

The `release-test` workflow tests a published zip: the hashes, the deploy, the model upload with
the zip's own scripts, `test/test_qwen3.py`, and the funnAI replay of `test/test_ic0502_repro.py`
on Qwen2.5-0.5B.

```bash
gh workflow run release-test.yml --repo onicai/llama_cpp_canister -f tag=<TAG>
```

Add `-f replay_cycles=50` while `LLAMA_CPP_COMMIT` in the tag's `version_fork.env`
(`git show <TAG>:version_fork.env`) differs from the one at the last full release (not an rc)
before that tag: every candidate on a new llama.cpp, and its final release.

Without a tag it tests the latest release, which is never a prerelease: name a release candidate
by its tag. The command prints the URL of the run (`gh` 2.87.0 or later). Wait for that run in the
background, for up to 100 minutes (its jobs stop after 90):

```bash
gh run watch --exit-status --interval 60 --repo onicai/llama_cpp_canister <run id>
```

Use the maintainer's own wait tool instead when their instructions describe one. A non-zero exit is not yet a red run: the watch also ends on a
failed API call. Read `gh run view <run id> --repo onicai/llama_cpp_canister --json status,conclusion`,
and start the wait again unless the status is `completed`.

Report the tag, the result of both jobs, whether a job warned that it re-ran the known
`test__multi_turn_recall` flake, and the link to the run. On a failure, read the log
(`gh run view <run id> --repo onicai/llama_cpp_canister --log-failed`) and report the cause.

## By hand

Use the steps below only when the user asks for a run on their own machine, for example to debug a
red workflow run. Follow them in order. Abort and report on any failure, except the known local flake called out in step 8.

## 1. Download & unzip release

Ask the user which release tag to test. If they say "latest":

```bash
gh release view --repo onicai/llama_cpp_canister --json tagName --jq '.tagName'
```

"Latest" skips prereleases, so a release candidate (e.g. `v0.23.0rc1`) is tested by its
tag.

Download and unzip:

```bash
rm -rf /tmp/llama_cpp_release_test
mkdir -p /tmp/llama_cpp_release_test
gh release download <TAG> --repo onicai/llama_cpp_canister --dir /tmp/llama_cpp_release_test
mkdir -p /tmp/llama_cpp_release_test/<TAG>
unzip /tmp/llama_cpp_release_test/llama_cpp_canister_<TAG>.zip -d /tmp/llama_cpp_release_test/<TAG>/
```

All subsequent commands run from `/tmp/llama_cpp_release_test/<TAG>/`.

Sanity-check the zip: `build/llama_cpp.wasm`, `build/llama_cpp.did` and
`build/llama_cpp.wasm.sha256` present, `icp.yaml` has **four** canisters
(`llama_cpp`, `llama_cpp_qwen25`, `llama_cpp_qwen3_17b`, `llama_cpp_kev`), and `test/test_qwen3.py` exists.

Since the build became reproducible, confirm the zip carries the wasm the release
advertises — the release title and body both state the sha256, and the release publishes
the bare wasm alongside the zip:

```bash
shasum -a 256 /tmp/llama_cpp_release_test/<TAG>/build/llama_cpp.wasm
cat /tmp/llama_cpp_release_test/<TAG>/build/llama_cpp.wasm.sha256
cat /tmp/llama_cpp_release_test/<TAG>/BUILD-PROVENANCE.txt   # fork commit + pinned toolchain
```

All three must agree with the hash in the release title. If they do not, abort — the
release is not trustworthy.

## 2. Start from a CLEAN local network

icp-cli runs one local network **per project** and has no `--clean` flag. The
clean-slate equivalent is to stop the network and remove the disposable cache. NEVER
remove `.icp/data` — it holds committed mainnet id mappings; only `.icp/cache` is
disposable. Never kill `pocket-ic` processes by name: they can belong to other projects.

```bash
icp network stop 2>/dev/null || true   # exits non-zero when none is running — that's fine
rm -rf .icp/cache
```

Verify the icp-cli version (`icp --version`); this flow was last validated on 1.7.0 (v0.25.0rc1).

## 3. Create conda environment + install deps

(If `conda` is not on your PATH, source the hook with the full path to your
conda installation instead of the `conda info --base` form below.)

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda create -y -n llama_cpp_canister_release_test python=3.11
conda activate llama_cpp_canister_release_test
cd /tmp/llama_cpp_release_test/<TAG>
pip install -r requirements.txt
```

(On Python 3.11 you get `icpp-binaryen 116.0.0`; that is expected and works. It
bundles Binaryen 116 as a real shared library for macOS and for Linux x86_64
with glibc 2.35 or newer -- it publishes a `manylinux_2_35_x86_64` wheel and no
sdist -- so this step no longer needs a Mac.)

## 4. Deploy + configure the Qwen3 canister

`icp.yaml` defines four canisters — deploy only **`llama_cpp`** (the Qwen3 default).
`icp network start -d` picks a random ephemeral port; never hardcode `localhost:8000`.

Deploy as `llama-cpp-testing`: since icpp-pro 6.0.0 pytest is told which identity to
run as, and a canister's controller is whoever deployed it, so the two must agree.
Create it once with `icp identity new llama-cpp-testing --storage plaintext`.
Exporting `ICPP_PRO_TEST_IDENTITY` makes `python -m scripts.upload` (step 7) sign as
that identity too, which it must — only a controller may upload.

```bash
cd /tmp/llama_cpp_release_test/<TAG>
export ICPP_PRO_TEST_IDENTITY=llama-cpp-testing
icp network start -d
icp deploy llama_cpp -e local -y --identity "$ICPP_PRO_TEST_IDENTITY"
icp canister settings update llama_cpp --wasm-memory-limit 4026531840 -e local --identity "$ICPP_PRO_TEST_IDENTITY"   # 3.75 GiB — REQUIRED for Qwen3
icp canister top-up llama_cpp --amount 20000000000000 -e local                   # ~20T cycles
icp canister call llama_cpp health '()' -e local --query                         # -> Ok 200
icp canister status llama_cpp -e local | grep "Wasm memory limit"                # -> 4_026_531_840
```

## 5. Check the get_memory_status endpoint (new in v0.13.0)

```bash
icp canister call llama_cpp get_memory_status '()' -e local --query --identity "$ICPP_PRO_TEST_IDENTITY"  # -> Ok { wasm_heap_bytes; stable_bytes }
icp canister call llama_cpp get_memory_status '()' -e local --query --identity anonymous                  # -> Err "Access Denied"
```

## 6. Get the Qwen3 model

Download from HuggingFace, OR (faster) copy a local sha256-verified copy to skip the
639 MB download:

```bash
cd /tmp/llama_cpp_release_test/<TAG>
mkdir -p models/Qwen/Qwen3-0.6B-GGUF
wget -c -O models/Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf \
  https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf
```

Verify SHA256 (abort immediately if it does not match):

```bash
echo "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031  models/Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf" | shasum -a 256 -c
```

## 7. Upload model into canister

```bash
cd /tmp/llama_cpp_release_test/<TAG>
python -m scripts.upload --network local --canister llama_cpp \
  --canister-filename models/model.gguf --filetype gguf \
  --hf-sha256 "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031" \
  models/Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf
```

Optionally confirm on-chain: `icp canister call llama_cpp -e local uploaded_file_details
'(record { filename = "models/model.gguf" })'` → filesize `639_446_688`, matching sha256.

## 8. Run pytest

```bash
cd /tmp/llama_cpp_release_test/<TAG>
pytest -vv --network local --identity "$ICPP_PRO_TEST_IDENTITY" test/test_qwen3.py
```

The suite loads Qwen3 at `--ctx-size 16384 --batch-size 64 --ubatch-size 64` (dual q8_0)
and runs non-thinking generation + multi-turn recall.

**KNOWN local flake — do not treat a single occurrence as a release failure.**
`test__multi_turn_recall` can *intermittently* trap with `heap out of bounds` (IC0502)
during generation on the **local pocket-ic** replica, even though the heap peaks at
~1.76 GiB — the same footprint as mainnet (where it passes 5/5) and well under the 3.75 GiB
limit. So it is **not** an out-of-memory condition, and it is recoverable (the canister keeps
working; a subsequent `load_model` succeeds). If — and only if — exactly this test fails,
**re-run the whole suite**; a clean 5/5 confirms it was a local boundary flake. A
deterministic failure of the other tests is a real problem.

## 9. (Optional) Qwen2.5 regression

The release also serves the previous default, Qwen2.5-0.5B, via the `llama_cpp_qwen25`
canister and `test/test_qwen2.py`. To exercise it: `icp deploy llama_cpp_qwen25 -e local -y --identity "$ICPP_PRO_TEST_IDENTITY"`, download
the Qwen2.5 gguf (sha256 `ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e`),
upload it to `llama_cpp_qwen25`, then `pytest -vv --network local --identity "$ICPP_PRO_TEST_IDENTITY" test/test_qwen2.py`.

## 10. Cleanup

```bash
cd /tmp/llama_cpp_release_test/<TAG>
icp network stop
```

Ask the user if they want to remove the test directory and conda environment. If yes:

```bash
rm -rf /tmp/llama_cpp_release_test
source "$(conda info --base)/etc/profile.d/conda.sh"
conda env remove -y -n llama_cpp_canister_release_test
```

## 11. Summary

Report:
- Which release tag was tested
- Whether all tests passed (and whether a re-run was needed to clear the known
  multi_turn_recall local flake)
- Any issues encountered during the test
