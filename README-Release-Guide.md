# Release Guide

How to create a new release of `llama_cpp_canister`.

## Prerequisites

- The latest `cicd-linux` AND `cicd-mac` workflow runs on `main` must both have
  succeeded. The release workflow checks both automatically and will fail if
  either is red. They cover different ground: `cicd-linux` runs static analysis
  and the wasm QA against the Docker-built wasm (the bytes this release ships),
  `cicd-mac` runs the native exact-token tests on x86_64 macOS, the baseline CI enforces.
- All changes intended for the release are merged into `main`.

## Steps

### 1. Open the release pull request and the review pull request

On a branch `release/v<version>` off `main`:

- update `version.txt` in the repo root to the release version (e.g. `0.8.0`);
- add the release notes, `docs/release-notes/v<version>.md`, written with
  `scripts/make-release-summary.txt` (the release workflow refuses a tag without them).

Commit both, and open two pull requests from the branch:

- the **release pull request** into `main`;
- a draft **review pull request** into `release-base/<prev>`, a branch pushed at the previous
  release tag (rc included). Its diff is everything since that release. It is for review only,
  and is closed, not merged.

### 2. Review and merge the release pull request

- The release pull request gets the reviews in the README's [Contributing](README.md#contributing)
  section.
- The review pull request gets a deep code review, `/code-review ultra`, started by a
  maintainer (it is billed), and a Claude Security scan, `/claude-security` "Scan changes" at
  high effort. Record the `main` commit the scan covered (`scanned base: <sha>`) on the release
  pull request.

Fix their findings before merging; a code fix goes through its own pull request into `main`,
the release branch is then rebased on it, and what the rebase brought in is scanned too. The
release pull request lists what each review found and what was done about it. A vulnerability
in a released version goes through [Security vulnerabilities](#security-vulnerabilities) instead.

Squash-merge with the commit subject exactly `v<version>`, without the `(#NN)` suffix:
`scripts/make-release-desc.sh` leaves bare version commits out of the next changelog. Then close
the review pull request, and delete the release branch and `release-base/<prev>`.

### 3. Trigger the release workflow

Take the head of `main` as `S`. Everything between the scanned base and `S`, other than the
`v<version>` commit, must have been scanned; scan what merged after the scan. Wait until the
`cicd-linux` and `cicd-mac` runs on `main` have finished and succeeded, then trigger the
workflow from `main` with `S`. It refuses to build when `main` has moved past `S`, so the
release contains only scanned code:

1. Go to **Actions** > **Release llama_cpp_canister** in the GitHub UI.
2. Click **Run workflow**.
3. Enter the tag for the release (e.g. `v0.8.0`) and the full sha of `S`.
4. Click **Run workflow** to start.

When a run fails in its last step, after it created the release, the tag exists and a new run
refuses it. Check that the release is partial (assets missing) and that nobody has used it yet,
then delete it with its tag (`gh release delete v<version> --repo onicai/llama_cpp_canister --cleanup-tag`)
before retrying.

### 4. What the workflow does

| Step                      | Description                                                                                                         |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| **check-ci-status**       | Refuses unless all gates pass (see below), and the newest `cicd-linux` AND `cicd-mac` runs on `main` finished green |
| **docker build**          | Builds the wasm in the pinned `linux/amd64` image (`make docker-build-base`, `docker-build-wasm`)                   |
| **compute hashes**        | sha256 of `out/llama_cpp.wasm`; also written to the run summary                                                     |
| **zip release files**     | Packages `build/`, `scripts/`, `test/`, `icp.yaml`, `version.txt`, `BUILD-PROVENANCE.txt`, etc.                     |
| **create GitHub release** | Attaches the zip, the bare `llama_cpp.wasm` and `llama_cpp.wasm.sha256`                                             |

The gates: the run is dispatched from `main`, at the full sha given; the tag has the form
`vX.Y.Z` or `vX.Y.ZrcN` and does not exist yet; `version.txt` matches the tag; and the release
notes exist.

The build runs on `ubuntu-22.04` inside Docker, not on a macOS runner: the point is that
anyone can reproduce the artifact. The tests run in `cicd-linux.yml` (the wasm QA, against
a Docker build of this same commit) and `cicd-mac.yml` (the native exact-token tests), both
of which this workflow is gated on.

The release page shows, at the top, the wasm sha256 and the two commits it was built from
(this repo, and the pinned `llama_cpp_onicai_fork`), plus the commands to reproduce it.

### 5. Post-release verification

After the workflow completes:

1. Download the zip artifact from the GitHub release page.
2. Unzip and verify the contents include:
   - `build/llama_cpp.wasm` and `build/llama_cpp.did`
   - `scripts/` with upload/download tooling
   - `test/` with smoke tests
   - `icp.yaml`, `version.txt`, `requirements.txt`
3. Confirm the wasm in the zip matches what the release page advertises:
   ```bash
   shasum -a 256 build/llama_cpp.wasm   # must equal the sha256 in the release title/body
   ```
4. Test the zip in CI: run the `release-test` workflow with the tag. It checks the hashes,
   deploys the wasm of the zip to a local network, uploads Qwen3-0.6B and runs
   `test/test_qwen3.py`, and replays the funnAI conversations of `test/test_ic0502_repro.py`
   on Qwen2.5-0.5B:
   ```bash
   gh workflow run release-test.yml --repo onicai/llama_cpp_canister -f tag=v<version>
   ```
   Add `-f replay_cycles=50` while `LLAMA_CPP_COMMIT` in the tag's `version_fork.env`
   (`git show v<version>:version_fork.env`) differs from the one at the last full release (not an
   rc) before that tag: every candidate on a new llama.cpp, and its final release.
5. Optionally deploy and run smoke tests on your own machine. Since icpp-pro 6.0.0 pytest must be
   told which icp identity to run as, and it has to be the identity that
   deployed the canister (most endpoints are controller-only):
   ```bash
   # once, if you do not have them yet
   icp identity new llama-cpp-testing --storage plaintext
   icp identity new llama-cpp-other-user --storage plaintext  # non-controller, for test_files.py

   icp network start -d
   icp deploy -e local -y --identity llama-cpp-testing
   pytest -vv --network local --identity llama-cpp-testing test/
   ```

## Security vulnerabilities

A flaw in a **released** version that lets someone do what they should not gets
a GitHub security advisory and a CVE, however it was found: by a review, a scan,
a test, a user or a report through [SECURITY.md](SECURITY.md). A flaw that was
never in a release, hardening without a real attack, and what SECURITY.md leaves
out get none.

Until the advisory is published, the flaw stays private: no pull request, commit
message, branch name, issue, release note or public comment says what it is or
how to use it. Where a pull request lists what its reviews found, leave it out
and record it in the draft advisory. If it becomes public anyway, for instance
in a bot's comment, release the fix and publish the advisory at once.

An AI agent asks the maintainer before each CVE request, each report to another
project, the first public push of a fix, and each publication of an advisory.

1. **Confirm it.** Reproduce it on your own machine, not in public CI, and find
   the first released version that has it. A published CVE cannot be taken back,
   only marked as rejected.
2. **Draft the advisory** under Security > Advisories > New draft security
   advisory. Fill in the affected versions, the severity (CVSS), the impact and
   a workaround if there is one. For a flaw in our own code, our changes to
   llama.cpp included, click "Request CVE": the draft stays private, and GitHub
   usually answers within 72 hours. Do not hold the fix or its release for the
   answer. For a flaw in another project, such as icpp-pro or icpp-candid,
   report it there in private; that project requests the CVE, and our advisory
   gives its number. Agree with it when our fix may go public; when it does not
   answer, the maintainer decides that, and who requests the CVE. When it has no
   private channel, do not open a public issue: the maintainer contacts its
   owner directly, and decides the same. For a flaw in llama.cpp itself, read
   its
   [SECURITY.md](https://github.com/ggml-org/llama.cpp/blob/master/SECURITY.md)
   first: in December 2026 its private reporting was off and it took fixes only
   as public pull requests. Then have our fixed release ready before the fix
   goes there in public, and let the maintainer decide who requests the CVE.
3. **Fix it in private**, with a regression test: in local clones, or in the
   temporary private fork that the advisory offers. CI does not run there, so
   the fix still needs a public pull request, in neutral words. A regression
   test shows how to attack, so push nothing to a public repository, no branch,
   CI run or pull request, until the reviews are clean and the release can
   follow right after the merge. Make the fix the last change of its release:
   before you push it, merge everything else that the release ships, and finish
   the reviews and scans that can run on a local branch. The public repositories
   include `llama_cpp_onicai_fork`: push a fix there, with a neutral commit
   message, only when the pull request that pins it in `version_fork.env`
   follows right away. Before the push, the maintainer switches CodeRabbit off
   for each repository that you push to, in the repository access of its GitHub
   App, so that it does not describe the flaw. Do not use `@coderabbitai ignore`
   instead: anyone who watches the repository would see which pull request fixes
   a flaw. The pull request merges on the other reviews, and does not say that
   CodeRabbit was off or did not review it.
4. **Release it.** Follow the steps above. The release notes ask every user to
   upgrade, without saying how the flaw works.
5. **Upgrade our own deployments** to the new release.
6. **Publish the advisory** once they are upgraded. For another project's flaw,
   wait also until that project has published it or agrees, or, when it does not
   answer, until the maintainer decides. Set the fixed version first, else users
   are told of the flaw with nothing to upgrade to. Tell users to upgrade their
   canister. Then add the advisory's link and its CVE to the description of the
   GitHub release. Switch CodeRabbit on again.
