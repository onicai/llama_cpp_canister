---
name: llama_cpp_canister-upgrade-llama-cpp
description: Upgrade llama_cpp_canister to a newer upstream llama.cpp - rebase the fork's ICPP-PATCH commits, re-port main_.cpp, regenerate the decision references, and prove it through the gates. Use when asked to upgrade, sync or rebase llama.cpp or the llama_cpp_onicai_fork.
disable-model-invocation: false
user-invocable: true
argument-hint: <upstream-tag>
---

# Upgrade llama.cpp

`README-contributors-guide.md` is the source of truth: follow it section by section. This skill
is the checklist. The latest upgrade note (`README-000<n>-<sha>.md`) shows how the last one went.

## 1. Plan

- Agree on the upstream tag with the maintainer, and on what the upgrade is for.
- Read "The next upgrade" in the guide: the fork commits to carry over, the upstream changes to
  handle, and the check that proves each patch survived.
- For each fork commit, check whether upstream now provides it. Drop it when it does.
- List what changed upstream between the two tags in the files the fork patches, in the code
  that `src/main_.cpp` and `src/decision.cpp` were ported from, and in the paths they call.
- Show the maintainer the plan: commits kept, dropped and changed, and what an app would notice.
  Every fork commit and the replacement of the fork's `onicai` branch need their approval.

## 2. Port

- Work in the fork on a branch `onicai-<git-sha>` from the upstream tag, and cherry-pick the
  commits in the guide's order. Follow the fork's `AGENTS.md`: ASCII comments, a single-line
  message, the `Assisted-by:` trailer.
- Push that branch. Pin its head in `version_fork.env`, with the commands in that file's
  header, reading `origin/onicai-<git-sha>` where they say `origin/onicai`.
  CI and the Docker build fetch the pinned commit, so it must be on GitHub before the canister's
  branch is pushed.
- Re-port the canister side, then go through every item of "Three classes of bug that upstream
  does NOT have" in the guide, with its greps.

## 3. Prove

Go through the guide's gates in order, and do not skip to a deploy. In addition:

- `cicd-mac` and `cicd-linux` are green on the pull request.
- The replay of `test/test_ic0502_repro.py` passes on Qwen2.5-0.5B with a soak of
  `IC0502_REPRO_CYCLES=50` or more: a dangling pointer can take tens of cycles to trap.
  `cicd-linux` skips the replay, and `make test-llm-wasm` runs only 5 cycles unless you set the
  variable.
- The decision references are regenerated from the new fork commit, as the guide says. A changed
  exact-token baseline is explained, not just replaced.
- The test completeness review of the guide has no open NONE.

## 4. Document

- A new `README-<NNNN>-<sha>.md`, stating only what was verified.
- "The next upgrade" in the guide, rewritten for the new base: the new commit table and checks.

## 5. Review and merge

As steps 11 and 12 of the `new-feature-development` skill. After the merge, and with the
maintainer's approval, replace the fork's `onicai` branch as "Branch management" in the guide
says, but push the old one as `onicai-<git-sha-old>` before you force-push `onicai`. Then check that
both commits are on a pushed branch, else GitHub can delete them and no release that pins them could
be rebuilt:

```bash
git -C src/llama_cpp_onicai_fork fetch --prune origin
git -C src/llama_cpp_onicai_fork branch -r --list 'origin/*' --contains <FORK_COMMIT of the previous release tag>
git -C src/llama_cpp_onicai_fork branch -r --list 'origin/*' --contains <FORK_COMMIT of main>
```

Empty output means that the commit is on no pushed branch.

The first release with the new llama.cpp is a candidate (`rc`), made with the
`llama_cpp_canister-release` skill. Say so in your report.
