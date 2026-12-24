#!/bin/bash
# Runs a command that runs pytest on test/test_qwen3.py, and runs it once more when
# the known local flake is the one failure: test__multi_turn_recall can trap with
# IC0502 (heap out of bounds) on a local replica only. Anything else, a wrong answer
# of that test included, fails at once.
#
# Usage: bash scripts/retry_ic0502_flake.sh <command> [args...]
set -uo pipefail

log=$(mktemp)
trap 'rm -f "$log"' EXIT

"$@" 2>&1 | tee "$log"
status=${PIPESTATUS[0]}
[ "$status" -eq 0 ] && exit 0

failed=$(grep -E '^(FAILED|ERROR) ' "$log" || true)
if [ "$(grep -c . <<< "$failed")" = 1 ] && grep -q '::test__multi_turn_recall' <<< "$failed" && grep -qE 'IC0502|heap out of bounds' "$log"; then
  echo "::warning::only test__multi_turn_recall failed, with IC0502, a known local flake: running the tests again"
  "$@"
else
  exit "$status"
fi
