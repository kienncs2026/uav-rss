#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
echo "Lean environment:"
lean --version
lake update
lake exe cache get Mathlib.Data.Real.Basic Mathlib.Data.Real.Archimedean \
  Mathlib.Algebra.Order.Floor.Ring Mathlib.Algebra.BigOperators.Ring.Finset \
  Mathlib.Tactic.Linarith Mathlib.Tactic.Ring Mathlib.Tactic.NormNum \
  Mathlib.Tactic.Positivity Mathlib.Tactic.FieldSimp
lake env lean UavRss.lean 2>&1 | tee algebra_check.log
lean Certificate.lean 2>&1 | tee certificate_check.log
if grep -E 'sorryAx|error:' algebra_check.log certificate_check.log; then
  echo 'FAIL: unproved declaration or Lean error'
  exit 1
fi
echo 'PASS: Lean algebra and exact rational checks; see scope in README.'
