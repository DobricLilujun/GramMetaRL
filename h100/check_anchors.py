#!/usr/bin/env python3
"""Refuse to synthesize programs against an uncalibrated oracle. Exit non-zero if the anchors fail.

This is the check that would have prevented the retracted closure (evidence sections 35 and 36): the
oracle's near-constant ceiling was set by intuition and rejected a certified rule for being frequent.
Running it costs seconds and protects hours of GPU time, so the run script treats a failure as fatal.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
path = os.path.join(ROOT, "artifacts", "audit", "oracle_axis_calibration.json")
if not os.path.exists(path):
    print("FATAL: oracle_axis_calibration.json missing - run scripts/oracle_axis_calibration.py first")
    raise SystemExit(1)
d = json.load(open(path))
bad = []
for ceil in ("0.15", "0.2", "0.3"):
    e = d.get("sweep", {}).get(ceil)
    if not e or not e.get("anchors", {}).get("consistent"):
        bad.append(ceil)
if bad:
    print(f"FATAL: ceilings {bad} are not consistent with both anchors; do not run")
    raise SystemExit(1)
e = d["sweep"]["0.2"]
print(f"  anchors hold at 0.15/0.20/0.30; default 0.20 admits {e['programs_admitted']} programs, "
      f"spread {e['nonzero_spread_rate_binary']:.1%} [{e['nonzero_spread_rate_binary_ci95'][0]:.1%}-"
      f"{e['nonzero_spread_rate_binary_ci95'][1]:.1%}]")
print("  must-pass witness LB_9789dfb15623 admitted; must-fail witness LB_d121073f582e rejected")
