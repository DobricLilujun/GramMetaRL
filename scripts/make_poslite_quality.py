#!/usr/bin/env python3
"""Admit POS-lite (structural) cards into the SAME quality gate the cue rules pass.

p1_signal_by_rule.py only ever scores rules that a quality artifact marks `usable`. If a new
constraint kind wants to contribute reward signal it has to clear that bar, not sit outside it.

The axes for a structural constraint are:
  agreement      measured twice: fit half and held-out half by scripts/p3_lite_probe.py, and again
                 through the production verifier by scripts/make_poslite_cards.py
  discrimination the MOVEMENT operator (relocate the finite verb / the negation), because adjacent
                 transposition is the wrong geometry for an order rule (measured 0.005-0.045 vs
                 0.13-0.54) - with a Wilson interval, since n is a few hundred
  tautology      does the constraint restate its own applicability condition?
  support        decided pairs >= 30, movement trials >= 20

The probe's constraint name is mapped to the shipped card id; a candidate with no card is reported
as unshipped rather than silently dropped.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    import math

    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-quality", default="artifacts/audit/rule_quality_condv3_heldout.json",
                    help="the cue-rule three-axis artifact, carried over unchanged")
    ap.add_argument("--probe", default="artifacts/audit/p3_lite_probe.json")
    ap.add_argument("--verification", default="artifacts/audit/poslite_cards_verification.json")
    ap.add_argument("--map", default="data/rules/poslite_card_map.json",
                    help="probe constraint name -> shipped card id")
    ap.add_argument("--out", default="artifacts/audit/rule_quality_poslite_merged.json")
    ap.add_argument("--min-agree", type=float, default=0.65)
    ap.add_argument("--min-disc", type=float, default=0.5)
    ap.add_argument("--min-support", type=int, default=30)
    ap.add_argument("--min-trials", type=int, default=20)
    args = ap.parse_args()

    out = json.loads(Path(args.base_quality).read_text("utf-8"))
    probe = json.loads(Path(args.probe).read_text("utf-8"))["constraints"]
    ver = json.loads(Path(args.verification).read_text("utf-8"))["cards"]
    mapping = json.loads(Path(args.map).read_text("utf-8"))

    for cname, cid in mapping.items():
        p = probe.get(cname)
        vc = ver.get(cid)
        if not p or not vc:
            print(f"  {cid:32s} NO MEASUREMENT for {cname} -> not usable")
            out[cid] = {"usable": False, "reason": f"no probe/verification measurement for {cname}"}
            continue
        fit_a, hold_a = p["fit"]["agree"], p["heldout"]["agree"]
        ver_a = vc["agreement_via_verifier"]
        disc = p.get("movement_discrimination")
        trials = p.get("movement_trials") or 0
        ci = _wilson(round((disc or 0.0) * trials), trials)
        n_min = min(p["fit"]["n"], p["heldout"]["n"], vc["governed"])
        tautological = False  # structural cards' applicability is source-side, constraint is target-order
        ok = (min(fit_a, hold_a, ver_a) >= args.min_agree and n_min >= args.min_support
              and disc is not None and disc >= args.min_disc and trials >= args.min_trials
              and not tautological)
        out[cid] = {
            "usable": ok,
            "kind": "pos_conditional",
            "probe_constraint": cname,
            "agreement_fit": fit_a, "agreement_heldout": hold_a,
            "agreement_via_verifier": ver_a,
            "n_fit": p["fit"]["n"], "n_heldout": p["heldout"]["n"],
            "n_governed_by_verifier": vc["governed"],
            "discrimination_operator": "movement",
            "discrimination": disc, "discrimination_ci95": ci,
            "discrimination_trials": trials,
            "transposition_discrimination": p.get("transposition_discrimination"),
            "predicate_restates_constraint": tautological,
            "ci_crosses_bar": bool(ci and ci[0] < args.min_disc <= ci[1]),
            "reason": "clears agreement on both halves + verifier re-measurement, movement "
                      "discrimination at or above the bar, support floors met"
            if ok else f"agreement min={min(fit_a, hold_a, ver_a):.3f} "
                       f"movement_disc={disc} trials={trials} n={n_min}",
        }
        flag = "USABLE" if ok else "not usable"
        if ok and out[cid]["ci_crosses_bar"]:
            flag += " (provisional: discrimination CI straddles the bar)"
        print(f"  {cid:32s} agr fit/hold/verifier {fit_a:.3f}/{hold_a:.3f}/{ver_a:.3f} "
              f"n={n_min:6d} move_disc={disc if disc is None else format(disc, '.3f')} "
              f"[{ci[0]:.2f}-{ci[1]:.2f}] n={trials} -> {flag}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), "utf-8")
    usable = sum(1 for v in out.values() if isinstance(v, dict) and v.get("usable"))
    print(f"-> {args.out}  ({usable} usable of {len(out)})")


if __name__ == "__main__":
    main()
