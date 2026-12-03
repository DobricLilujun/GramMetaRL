#!/usr/bin/env python3
"""Replication check between two `p1_signal_by_rule.py` artifacts measured on the SAME prompt set.

Two serving stacks of the same 12B family (Ollama GGUF gemma3:12b over HTTP vs Hugging Face
gemma-3-12b-it 4-bit in-process) produced 240 rollouts each on an identical 80-prompt set. Applicability
was bit-identical (the source decides it), while per-rule violation gaps moved by up to 0.33 - the same
order as the effects being interpreted. This script makes that comparison explicit so no per-rule gap is
quoted without its cross-instance spread.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def rules(sig: dict) -> dict[str, dict]:
    return {r["rule_id"]: r for r in sig.get("per_rule", [])}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", required=True, help="first signal_condv3*.json")
    ap.add_argument("--b", required=True, help="second signal_condv3*.json")
    ap.add_argument("--labels", default="A,B", help="labels for the two stacks")
    ap.add_argument("--out", required=True)
    ap.add_argument("--coverage-tol", type=float, default=0.05,
                    help="max accepted |difference| in verifier coverage and advantage spread")
    args = ap.parse_args()

    la, lb = (x.strip() for x in args.labels.split(",", 1))
    A = json.loads(Path(args.a).read_text(encoding="utf-8"))
    B = json.loads(Path(args.b).read_text(encoding="utf-8"))

    def cov(s: dict) -> float:
        return float((s.get("verifier_coverage") or {}).get("coverage_rate") or 0.0)

    def spread(s: dict) -> float:
        return float(s.get("nonzero_spread_rate") or 0.0)

    fa, fb = A.get("prompt_fingerprint"), B.get("prompt_fingerprint")
    if fa and fb and fa != fb:
        raise SystemExit(
            f"prompt sets differ ({fa} vs {fb}): these two signal artifacts are NOT comparable, and "
            f"comparing per-rule numbers across different prompt sets is how a rule-set change gets "
            f"misread as a policy change. Re-run with the same --breadth/--cue-specs selection.")
    if not (fa and fb):
        print("[warn] at least one artifact predates prompt_fingerprint: prompt identity is UNVERIFIED, "
              "so gap differences below may be prompt-set differences")

    ra, rb = rules(A), rules(B)
    rows = []
    for rid in sorted(set(ra) & set(rb)):
        a, b = ra[rid], rb[rid]
        rows.append({
            "rule_id": rid,
            "decided_a": a["policy_decided"], "decided_b": b["policy_decided"],
            "ref_decided_a": a["ref_decided"], "ref_decided_b": b["ref_decided"],
            "policy_violated_a": a["policy_violated_rate"], "policy_violated_b": b["policy_violated_rate"],
            "gap_a": a["gap"], "gap_b": b["gap"],
            "gap_delta": (a["gap"] or 0.0) - (b["gap"] or 0.0),
            # zero in both stacks is agreement (the rule separates nothing anywhere), not a disagreement
            "gap_sign_agrees": ((a["gap"] or 0.0) == 0.0 == (b["gap"] or 0.0)
                                or (a["gap"] or 0.0) * (b["gap"] or 0.0) > 0),
            "spread_groups_a": a["creates_group_spread"], "spread_groups_b": b["creates_group_spread"],
        })
    applicable_identical = all(r["decided_a"] == r["decided_b"] and r["ref_decided_a"] == r["ref_decided_b"]
                               for r in rows)
    out = {
        "a": {"path": args.a, "label": la, "groups": A.get("groups"),
              "verifier_coverage": cov(A), "nonzero_spread_rate": spread(A),
              "alignment": A.get("alignment"), "policy_stack": A.get("policy_stack")},
        "b": {"path": args.b, "label": lb, "groups": B.get("groups"),
              "verifier_coverage": cov(B), "nonzero_spread_rate": spread(B),
              "alignment": B.get("alignment"), "policy_stack": B.get("policy_stack")},
        "prompt_fingerprint_a": fa, "prompt_fingerprint_b": fb,
        "prompts_identical": bool(fa and fb and fa == fb),
        "coverage_delta": cov(A) - cov(B),
        "spread_delta": spread(A) - spread(B),
        "applicability_identical_per_rule": applicable_identical,
        "per_rule": rows,
        "max_abs_gap_delta": max((abs(r["gap_delta"]) for r in rows), default=0.0),
        "gap_sign_agreement": sum(1 for r in rows if r["gap_sign_agrees"]),
        "n_rules": len(rows),
        "asymmetry": {
            "positive_gap_rules_replicating": sum(1 for r in rows if (r["gap_a"] or 0) > 0
                                                  and (r["gap_b"] or 0) > 0),
            "positive_gap_rules_total": sum(1 for r in rows if (r["gap_a"] or 0) > 0
                                            or (r["gap_b"] or 0) > 0),
            "negative_gap_rules_replicating": sum(1 for r in rows if (r["gap_a"] or 0) < 0
                                                  and (r["gap_b"] or 0) < 0),
            "negative_gap_rules_total": sum(1 for r in rows if (r["gap_a"] or 0) < 0
                                            or (r["gap_b"] or 0) < 0),
        },
        "reading": ("Applicability (how often a rule decides) is a property of the SOURCE sentence and "
                    "reproduces exactly across stacks; the policy's violation rate - and therefore the "
                    "per-rule gap that is supposed to say 'this rule can teach' - moves by up to "
                    f"{max((abs(r['gap_delta']) for r in rows), default=0.0):.3f} between two renderings "
                    "of the same model family on the same prompts. The reliability is ASYMMETRIC: the "
                    "anti-professional verdict (negative gap) replicates because it is mostly a property "
                    "of the rule against the professional references, while a positive gap comes from a "
                    "few instance-specific deviations at n=3-54 decided rollouts and does not. Never "
                    "rank rules by a single-instance gap; quote gaps with n decided."),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1, ensure_ascii=False)

    print(f"{la} vs {lb}: coverage {cov(A):.3f} vs {cov(B):.3f} (delta {cov(A)-cov(B):+.3f}); "
          f"spread {spread(A):.3f} vs {spread(B):.3f}; applicability per rule identical: "
          f"{applicable_identical}")
    print(f"{'rule':24s} {'dec A/B':>9} {'gap ' + la:>9} {'gap ' + lb:>9} {'delta':>7} sign?")
    for r in rows:
        print(f"{r['rule_id']:24s} {str(r['decided_a'])+'/'+str(r['decided_b']):>9} "
              f"{r['gap_a']:>9.3f} {r['gap_b']:>9.3f} {r['gap_delta']:>+7.3f} "
              f"{'yes' if r['gap_sign_agrees'] else 'NO'}")
    print(f"max |gap delta| = {out['max_abs_gap_delta']:.3f}; "
          f"sign agreement {out['gap_sign_agreement']}/{out['n_rules']} -> {args.out}")
    if abs(cov(A) - cov(B)) > args.coverage_tol:
        print(f"[warn] verifier coverage differs by more than {args.coverage_tol}: the two corpora are "
              f"not comparable on the applicability axis")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
