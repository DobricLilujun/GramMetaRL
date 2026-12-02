#!/usr/bin/env python3
"""Which rules can teach ANYTHING to this policy? The one table the reward question needs.

A rule contributes a training gradient only if the policy commits the error the rule detects more
often than the professional reference does. Every other profile is dead weight in the reward:

  no differential        neither side commits it        -> verifier-only rule, zero gradient
  anti-professional      the reference errs MORE        -> a gradient toward error
  weak differential      direction right, not separated -> unproven

Two prompt-selection regimes are reported SEPARATELY and never pooled into the headline: cue-targeted
corpora choose prompts a named rule can decide (which inflates that rule's rates on both sides),
card-independent corpora do not. The gap is a within-prompt comparison either way, but its magnitude
depends on the sampling, and only the card-independent number is a population claim.

Counts are per hypothesis; Fisher tests are computed on PROMPT-level indicators because several
rollouts of one prompt are not independent. Zero model calls.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grammetarl import poslite as PL  # noqa: E402
from grammetarl.cards import load_cards  # noqa: E402
from grammetarl.validator import TranslationVerifier  # noqa: E402


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided p for [[a,b],[c,d]] by the probability-of-the-table method (the same
    definition scipy uses). Row = side, column = prompt contains >=1 violation."""
    n = a + b + c + d
    r1, r2, c1 = a + b, c + d, a + c
    if n == 0 or c1 > n:
        return 1.0
    lo, hi = max(0, c1 - r2), min(r1, c1)

    def pr(x: int) -> float:
        return (math.comb(r1, x) * math.comb(r2, c1 - x)) / math.comb(n, c1)

    p_obs = pr(a)
    return min(1.0, sum(pr(x) for x in range(lo, hi + 1) if pr(x) <= p_obs * (1 + 1e-9)))


def stratum_of(path: str) -> str:
    name = Path(path).name
    if any(k in name for k in ("strat", "cue6", "shortlist")):
        return "cue_targeted"
    return "card_independent"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logs", default="artifacts/p1/rollouts_*.jsonl")
    ap.add_argument("--cards", default="data/rules/mbg_cards_condv4.jsonl")
    ap.add_argument("--quality", default="artifacts/audit/rule_quality_poslite_merged.json")
    ap.add_argument("--rule-ids", default="", help="override: comma list (default: all usable rules)")
    ap.add_argument("--out", default="artifacts/audit/rule_teachability_table.json")
    args = ap.parse_args()

    cardset = load_cards(Path(args.cards))
    if args.rule_ids:
        ids = [r for r in args.rule_ids.split(",") if r.strip()]
    else:
        q = json.loads(Path(args.quality).read_text("utf-8"))
        ids = sorted(k for k, v in q.items() if isinstance(v, dict) and v.get("usable"))
    cards = [c for c in cardset if c.id in ids]
    if not cards:
        raise SystemExit(f"no usable cards found among {ids}")
    v = TranslationVerifier()

    # key: (rule, side, stratum) -> prompt -> [violations, governed]
    prompts: dict[tuple[str, str, str], dict[str, list[int]]] = collections.defaultdict(dict)
    hyps: dict[tuple[str, str, str], list[int]] = collections.defaultdict(lambda: [0, 0])
    hyp_log: dict[tuple[str, str, str], list[int]] = collections.defaultdict(lambda: [0, 0])

    logs = sorted(glob.glob(args.logs))
    by_stratum: dict[str, list[str]] = collections.defaultdict(list)
    for path in logs:
        st = stratum_of(path)
        by_stratum[st].append(Path(path).name)
        rows = [json.loads(l) for l in Path(path).read_text("utf-8").splitlines() if l.strip()]
        per_prompt: dict[str, list[dict]] = collections.defaultdict(list)
        for r in rows:
            per_prompt[r["prompt_id"]].append(r)
        for pid, rs in per_prompt.items():
            src = rs[0]["src"]
            for r in rs:
                for card in cards:
                    res = v.verify(src, r["hyp"], [card]).results[0]
                    if res.applicability != "applicable" or any(
                            "instrument blind" in m for m in res.messages):
                        continue
                    cell = prompts[(card.id, "hyp", st)].setdefault(pid, [0, 0])
                    cell[1] += 1
                    hyps[(card.id, "hyp", st)][1] += 1
                    hyp_log[(card.id, "hyp", Path(path).name)][1] += 1
                    if res.verdict == "violated":
                        cell[0] += 1
                        hyps[(card.id, "hyp", st)][0] += 1
                        hyp_log[(card.id, "hyp", Path(path).name)][0] += 1
            ref = rs[0].get("tgt_ref")
            if not ref:
                continue
            for card in cards:
                res = v.verify(src, ref, [card]).results[0]
                if res.applicability != "applicable" or any(
                        "instrument blind" in m for m in res.messages):
                    continue
                cell = prompts[(card.id, "ref", st)].setdefault(pid, [0, 0])
                cell[1] += 1
                hyps[(card.id, "ref", st)][1] += 1
                hyp_log[(card.id, "ref", Path(path).name)][1] += 1
                if res.verdict == "violated":
                    cell[0] += 1
                    hyps[(card.id, "ref", st)][0] += 1
                    hyp_log[(card.id, "ref", Path(path).name)][0] += 1

    strata = sorted({k[2] for k in hyps}) or ["card_independent"]

    def row(card, zs):
        hv = sum(hyps[(card.id, "hyp", z)][0] for z in zs)
        hn = sum(hyps[(card.id, "hyp", z)][1] for z in zs)
        rv = sum(hyps[(card.id, "ref", z)][0] for z in zs)
        rn = sum(hyps[(card.id, "ref", z)][1] for z in zs)
        ph = {p for z in zs for p, c in prompts[(card.id, "hyp", z)].items() if c[0] > 0}
        pr_ = {p for z in zs for p, c in prompts[(card.id, "ref", z)].items() if c[0] > 0}
        allp = ({p for z in zs for p in prompts[(card.id, "hyp", z)]}
                | {p for z in zs for p in prompts[(card.id, "ref", z)]})
        p_val = fisher_two_sided(len(ph), len(allp) - len(ph), len(pr_), len(allp) - len(pr_))
        hr, rr = hv / max(1, hn), rv / max(1, rn)
        gap, ci = hr - rr, wilson(hv, hn)
        if gap > 0.05 and (p_val < 0.05 or ci[0] > rr):
            verdict = "TEACHABLE (policy errs more; CI-separated or p<0.05)"
        elif gap > 0.02:
            verdict = "weak differential (direction not established)"
        elif gap < -0.05 and p_val < 0.05:
            verdict = "ANTI-PROFESSIONAL (reference errs more)"
        elif gap < -0.02:
            verdict = "weak anti-differential"
        elif hn and rn and hr < 0.01 and rr < 0.01:
            verdict = "verifier-only (nobody commits the error)"
        else:
            verdict = "no differential (nothing to teach)"
        return {"policy": {"violated": hv, "governed": hn, "rate": round(hr, 4), "ci95": ci},
                "reference": {"violated": rv, "governed": rn, "rate": round(rr, 4),
                              "ci95": wilson(rv, rn)},
                "gap": round(gap, 4), "fisher_p_prompt_level": round(p_val, 4),
                "prompts_with_violation": {"policy": len(ph), "reference": len(pr_),
                                           "total": len(allp)},
                "verdict": verdict}

    def show(card, r, label):
        print(f"{card.id:30} {label:17} "
              f"{r['policy']['violated']:5d}/{r['policy']['governed']:<5d}"
              f"={r['policy']['rate']:.3f}  "
              f"{r['reference']['violated']:4d}/{r['reference']['governed']:<5d}"
              f"={r['reference']['rate']:.3f}  {r['gap']:+7.3f} "
              f"{r['fisher_p_prompt_level']:6.3f}  {r['verdict']}")

    def per_log_rule_counts(card):
        """Governed/violated counts PER LOG. The pooled card-independent number is often the sum of
        tiny per-log samples (measured: one rule fires on 3 hypotheses per 80-prompt corpus), and a
        gap built from n=3 per stack establishes nothing - G34's lesson in a new costume."""
        counts = {}
        for path in logs:
            st = stratum_of(path)
            _ = st  # stratum kept for provenance only
            counts[Path(path).name] = {
                "stratum": st,
                "policy": hyp_log.get((card.id, "hyp", Path(path).name), [0, 0]),
                "reference": hyp_log.get((card.id, "ref", Path(path).name), [0, 0]),
            }
        return counts

    out = {"logs": logs, "n_logs": len(logs), "logs_by_stratum": dict(by_stratum),
           "lexicon": PL.LOADED_LEXICON, "rules": {}}
    print(f"corpora={len(logs)}  strata={strata}  lexicon={PL.LOADED_LEXICON}")
    print(f"{'rule':30} {'stratum':17} {'policy viol':>17} {'ref viol':>16} {'gap':>7} {'p':>6}  verdict")
    for card in cards:
        rec = {"per_stratum": {}, "combined": row(card, strata)}
        for z in strata:
            rec["per_stratum"][z] = row(card, [z])
            show(card, rec["per_stratum"][z], z)
        rec["headline"] = rec["per_stratum"].get("card_independent", rec["combined"])
        rec["per_log"] = per_log_rule_counts(card)
        show(card, rec["headline"], "HEADLINE")
        out["rules"][card.id] = rec
        print()

    def cls(pred):
        return [k for k, v in out["rules"].items() if pred(v["headline"]["verdict"])]

    teach = cls(lambda x: x.startswith("TEACHABLE"))
    anti = cls(lambda x: "ANTI-PROFESSIONAL" in x)
    none_ = cls(lambda x: x.startswith(("no differential", "verifier-only")))
    out["summary"] = {"teachable": teach, "anti_professional": anti,
                      "no_differential_or_verifier_only": none_,
                      "rules_measured": len(out["rules"]),
                      "note": "headline = card_independent corpora only"}
    print(f"HEADLINE summary (card-independent prompts): teachable {len(teach)} "
          f"{teach} | anti-professional {len(anti)} {anti} | "
          f"nothing-to-teach {len(none_)} {none_} of {len(out['rules'])} usable rules")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
