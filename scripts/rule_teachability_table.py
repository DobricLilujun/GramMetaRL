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


# Closed-class forms that are ALSO ordinary French or English words. A capability marker must be
# Luxembourgish-specific, otherwise the floor measures "the hypothesis contains words" and can be
# earned by code-switching into the source language.
_GERMAN_HOMOGRAPH = frozenset(
    {"am", "an", "aus", "bei", "den", "dem", "der", "des", "die", "das", "ein", "eine",
     "im", "mit", "von", "zu", "zur", "vor", "als", "auch", "nur", "so", "wer", "was",
     "wie", "wann", "weil", "dass", "ob", "kein", "keine", "alle", "aller", "man", "mit",
     "nach", "aus", "auf", "vor", "bei", "um", "im", "ein", "eine", "kein", "keine"}
)
_FOREIGN_HOMOGRAPH = frozenset(
    {
        "a", "an", "as", "at", "be", "but", "by", "ce", "cette", "de", "des", "do", "does",
        "du", "has", "have", "he", "her", "his", "i", "if", "in", "is", "it", "la", "le",
        "leur", "les", "me", "mir", "more", "most", "my", "ne", "no", "non", "not", "of", "on",
        "or", "our", "pas", "pour", "que", "qui", "she", "so", "son", "sur", "than", "that",
        "the", "they", "to", "un", "une", "was", "we", "you", "your", "dans", "par", "sans",
        "sax", "up", "et",
    }
)


def capability_markers() -> frozenset:
    out: set[str] = set()
    for cls in ("DET", "POSS", "ADP", "CONJ_SUB", "NEG", "AUX", "PRON", "COMP"):  # finite auxes
        # and subject pronouns are the strongest target-language evidence a surface form gives
        table = getattr(PL, cls, None) or set()   # poslite ships DET/POSS/ADP/CONJ_SUB/NEG as module sets
        out |= {w for w in table if isinstance(w, str)}
    # Exclusions are measured, not stylistic. (1) 1-2 character forms: proclitics like "d" and
    # "d'" let a hypothesis earn the floor twice on one English noun. (2) French/English and German
    # homographs: the policies drift into those languages and the POS instrument elsewhere uses a
    # German proxy, so den/dem/der/die/das/am/aus/bei cannot certify Luxembourgish.
    return frozenset(
        w for w in out - _FOREIGN_HOMOGRAPH - _GERMAN_HOMOGRAPH if len(w) >= 3 and "'" not in w
    )


def capability_floor(hypotheses: list[str], markers: frozenset) -> float:
    """Share of hypotheses containing >=2 Luxembourgish closed-class markers.

    A policy too weak to produce Luxembourgish makes a zero violation rate meaningless: the verifier
    is abstaining on non-target text, not certifying grammar. Every zero in the teachability table
    must be read next to this number.
    """
    if not hypotheses or not markers:
        return 0.0
    hits = 0
    for h in hypotheses:
        toks = h.lower().replace("\u2019", "'").replace(",", " ").replace(".", " ").split()
        if sum(1 for t in toks if t in markers) >= 2:
            hits += 1
    return round(hits / len(hypotheses), 4)


def usable_rows(path: Path) -> list[dict]:
    """Rows of one rollout log, or [] if the file is not safe to read.

    A log whose final line is not newline-terminated is being written by another process right now;
    reading it would silently score a partial corpus.
    """
    text = path.read_text("utf-8")
    if text and not text.endswith("\n"):
        return []
    return [json.loads(l) for l in text.splitlines() if l.strip()]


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
    markers = capability_markers()
    log_cap: dict[str, float] = {}
    by_stratum: dict[str, list[str]] = collections.defaultdict(list)
    for path in logs:
        st = stratum_of(path)
        by_stratum[st].append(Path(path).name)
        rows = usable_rows(Path(path))
        if not rows:
            print(f"skipped (partial or empty, likely still being written): {path}")
        per_prompt: dict[str, list[dict]] = collections.defaultdict(list)
        for r in rows:
            per_prompt[r["prompt_id"]].append(r)
        hyp_all = [r["hyp"] for r in rows]
        log_cap[Path(path).name] = capability_floor(hyp_all, markers)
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
        # Two different tests, two different units, and they DISAGREE: the Wilson test is per CHECK
        # (a policy rate whose lower bound clears the reference point estimate), the Fisher test is at
        # PROMPT level (rollouts of one prompt are not independent, the conservative unit we chose).
        # A single label calling a rule TEACHABLE while its prompt-level p is 1.0 reads as a
        # significance claim it never earned, so the two cases get different verdicts.
        if gap > 0.05 and p_val < 0.05:
            verdict = "TEACHABLE (policy errs more; prompt-level p<0.05)"
        elif gap > 0.05 and ci[0] > rr:
            verdict = ("policy-favoured (per-check Wilson lower bound clears the reference rate; "
                       "prompt-level test not significant)")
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
                "capability_floor_rate": log_cap.get(Path(path).name, 0.0),
                "capability_limited": log_cap.get(Path(path).name, 0.0) < 0.5,
                "policy": hyp_log.get((card.id, "hyp", Path(path).name), [0, 0]),
                "reference": hyp_log.get((card.id, "ref", Path(path).name), [0, 0]),
            }
        return counts

    out = {"logs": logs, "n_logs": len(logs), "logs_by_stratum": dict(by_stratum),
           "lexicon": PL.LOADED_LEXICON, "capability_markers": sorted(markers),
           "capability_floor_definition":
               "share of hypotheses with >=2 Luxembourgish closed-class markers "
               "(DET/POSS/ADP/CONJ_SUB/NEG minus French-English homographs); "
               "capability_limited means rate < 0.5, i.e. the corpus cannot ground any zero rate",
           "capability_floor_by_log": log_cap,
           "rules": {}}
    print(f"corpora={len(logs)}  strata={strata}  lexicon={PL.LOADED_LEXICON}")
    print(f"capability markers n={len(markers)}  (e.g. {', '.join(sorted(markers)[:10])})")
    print("capability floor per corpus (a rate < 0.5 means this corpus cannot ground a zero rate):")
    for path in logs:
        rate = log_cap.get(Path(path).name, 0.0)
        flag = "LIMITED" if rate < 0.5 else "ok"
        print(f"  {rate:5.3f} {flag:8} {Path(path).name}")
    print()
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
    favoured = cls(lambda x: x.startswith("policy-favoured"))
    anti = cls(lambda x: "ANTI-PROFESSIONAL" in x)
    none_ = cls(lambda x: x.startswith(("no differential", "verifier-only")))
    out["summary"] = {"teachable": teach, "policy_favoured_not_significant": favoured,
                      "anti_professional": anti,
                      "no_differential_or_verifier_only": none_,
                      "rules_measured": len(out["rules"]),
                      "note": "headline = card_independent corpora only; 'teachable' requires the "
                              "prompt-level test, 'policy-favoured' is a per-check CI statement only "
                              "and must not be quoted as significance"}
    print(f"HEADLINE summary (card-independent prompts): prompt-level-significant TEACHABLE "
          f"{len(teach)} {teach} | policy-favoured but NOT significant {len(favoured)} {favoured} | "
          f"anti-professional {len(anti)} {anti} | nothing-to-teach {len(none_)} {none_} "
          f"of {len(out['rules'])} usable rules")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
