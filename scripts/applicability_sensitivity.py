#!/usr/bin/env python3
"""Applicability sensitivity - the axis the certification matrix does not have.

Three axes exist for a rule: agreement with professionals, discrimination under a target-side
perturbation, non-tautology. For SOURCE-conditional rules the middle axis is worthless: corrupting a
single-token target cue flips the check by construction, so screening reports discrimination 1.00 even
for rules whose agreement is 0.06 (measured, section 14.6). Those rules effectively have two axes.

The axis that actually tests a source-conditional rule is the other side of the conditional: break the
SOURCE cue and the rule must abstain. A rule that still returns satisfied/violated when the English side
never exhibited the phenomenon is not conditional at all - it is a constant, and a constant that can
penalise is a false-penalty generator. This script measures that, using the production verifier, on real
professional pairs, and reports it per rule next to the existing axes.

Nothing is generated: the source cue is removed or replaced by a same-length unrelated word, the target
is the professional reference and is left EXACTLY as published, so a failure is the rule's behaviour, not
a synthetic artifact.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

from grammetarl.cards import load_cards
from grammetarl.validator import TranslationVerifier

CUE_STOP = {"the", "a", "an", "of", "to", "in", "and", "is", "are", "was", "that", "this", "for", "on"}


def cue_spans(source: str, pattern: str) -> list[tuple[int, int]]:
    try:
        return [(m.start(), m.end()) for m in re.finditer(pattern, source)]
    except re.error:
        return []


def corrupt_source(source: str, spans: list[tuple[int, int]], filler: str) -> str | None:
    """Delete the cue (or replace it with a neutral token). Returns None when nothing could be removed.

    The replacement token is the same rule of thumb used for the target-side perturbation: the sentence
    must stay a sentence, and only the phenomenon-bearing cue changes.
    """
    if not spans:
        return None
    out, last = [], 0
    for s, e in spans:
        out.append(source[last:s])
        out.append(filler)
        last = e
    out.append(source[last:])
    broken = "".join(out)
    broken = re.sub(r"\s{2,}", " ", broken).strip()
    return broken if broken and broken != source else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cards", default="data/rules/mbg_cards_condv4_reward.jsonl")
    ap.add_argument("--pairs", default="data/external/pairs_en_lb.jsonl")
    ap.add_argument("--source-filter", default="techgov_lu_en")
    ap.add_argument("--rows", type=int, default=2500)
    ap.add_argument("--filler", default="something")
    ap.add_argument("--min-rows", type=int, default=30)
    ap.add_argument("--min-abstain", type=float, default=0.9,
                    help="a source-conditional rule must abstain on at least this share of "
                         "cue-destroyed sources")
    ap.add_argument("--out", default="artifacts/audit/applicability_sensitivity.json")
    args = ap.parse_args()

    pool = []
    for line in Path(args.pairs).read_text("utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("source") == args.source_filter and r.get("tgt_ref", "").strip():
            pool.append(r)
    if args.rows and len(pool) > args.rows:
        stride = round(len(pool) / args.rows) or 1
        pool = pool[::stride]

    cards = load_cards(args.cards)
    cond = [c for c in cards
            if any(k.source_pattern for k in (c.output_constraints or [])
                   if k.kind in ("source_conditional", "pos_conditional"))]
    print(f"cards={len(cards)} source-conditional={len(cond)} rows={len(pool)}")

    v = TranslationVerifier()
    rows = []
    for c in cond:
        pats = [k.source_pattern for k in (c.output_constraints or []) if getattr(k, "source_pattern", None)]
        n_cue = n_abstain = n_verdict = 0
        examples_bad: list[dict] = []
        for r in pool:
            src, tgt = r["src"], r["tgt_ref"]
            spans: list[tuple[int, int]] = []
            for p in pats:
                sp = cue_spans(src, p)
                if sp:
                    spans = sp
                    break
            if not spans:
                continue
            n_cue += 1
            broken = corrupt_source(src, spans, args.filler)
            if broken is None:
                continue
            res = v.verify(broken, tgt, [c]).results[0]
            if res.verdict in ("not_applicable", "unknown"):
                n_abstain += 1
            else:
                n_verdict += 1
                if len(examples_bad) < 3:
                    examples_bad.append({"src": src[:90], "broken": broken[:90],
                                         "verdict": res.verdict, "msg": (res.messages or [""])[0][:90]})
        rate = n_abstain / n_cue if n_cue else None
        rows.append({"card": c.id, "cue_present_rows": n_cue, "abstained": n_abstain,
                     "still_returned_a_verdict": n_verdict,
                     "abstain_rate": (round(rate, 4) if rate is not None else None),
                     "measurable": n_cue >= args.min_rows,
                     "verdict": ("not_measured" if rate is None or n_cue < args.min_rows
                                 else "sensitive" if rate >= args.min_abstain
                                 else "NOT_conditional"),
                     "examples_that_failed": examples_bad})
        print(f"  {c.id:22s} cue-rows {n_cue:4d} abstain {n_abstain:4d} "
              f"rate={('%.3f' % rate) if rate is not None else 'n/a'} "
              f"{rows[-1]['verdict']}")

    measured = [r for r in rows if r["measurable"]]
    bad = [r for r in measured if r["verdict"] != "sensitive"]
    out = {"protocol": {"cards": args.cards, "rows": len(pool), "filler": args.filler,
                        "min_rows": args.min_rows, "min_abstain": args.min_abstain,
                        "ruler": "production verifier, professional target left exactly as published"},
           "cards_total": len(cards), "source_conditional_cards": len(cond),
           "measurable": len(measured), "sensitive": len(measured) - len(bad),
           "not_conditional": sorted(r["card"] for r in bad),
           "not_measurable": sorted(r["card"] for r in rows if not r["measurable"]),
           "rows": rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), "utf-8")
    print(f"\nmeasurable {len(measured)}/{len(cond)}; sensitive "
          f"{len(measured) - len(bad)}; NOT conditional {len(bad)} {[r['card'] for r in bad][:5]}")
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
