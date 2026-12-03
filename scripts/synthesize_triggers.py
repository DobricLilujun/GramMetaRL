#!/usr/bin/env python3
"""Synthesize + admit applicability predicates without any language model.

Complements scripts/compile_triggers.py (LLM-compiled predicates, blocked on a model this cluster
cannot reach). Here candidates are mined from each card's own examples and admitted only if they
(a) fire on every one of those examples, (b) fail to fire on <=5% of targets labeled with other
rules, and (c) are neither dead nor universal in the finite model.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grammetarl.formal.card_analysis import build_alphabet
from grammetarl.formal.predicate_synthesis import candidates_for, negative_targets
from grammetarl.schema import MBGCard, TriggerCondition


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="data/rules/mbg_cards.jsonl")
    ap.add_argument("--pairs", default="data/external/pairs_en_lb.jsonl")
    ap.add_argument("--tagged", default="data/processed/tagged_cc0.jsonl")
    ap.add_argument("--out", default="data/rules/mbg_cards_synthesized_app.jsonl")
    ap.add_argument("--report", default="artifacts/triggers/synthesis_report.json")
    ap.add_argument("--negatives", type=int, default=400)
    args = ap.parse_args()

    cards = [MBGCard.model_validate_json(l) for l in Path(args.cards).open("r", encoding="utf-8") if l.strip()]
    alpha = build_alphabet([Path(p) for p in (args.pairs, args.tagged) if Path(p).exists()], max_chars=90)
    pool = []
    for pth in (args.tagged, args.pairs):
        p = Path(pth)
        if p.exists():
            with p.open("r", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if i >= 6000:
                        break
                    if line.strip():
                        pool.append(json.loads(line))

    stats = collections.Counter()
    reasons: collections.Counter[str] = collections.Counter()
    out_cards = []
    for card in cards:
        negs = negative_targets({card.id}, pool, cap=args.negatives)
        cands = candidates_for(card, negs, alpha)
        accepted = [c for c in cands if c.accepted]
        stats["candidates"] += len(cands)
        stats["accepted"] += len(accepted)
        for c in cands:
            if not c.accepted:
                reasons[c.reason.split(":")[0]] += 1
        preds = list(card.applicability)
        for c in accepted[:2]:  # keep the two strongest; more would just restate the same test
            preds.append(TriggerCondition(
                source_text="(synthesized from card examples)",
                kind="regex", side=c.side, pattern=c.pattern, level=c.level,
                accepted=True,
            ))
        if accepted:
            stats["cards_with_applicability"] += 1
        out_cards.append(card.model_copy(update={"applicability": preds}))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for c in out_cards:
            f.write(json.dumps(c.model_dump(), ensure_ascii=False) + "\n")
    rep = {"cards": len(cards), **dict(stats), "reject_reasons": dict(reasons),
           "admission_rule": "fires on all own examples; <=5% fire on other-rule targets; "
                             "not dead; not universal"}
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
