#!/usr/bin/env python3
"""Demote provably defective constraints out of the reward path (fixes gate G26).

The formal layer decides, per constraint, whether it is dead (never matchable in the model),
universal (matches everything), or whether a card's whole obligation is unsatisfiable. Any of
those is a constant term in the grammar reward: a permanent penalty or a free pass. Rather than
deleting evidence, such constraints are demoted to `llm_check` (a deferred, honestly-labelled
check) and the card is flagged `rule_status="needs_revision"` so downstream admission can abstain.
Nothing here changes the schema.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grammetarl.formal.card_analysis import analyze_cards, build_alphabet
from grammetarl.schema import MBGCard, RuleConstraint

c0_level = "sentence"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="data/rules/mbg_cards.jsonl")
    ap.add_argument("--pairs", default="data/external/pairs_en_lb.jsonl")
    ap.add_argument("--out", default=None, help="default: <cards>_admitted.jsonl next to the input")
    ap.add_argument("--max-chars", type=int, default=90)
    args = ap.parse_args()

    src = Path(args.cards)
    out = Path(args.out) if args.out else src.with_name(src.stem + "_admitted.jsonl")
    cards = [MBGCard.model_validate_json(l) for l in src.open("r", encoding="utf-8") if l.strip()]
    alpha = build_alphabet([Path(p) for p in (args.pairs,) if Path(p).exists()], max_chars=args.max_chars)
    res = analyze_cards(cards, alpha)

    bad = {f["card_id"] + "#" + str(f["index"]) for f in res["facts"]
           if f["status"] in ("dead", "universal", "vacuous")}
    unsat = {u["card_id"] for u in res["unsatisfiable_cards"]}
    stats = collections.Counter()
    out_cards = []
    for card in cards:
        new_cons = []
        for i, c in enumerate(card.output_constraints):
            if f"{card.id}#{i}" in bad and c.kind in ("must_include_regex", "must_exclude_regex"):
                new_cons.append(RuleConstraint(
                    kind="llm_check",
                    description=(f"demoted by formal analysis: {c.value!r} is "
                                 f"{'unmatchable' if any(f['card_id']==card.id and f['index']==i and f['status']=='dead' for f in res['facts']) else 'always-true'} in the finite model; original constraint kept for provenance"),
                    value=None, level=c.level,
                ))
                stats["constraints_demoted"] += 1
            else:
                new_cons.append(c)
        update = {"output_constraints": new_cons}
        if card.id in unsat:
            # "uncertain" is the honest value inside the schema enum. Inventing a status such as
            # needs_revision is rejected by pydantic on reload, which is the discipline that also
            # stops a compiler from fabricating statuses the pipeline cannot interpret.
            update["rule_status"] = "uncertain"
            new_cons.append(RuleConstraint(
                kind="note", level=c0_level,
                description=("formal analysis: positives and exclusions cannot hold together in "
                             "the finite model (SIGMA*); abstain rather than penalize"),
            ))
            update["output_constraints"] = new_cons
            stats["cards_flagged_uncertain"] += 1
        out_cards.append(card.model_copy(update=update))

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for c in out_cards:
            f.write(json.dumps(c.model_dump(), ensure_ascii=False) + "\n")
    print(f"cards={len(cards)} demoted={stats['constraints_demoted']} "
          f"flagged={stats['cards_flagged_needs_revision']} -> {out}")
    print(f"before: unsatisfiable={len(unsat)} dead/universal constraints={len(bad)}")


if __name__ == "__main__":
    main()
