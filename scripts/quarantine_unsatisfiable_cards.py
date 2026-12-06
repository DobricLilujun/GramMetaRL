#!/usr/bin/env python3
"""Turn the formal quarantine into a file the reward path can actually be pointed at.

Measured on condv4: `reward_active()` classifies 95 cards into 28 reward-active and 67 quarantined,
and the three cards whose obligation is provably unsatisfiable in SIGMA* (LB_8925c39346bf,
LB_37643acfef1c, LB_b6ca111c6511) are correctly quarantined. Nothing in the reward, training or agent
path imports that function, so the certificate is a report and not a filter: a pipeline handed the
card file still gets the unavoidable-penalty cards.

This script writes the filtered card set plus the evidence, so the exclusion is (a) executable, (b)
reviewable in git, and (c) testable. The filter is deliberately narrow: only DECIDABLE defects
(unsatisfiable obligation, dead pattern) remove a card. "no machine-checkable constraint" removes
nothing, because that is true of most cards and is not a defect - it just means the formal layer has
nothing to say.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grammetarl.cards import load_cards  # noqa: E402
from grammetarl.formal.admission import reward_active  # noqa: E402
from grammetarl.formal.card_analysis import build_alphabet  # noqa: E402

DECIDABLE_REASONS = ("obligation unsatisfiable in SIGMA*", "pattern dead in SIGMA*")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cards", default="data/rules/mbg_cards_condv4.jsonl")
    ap.add_argument("--pairs", default="data/external/pairs_en_lb.jsonl")
    ap.add_argument("--max-chars", type=int, default=90)
    ap.add_argument("--out", default="data/rules/mbg_cards_condv4_formal_clean.jsonl")
    ap.add_argument("--evidence", default="artifacts/audit/formal_quarantine.json")
    a = ap.parse_args()

    cards = load_cards(a.cards)
    alpha = build_alphabet([Path(p) for p in a.pairs.split(",") if Path(p).exists()],
                           max_chars=a.max_chars)
    active, quarantined = reward_active(cards, alpha)
    hard = [q for q in quarantined if any(r in DECIDABLE_REASONS for r in q["reasons"])]
    drop = {q["card_id"] for q in hard}
    kept = [c for c in cards if c.id not in drop]

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for c in kept:
            f.write(json.dumps(c.model_dump(),
                               ensure_ascii=False) + "\n")

    ev = {
        "cards_in": len(cards),
        "cards_out": len(kept),
        "removed_for_decidable_defect": sorted(drop),
        "removal_reasons": {q["card_id"]: q["reasons"] for q in hard},
        "admission_counts": {"reward_active": len(active), "quarantined": len(quarantined)},
        "filter_scope": ("only decidable formal defects remove a card; 'no machine-checkable "
                         "constraint' is a normal state, not a defect, and removes nothing"),
        "note": ("the quarantine list itself is advisory; this file is the executable form of it, so "
                 "a reward run can be pointed at --cards <clean> and the exclusion is reviewable"),
    }
    Path(a.evidence).parent.mkdir(parents=True, exist_ok=True)
    Path(a.evidence).write_text(json.dumps(ev, indent=2, ensure_ascii=False) + "\n", "utf-8")
    print(f"cards {len(cards)} -> {len(kept)}; removed for decidable defect: {sorted(drop)}")
    print(f"admission: reward_active={len(active)} quarantined={len(quarantined)}")
    print(f"-> {out}  |  -> {a.evidence}")
    # a clean set that still contains a decidable defect would mean the filter silently no-oped
    if len(kept) == len(cards):
        raise SystemExit("FATAL: nothing removed although decidable defects were found")


if __name__ == "__main__":
    main()
