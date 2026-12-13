#!/usr/bin/env python3
"""Price the withheld cards on the SAME pool as every other headline number.

Why this script exists: the paper quoted "the withheld cards place a negative grammar term on 44.0% of
pairs" and "the unweighted card set penalises 82.1% of professional translations", both measured over a
4,000-pair sample, while the false-penalty headline and the bad-actor scan use the full 8,972-pair CC0
pool. Mixing pools inside one claim is the defect that §32 found for admission thresholds, so this
script re-measures the exposure at full scale and records its own protocol.

Exposure is defined per card set, unweighted (no reliability table), against the PROFESSIONAL reference:
  * pairs_penalised  = pairs where the reward over that card set is strictly negative
  * rate             = pairs_penalised / pairs scored
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from grammetarl.cards import load_cards
from grammetarl.validator import TranslationVerifier


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", default="data/external/pairs_en_lb.jsonl")
    ap.add_argument("--all-cards", default="data/rules/mbg_cards_condv4.jsonl")
    ap.add_argument("--reward-cards", default="data/rules/mbg_cards_condv4_reward.jsonl")
    ap.add_argument("--out", default="artifacts/audit/withheld_card_exposure.json")
    ap.add_argument("--source-filter", default="techgov_lu_en",
                    help="provenance tag; techgov_lu_en is the CC0 pool every other headline uses")
    ap.add_argument("--rows", type=int, default=0, help="0 = every pair in the pool")
    args = ap.parse_args()

    all_cards = load_cards(args.all_cards)
    reward_ids = {c.id for c in load_cards(args.reward_cards)}
    withheld = [c for c in all_cards if c.id not in reward_ids]
    reward = [c for c in all_cards if c.id in reward_ids]

    rows = []
    for line in Path(args.pairs).read_text("utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        # `source` is the PROVENANCE tag in this file, not the English side; the pair text lives in
        # src / tgt_ref. Filtering on the wrong field silently scores zero pairs, which is how this
        # script first reported 0.0000 for every rate.
        if r.get("source") != args.source_filter or not r.get("tgt_ref", "").strip():
            continue
        rows.append(r)
        if args.rows and len(rows) >= args.rows:
            break

    v = TranslationVerifier()
    # Same definition of "penalised" as scripts/formal_defect_exposure.py, so the numbers here are
    # directly comparable with the retired 4,000-pair figures they replace: a pair is penalised when
    # any DECIDED verdict in the card set is `violated`.
    counts = {k: 0 for k in ("all", "withheld", "reward")}
    per_card: dict[str, dict[str, int]] = {}
    for r in rows:
        src, tgt = r["src"], r["tgt_ref"]
        for name, cards in (("all", all_cards), ("withheld", withheld), ("reward", reward)):
            res = v.verify(src, tgt, cards).results
            if any(x.verdict == "violated" for x in res):
                counts[name] += 1
        for c in withheld:
            slot = per_card.setdefault(c.id, {"governed": 0, "violated": 0})
            res = v.verify(src, tgt, [c]).results
            dec = [x for x in res if x.verdict in ("satisfied", "violated")]
            if dec:
                slot["governed"] += 1
                if any(x.verdict == "violated" for x in dec):
                    slot["violated"] += 1
    n = len(rows)
    out = {
        "protocol": {"pairs_file": args.pairs, "rows": n, "weighting": "unweighted",
                     "scored_against": "the professional reference (tgt_ref)",
                     "source_filter": args.source_filter,
                     "all_cards": args.all_cards, "reward_cards": args.reward_cards},
        "pairs": n,
        "cards": {"all": len(all_cards), "reward": len(reward), "withheld": len(withheld)},
        "withheld_ids": sorted(c.id for c in withheld),
        "pairs_penalised_by_withheld_only": counts["withheld"],
        "withheld_only_rate": counts["withheld"] / max(1, n),
        "pairs_penalised_by_full_unfiltered_set": counts["all"],
        "full_unfiltered_rate": counts["all"] / max(1, n),
        "pairs_penalised_by_reward_set": counts["reward"],
        "reward_set_rate": counts["reward"] / max(1, n),
        "per_withheld_card": {k: {**val, "penalty_rate_governed": (val["violated"] / val["governed"])
                                  if val["governed"] else None}
                              for k, val in sorted(per_card.items())},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), "utf-8")
    print(f"pairs={n}  withheld={len(withheld)}/{len(all_cards)} cards")
    for k in ("withheld_only_rate", "full_unfiltered_rate", "reward_set_rate"):
        print(f"  {k} = {out[k]:.4f}")
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
