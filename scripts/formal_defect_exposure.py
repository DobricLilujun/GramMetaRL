#!/usr/bin/env python
"""Measure what a card with a DECIDABLE formal defect costs in the reward path.

The formal layer (p6 branch) proves some cards' obligations cannot be satisfied by ANY string, so no
hypothesis can earn the satisfied branch. The proof is static; this script shows the same defect in
the sampled production verifier, which is what the reward actually computes:

  * per-card penalty rate over the pairs the card governs (should be ~0 agreement with professionals);
  * the share of PROFESSIONAL translations that receive a negative grammar term from these cards alone;
  * the same share for the whole unweighted card set, which is the path every caller takes when it
    forgets --reliability.

The point is not to re-prove unsatisfiability but to price the absence of a filter: reliability
weighting zeroes such rules (weight 0.0), yet the removal belongs at card-selection time because the
unweighted path is the default in scripts that do not pass a reliability table.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grammetarl.cards import formal_defect_ids, load_cards
from grammetarl.validator import TranslationVerifier


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="data/rules/mbg_cards_condv4.jsonl")
    ap.add_argument("--quarantine", default="artifacts/audit/formal_quarantine.json")
    ap.add_argument("--pairs", default="data/external/pairs_en_lb.jsonl")
    ap.add_argument("--source-filter", default="techgov_lu_en",
                    help="FP rates are only meaningful against professional human translations")
    ap.add_argument("--rows", type=int, default=4000, help="0 = every pair in the pool")
    ap.add_argument("--out", default="artifacts/audit/formal_defect_exposure.json")
    args = ap.parse_args()

    defects = formal_defect_ids(args.quarantine)
    if not defects:
        raise SystemExit(f"{args.quarantine} lists no DECIDABLE defect; nothing to price")
    byid = {c.id: c for c in load_cards(args.cards)}
    present = [cid for cid in sorted(defects) if cid in byid]
    missing = sorted(set(defects) - set(present))

    rows = [json.loads(l) for l in Path(args.pairs).read_text(encoding="utf-8").splitlines()
            if l.strip() and json.loads(l).get("source") == args.source_filter]
    if args.rows:
        rows = rows[:args.rows]

    v = TranslationVerifier(require_applicability=True)
    bad = [byid[cid] for cid in present]
    per_card = collections.defaultdict(lambda: {"governed": 0, "violated": 0, "satisfied": 0})
    pairs_governed = pairs_penalised = 0
    for r in rows:
        res = v.verify(r["src"], r["tgt_ref"], bad).results
        dec = [x for x in res if x.verdict in ("satisfied", "violated")]
        for x in dec:
            s = per_card[x.rule_id]
            s["governed"] += 1
            s[x.verdict if x.verdict == "violated" else "satisfied"] += 1
        if dec:
            pairs_governed += 1
        if any(x.verdict == "violated" for x in dec):
            pairs_penalised += 1

    unweighted_penalised = 0
    all_cards = list(byid.values())
    for r in rows:
        if any(x.verdict == "violated" for x in v.verify(r["src"], r["tgt_ref"], all_cards).results):
            unweighted_penalised += 1

    out = {
        "pool": args.source_filter,
        "pairs": len(rows),
        "decidable_defect_cards_in_set": present,
        "decidable_defect_cards_not_in_set": missing,
        "per_card": {cid: {**per_card[cid],
                           "penalty_rate_governed": per_card[cid]["violated"]
                           / max(1, per_card[cid]["governed"])} for cid in present},
        "pairs_governed_by_these_cards": pairs_governed,
        "pairs_penalised_by_these_cards_alone": pairs_penalised,
        "professional_penalty_rate_these_cards_only": pairs_penalised / max(1, len(rows)),
        "professional_penalty_rate_unweighted_full_set": unweighted_penalised / max(1, len(rows)),
        "note": "reliability weighting already gives these cards weight 0.0, which is why the gated "
                "label pipeline is identical with and without the load-time filter; the exposure this "
                "file prices is the unweighted path, so the filter lives where cards are selected",
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "per_card"}, indent=2))
    for cid, s in out["per_card"].items():
        print(f"  {cid}: governed={s['governed']} violated={s['violated']} "
              f"penalty_rate={s['penalty_rate_governed']:.3f}")
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
