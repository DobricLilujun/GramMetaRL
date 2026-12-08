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


def res_dead_ids(cards, alpha) -> list[str]:
    from grammetarl.formal.card_analysis import analyze_cards
    res = analyze_cards(cards, alpha)
    return [f["card_id"] for f in res["facts"] if f["status"] == "dead"]


def unsat_witnesses(cards, drop: set[str], pair_paths: list[Path], rows: int) -> dict[str, str]:
    """Real strings that the production verifier certifies as satisfying a removed card.

    One witness is enough to falsify a 'no string can satisfy this card' certificate, so this is
    not a statistical probe: it is the contradiction check that makes the formal filter safe to run
    against a corpus it did not derive its alphabet from.
    """
    if not drop:
        return {}
    from grammetarl.validator import TranslationVerifier

    targets = [(c.id, c) for c in cards if c.id in drop]
    found: dict[str, str] = {}
    texts: list[tuple[str, str]] = []
    for path in pair_paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= rows:
                    break
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                src, tgt = row.get("src"), row.get("tgt_ref")
                if src and tgt:
                    texts.append((src, tgt))
    for cid, card in targets:
        verifier = TranslationVerifier()
        for src, tgt in texts:
            try:
                report = verifier.verify(src, tgt, [card])
            except Exception:  # a card the verifier cannot run yields no witness; that is not a proof
                continue
            if any(r.verdict == "satisfied" for r in report.results):
                found[cid] = tgt[:80]
                break
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cards", default="data/rules/mbg_cards_condv4.jsonl")
    ap.add_argument("--pairs", default="data/external/pairs_en_lb.jsonl")
    ap.add_argument("--max-chars", type=int, default=90)
    ap.add_argument("--out", default="data/rules/mbg_cards_condv4_formal_clean.jsonl")
    ap.add_argument("--evidence", default="artifacts/audit/formal_quarantine.json")
    ap.add_argument("--min-alphabet", type=int, default=25,
                    help="floor on alphabetic characters; below it the satisfiability verdicts are "
                         "not trustworthy and the script refuses to delete anything")
    ap.add_argument("--witness-rows", type=int, default=4000,
                    help="corpus rows scanned for a real satisfying string per removed card")
    a = ap.parse_args()

    cards = load_cards(a.cards)
    pair_paths = [Path(p) for p in a.pairs.split(",") if p.strip()]
    alpha = build_alphabet(pair_paths, max_chars=a.max_chars)
    alphabetic = sum(1 for c in alpha.chars if c.isalpha())
    if alphabetic < a.min_alphabet:
        raise SystemExit(
            f"FATAL: the derived alphabet has {alphabetic} alphabetic characters "
            f"(floor {a.min_alphabet}) from {pair_paths}. Every 'no string satisfies this card' "
            f"certificate is a statement about SIGMA*, so a collapsed alphabet manufactures "
            f"false unsatisfiability and this filter would delete live rules. Check --pairs."
        )
    active, quarantined = reward_active(cards, alpha)
    hard = [q for q in quarantined if any(r in DECIDABLE_REASONS for r in q["reasons"])]
    drop = {q["card_id"] for q in hard}

    # A formal 'unsatisfiable' claim is a claim that NO string satisfies the card. The corpus can
    # falsify it directly: if the production verifier certifies some real target as satisfied, the
    # certificate is wrong (alphabet too small, or a compilation bug) and removing the card would
    # be indefensible. Measured motivation: a typo in --pairs collapsed the alphabet and condemned
    # 21 cards whose rules fire on thousands of real pairs, with exit code 0.
    contradicted = unsat_witnesses(cards, drop, pair_paths, a.witness_rows)
    if contradicted:
        detail = "; ".join(
            f"{cid}: verifier says SATISFIED for e.g. {ex!r}" for cid, ex in contradicted.items()
        )
        raise SystemExit(
            f"FATAL: {len(contradicted)} card(s) flagged unsatisfiable in SIGMA* have a real "
            f"satisfying witness ({detail}). Alphabet size {len(alpha.chars)}. Fix the alphabet "
            f"or the compiler; do not delete the rule."
        )
    probed = len(drop)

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
        "alphabet": {
            "pairs_files": [str(p) for p in pair_paths],
            "chars": len(alpha.chars),
            "alphabetic_chars": alphabetic,
            "max_chars": a.max_chars,
            "note": ("every unsatisfiability/deadness verdict below is bounded by this alphabet; "
                     "the number travels with the claim"),
        },
        "removed_for_decidable_defect": sorted(drop),
        "unsat_witness_probe": {
            "cards_probed": probed,
            "rows_scanned": a.witness_rows,
            "contradicted": {},
            "note": ("every card flagged 'no string satisfies it' was replayed against real corpus "
                     "targets with the production verifier; one satisfied verdict falsifies the "
                     "certificate and the script refuses to delete anything in that case"),
        },
        "removal_reasons": {q["card_id"]: q["reasons"] for q in hard},
        "admission_counts": {"reward_active": len(active), "quarantined": len(quarantined)},
        "facts_flagged_but_not_removed": {
            "dead_pattern_cards": len(set(res_dead_ids(cards, alpha))),
            "note": ("a dead or vacuous pattern is a decidable defect too, but removing those "
                     "cards changes the reward set and its measured false-penalty rate, so the "
                     "scope is widened only with a re-measurement, not silently here"),
        },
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
    if not hard:
        # A clean set that is the SAME size as the input used to be treated as a silent no-op.
        # It is now a legitimate result: with the scope model corrected, no shipped card carries a
        # sound 'obligation unsatisfiable' certificate. Removals that are still wanted must be
        # justified by measurement (per-rule professional penalty rate), not claimed as theorems.
        print("note: no decidable formal defect found; the reward set is unchanged by this filter")


if __name__ == "__main__":
    main()
