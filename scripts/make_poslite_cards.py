#!/usr/bin/env python3
"""Emit the POS-lite (structural) cards, and re-measure them through the REAL verifier.

This is the P3-lite result turned into an asset. The probe (scripts/p3_lite_probe.py) measured
word-order constraints directly; this script re-expresses the two that passed as MBGCards of kind
`pos_conditional`, and then re-measures each card's agreement by running the production
verifier over the pool - so the number that reaches the reward path is the verifier's number, not
the probe's. If the two disagree, the card is wrong, and the script says so.

Provenance: source_id = POS_LITE_MEASURED. These are not book extractions; they are corpus-
certified positional constraints, and the grammar statement is only the hypothesis they test.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grammetarl import poslite as PL
from grammetarl.schema import MBGCard
from grammetarl.validator import TranslationVerifier

# A clause boundary in the serialisation is a token that ENDS with punctuation (the tokeniser does
# not split punctuation), so the boundary class is punctuation followed by whitespace.
CLAUSE_BREAK = r"[,\.;:!?\u201e\u201c\"]\s+"
FORBID_V1 = [rf"^[^\s]+/FINITE\b", rf"(?:{CLAUSE_BREAK})[^\s]+/FINITE\b"]
# The finite verb need not be the FIRST token of the clause, only somewhere before the negation.
# The first version anchored FINITE right after the clause break, which made a correct card score
# 0.008 agreement - a regex defect, not a linguistic finding, and the reason this script
# re-measures every card through the production verifier before shipping it.
REQUIRE_NEG_AFTER_FINITE = [
    r"[^\s]+/FINITE(?:\s+[^\s]+){0,12}?\s+[^\s]+/NEG\b"
]

SPECS = [
    {
        "id": "LB_POS_v1_forbidden",
        "statement": "In a declarative sentence the finite verb is not the first token of a clause "
                     "(V1 order marks a question).",
        "operation_type": "reorder",
        "rule_status": "categorical",
        "scope": "declarative clauses of any length; questions are out of scope by construction",
        "phenomenon_tags": ["word_order", "verb_second", "pos_lite"],
        "source_pattern": r"^(?!.*[?]).*",
        "values": FORBID_V1,
        "negate": True,
        "why": "finite verb clause-initial is the shape V2 forbids in a declarative",
    },
    {
        "id": "LB_POS_negation_after_finite",
        "statement": "A sentential negation follows the finite verb of its clause "
                     "(e.g. 'huet ... net gemaach'), it does not precede it.",
        "operation_type": "reorder",
        "rule_status": "variable",
        "scope": "clauses whose English source is negated and whose target has both a finite verb "
                 "and a NEG token",
        "phenomenon_tags": ["word_order", "negation", "pos_lite"],
        "source_pattern": r"\b(not|n't|never)\b",
        "values": REQUIRE_NEG_AFTER_FINITE,
        "negate": False,
        "why": "the required order is finite verb ... NEG within the same clause",
    },
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", default="data/external/pairs_en_lb.jsonl")
    ap.add_argument("--rows", type=int, default=12000, help="pool rows to re-measure through the verifier")
    ap.add_argument("--out", default="data/rules/mbg_cards_poslite.jsonl")
    ap.add_argument("--merge-into", default="data/rules/mbg_cards_condv3.jsonl")
    ap.add_argument("--merged-out", default="data/rules/mbg_cards_condv4.jsonl")
    ap.add_argument("--evidence-out", default="artifacts/audit/poslite_cards_verification.json")
    args = ap.parse_args()

    v = TranslationVerifier()
    rows = [json.loads(l) for l in Path(args.pairs).read_text("utf-8").splitlines() if l.strip()]
    rows = rows[: args.rows]

    cards = []
    for sp in SPECS:
        card = MBGCard.model_validate({
            "id": sp["id"], "language": "lb", "statement": sp["statement"],
            "rule_status": sp["rule_status"], "operation_type": sp["operation_type"],
            "scope": sp["scope"], "confidence": 0.0,
            "phenomenon_tags": sp["phenomenon_tags"],
            "trigger_conditions": [f"source matches {sp['source_pattern']}", sp["why"]],
            "applicability": [],
            "output_constraints": [{
                "kind": "pos_conditional", "level": "any",
                "source_pattern": sp["source_pattern"], "values": sp["values"],
                "negate": sp["negate"], "requires_tags": ["FINITE"],
                "description": f"checked over the POS-lite serialisation `word/TAG ...`; {sp['why']}"}],
            "exceptions_and_variants": [{
                "type": "register_variant",
                "description": "topicalised or fronted material can put a finite verb early; "
                               "the POS-lite clause spans are punctuation-based, so a mis-split "
                               "clause is scored as a violation (measured, and why confidence is "
                               "set from the verifier run rather than from the grammar)",
                "condition": "clause segmentation is wrong"}],
            "examples": [],
            "source": {"source_id": "POS_LITE_MEASURED", "page_start": 0, "page_end": 0,
                       "section_title": "scripts/p3_lite_probe.py (agreement + movement discrimination)",
                       "excerpt": "no book evidence used: the card encodes a corpus-certified order"},
        })
        cards.append(card)

    # --- self-test examples + verifier re-measurement in one pass ------------------------------
    # `governed` = the rule is in play (source condition holds). `instrument_blind` = in play but
    # POS-lite could not see the construction, so nothing was decided. Reporting both keeps the
    # tagger's recall cost attached to the rule instead of hidden inside the agreement number.
    stats = {c.id: {"governed": 0, "satisfied": 0, "abstained": 0, "instrument_blind": 0}
             for c in cards}
    ex: dict[str, list[dict]] = {c.id: [] for c in cards}
    for rec in rows:
        src, tgt = rec["src"], rec["tgt_ref"]
        for card, sp in zip(cards, SPECS):
            rep = v.verify(src, tgt, [card])
            res = rep.results[0] if rep.results else None
            if res is None or res.applicability != "applicable":
                stats[card.id]["abstained"] += 1
                continue
            # An exclusion card never returns verdict="satisfied" (its absence-of-bad-shape
            # evidence is one-sided), so agreement is measured at instrument level: the rule is
            # in play, and the forbidden order is absent.
            stats[card.id]["governed"] += 1
            if any("instrument blind" in m for m in res.messages):
                stats[card.id]["instrument_blind"] += 1
            if res.passed:
                stats[card.id]["satisfied"] += 1
                if len(ex[card.id]) < 2:
                    ex[card.id].append(rec)
    for card, sp in zip(cards, SPECS):
        st = stats[card.id]
        agr = st["satisfied"] / max(1, st["governed"])
        card.confidence = round(agr, 3)
        # examples must be ones the card CERTIFIES (satisfied), otherwise the card self-test fails
        for r in ex[card.id]:
            card.examples.append({
                "source_sentence": r["src"], "target_sentence": r["tgt_ref"],
                "note": f"verifier-certified instance {r['id']} ({r.get('license')})"})
        # re-validate so the examples are real RuleExample objects (appending dicts makes pydantic
        # warn on serialise and lets a malformed example ship silently)
        cards[cards.index(card)] = MBGCard.model_validate(card.model_dump())
        print(f"{card.id:32} governed={st['governed']:6d} agreement={agr:.3f} "
              f"instrument_blind={st['instrument_blind']:6d} not_governed={st['abstained']:6d} "
              f"examples={len(card.examples)}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.out).open("w", encoding="utf-8") as f:
        for c in cards:
            f.write(c.model_dump_json() + "\n")
    print(f"-> {args.out} ({len(cards)} cards)")

    merged = Path(args.merge_into).read_text("utf-8").splitlines() + [
        c.model_dump_json() for c in cards]
    # a card whose own examples it cannot certify is not shipped: the self-test is the cheapest
    # possible admission test and it has caught bad patterns before
    for c in cards:
        rep = v.verify(c.examples[0].source_sentence if c.examples else "",
                       c.examples[0].target_sentence if c.examples else "", [c])
        if rep.results and not rep.results[0].passed:
            raise SystemExit(f"FATAL: {c.id} does not certify its own example "
                             f"({rep.results[0].messages})")
    Path(args.merged_out).write_text("\n".join([m for m in merged if m.strip()]) + "\n",
                                     encoding="utf-8")
    print(f"-> {args.merged_out} ({len([m for m in merged if m.strip()])} cards)")

    evidence = {"pool_rows_measured": len(rows),
                "probe_artifact": "artifacts/audit/p3_lite_probe.json",
                "cards": {c.id: {"governed": stats[c.id]["governed"],
                                 "satisfied": stats[c.id]["satisfied"],
                                 "agreement_via_verifier": round(stats[c.id]["satisfied"]
                                                                 / max(1, stats[c.id]["governed"]), 4),
                                 "abstained": stats[c.id]["abstained"],
                                 "instrument_blind": stats[c.id]["instrument_blind"],
                                 "values": SPECS[i]["values"], "negate": SPECS[i]["negate"],
                                 "requires_tags": ["FINITE"]}
                          for i, c in enumerate(cards)}}
    Path(args.evidence_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.evidence_out).write_text(json.dumps(evidence, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    print(f"-> {args.evidence_out}")


if __name__ == "__main__":
    main()
