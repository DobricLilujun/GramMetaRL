r"""Which cards are allowed into the grammar reward, decided by the formal analysis.

A card whose obligation is unsatisfiable in the model penalizes every rollout that retrieves it;
a card with no machine-checkable constraint can only abstain. Both are quarantined here, and the
counts are returned so a report can state how much of the card set the reward actually sees.
"""
from __future__ import annotations

from .card_analysis import Alphabet, analyze_cards


def reward_active(cards, alpha: Alphabet) -> tuple[list, list[dict]]:
    res = analyze_cards(cards, alpha)
    unsat = {u["card_id"] for u in res["unsatisfiable_cards"]}
    out_of_frag = set(res["cards_out_of_fragment"])
    by_id: dict[str, list[dict]] = {}
    for f in res["facts"]:
        by_id.setdefault(f["card_id"], []).append(f)

    active, quarantined = [], []
    for card in cards:
        facts = by_id.get(card.id, [])
        executable = [f for f in facts if f["kind"] in ("must_include_regex", "must_exclude_regex")
                      and f["status"] in ("ok", "dead", "universal", "vacuous")]
        reasons = []
        if card.id in unsat:
            reasons.append("obligation unsatisfiable in SIGMA*")
        if not executable:
            reasons.append("no machine-checkable constraint")
        if getattr(card, "rule_status", None) == "uncertain":
            reasons.append("flagged uncertain by formal admission")
        if reasons:
            quarantined.append({"card_id": card.id, "reasons": reasons})
        else:
            active.append(card)
    return active, quarantined
