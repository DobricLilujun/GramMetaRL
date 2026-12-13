"""Card loading without the extraction stack.

`pipeline.load_cards` sits in the PDF/LLM extraction module, so any consumer that only needs the verifier,
the reward or the dataset (scripts, the SFT/RL entrypoints, a verl environment) was forced to import
PyMuPDF. The loader lives here so those consumers have a dependency-free entry point; `pipeline` re-exports
it so existing callers keep working.
"""
from __future__ import annotations

import json
from pathlib import Path

from .schema import MBGCard

# The reward filter used to cite the p6 decidable layer: "obligation unsatisfiable in SIGMA*". That
# layer has since retracted its own certificates and reports zero sound unsatisfiability proofs, so
# the reason no longer holds. The removals are now carried by measurement instead (see
# scripts/reward_bad_actors.py): a card is kept out of the reward because it penalises a measured
# share of the professional references it governs, at a stated support floor.
#
# The formal taxonomy is kept only so that scripts/formal_defect_exposure.py can still price the old
# claim; it must not be wired back into card selection.
DECIDABLE_FORMAL_DEFECTS = ("obligation unsatisfiable in SIGMA*", "pattern dead in SIGMA*")
DEFAULT_FORMAL_QUARANTINE = "artifacts/audit/formal_quarantine.json"

# Removal classes produced by scripts/reward_bad_actors.py. The first two are penalty-rate classes;
# the last two come from scripts/relevance_audit.py and cover rules that can NEVER penalise or can
# NEVER be satisfied - invisible to a rate threshold, because a rule that never fires penalises
# nobody while still collecting a reliability weight (LB_20ad587cbb47: 0 violations, weight 0.8857).
MEASURED_BAD_ACTOR_CLASSES = ("measured bad actor", "measured penalty-only",
                              "measured inert obligation", "measured toothless guard")
DEFAULT_BAD_ACTOR_EVIDENCE = "artifacts/audit/reward_bad_actors.json"


def load_cards(path: str | Path) -> list[MBGCard]:
    cards: list[MBGCard] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            cards.append(MBGCard.model_validate_json(line))
    return cards


def save_cards(cards: list[MBGCard], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        for c in cards:
            f.write(c.model_dump_json() + "\n")


def formal_defect_ids(evidence: str | Path) -> dict[str, list[str]]:
    """card id -> reasons, for cards carrying a DECIDABLE formal defect.

    Used by the exposure script to price the OLD justification. The p6 branch now removes zero cards
    (its certificates were retracted), so a quarantine read from p6 is not a reward filter.
    """
    data = json.loads(Path(evidence).read_text("utf-8"))
    out: dict[str, list[str]] = {}
    for cid, reasons in (data.get("removal_reasons") or {}).items():
        if any(needle in r for r in reasons for needle in DECIDABLE_FORMAL_DEFECTS):
            out[cid] = list(reasons)
    return out


def bad_actor_ids(evidence: str | Path) -> dict[str, str]:
    """card id -> reason, for cards excluded by MEASUREMENT.

    Only the measured classes count. A card listed under a formal-only reason is ignored here: that
    is the p6 quarantine's vocabulary, and its certificates no longer exist.
    """
    data = json.loads(Path(evidence).read_text("utf-8"))
    out: dict[str, str] = {}
    for cid, rec in (data.get("removal_evidence") or {}).items():
        klass = rec.get("class") if isinstance(rec, dict) else None
        if klass in MEASURED_BAD_ACTOR_CLASSES:
            out[cid] = rec.get("reason") or klass
    return out


def load_cards_for_reward(
    path: str | Path,
    evidence: str | Path = DEFAULT_BAD_ACTOR_EVIDENCE,
    *,
    strict: bool = True,
) -> tuple[list[MBGCard], dict[str, str]]:
    """Load the card set the reward path may use, measured bad actors removed.

    Why the removal is enforced at load time rather than left to weighting: measured over 4,000 CC0
    professional references, eight cards penalise 82.9-100 % of the references they decide. Reliability
    weighting already zeroes most of them, but every caller that forgets --reliability pays the full
    penalty (the unweighted 95-card set flags 82.1 % of professional translations), so the removal has
    to happen where cards are chosen and must be visible in the returned count.

    Two hazards are refused rather than documented:
      * a missing evidence file (a run would silently score the unfiltered set);
      * an evidence file that removes nothing. The p6 branch's formal quarantine now removes zero
        cards, so pointing this loader at it would restore every card measured here and move the
        gated false-penalty rate from 22.3 % back to 23.7 %, with 44 % of professionals penalised
        by the two high-volume cards alone.

    Returns (cards, dropped) where dropped maps card id -> the measured reason, so a run prints what
    it removed and why. `strict=False` is the escape hatch for scoring the unfiltered set.
    """
    cards = load_cards(path)
    ev = Path(evidence)
    if not ev.exists():
        if strict:
            raise FileNotFoundError(
                f"no bad-actor evidence at {ev}; run scripts/reward_bad_actors.py, or pass "
                "--keep-measured-bad-actors to score the unfiltered card set")
        return cards, {}
    bad = bad_actor_ids(ev)
    if not bad:
        raise ValueError(
            f"{ev} records no measured bad actor; refusing to load a reward card set with no "
            "filter. If this file came from the p6 formal quarantine, that is the bug: it removes "
            "zero cards. Re-run scripts/reward_bad_actors.py against professional references.")
    present = {c.id for c in cards}
    dropped = {cid: bad[cid] for cid in sorted(bad) if cid in present}
    return [c for c in cards if c.id not in dropped], dropped
