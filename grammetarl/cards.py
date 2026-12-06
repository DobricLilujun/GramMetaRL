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

# Reasons produced by the formal admission filter (p6 branch, scripts/quarantine_unsatisfiable_cards.py).
# Only DECIDABLE defects are listed: a card whose obligation cannot be satisfied in SIGMA* penalises
# every hypothesis that retrieves it, professional translations included. "no machine-checkable
# constraint" is deliberately absent - that is the formal layer having nothing to say, not a defect.
DECIDABLE_FORMAL_DEFECTS = ("obligation unsatisfiable in SIGMA*", "pattern dead in SIGMA*")
DEFAULT_FORMAL_QUARANTINE = "artifacts/audit/formal_quarantine.json"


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
    """card id -> reasons, for cards carrying a DECIDABLE formal defect."""
    data = json.loads(Path(evidence).read_text("utf-8"))
    out: dict[str, list[str]] = {}
    for cid, reasons in (data.get("removal_reasons") or {}).items():
        if any(needle in r for r in reasons for needle in DECIDABLE_FORMAL_DEFECTS):
            out[cid] = list(reasons)
    return out


def load_cards_for_reward(
    path: str | Path,
    quarantine: str | Path = DEFAULT_FORMAL_QUARANTINE,
    *,
    strict: bool = True,
) -> tuple[list[MBGCard], dict[str, list[str]]]:
    """Load the card set the reward path is allowed to use, decidable formal defects removed.

    Why this is enforced at load time and not left to weighting: measured on 4,000 CC0 pairs, the two
    unsatisfiable cards that actually fire govern 47.8 % of pairs and put a negative grammar term on
    44.0 % of PROFESSIONAL translations (per-card penalty rates 0.945 and 0.888), and the unweighted
    95-card reward penalises 87.3 % of professional pairs. Reliability weighting already zeroes them
    (weight 0.0), but every caller that forgets --reliability pays the full penalty, so the removal has
    to happen where cards are chosen and must be visible in the returned count.

    Returns (cards, dropped) so the caller can print exactly what the filter removed. `strict=False`
    is the escape hatch for runs that intentionally score the unfiltered set.
    """
    cards = load_cards(path)
    q = Path(quarantine)
    if not q.exists():
        if strict:
            raise FileNotFoundError(
                f"no formal quarantine at {q}; pass --keep-formally-defective to score the "
                "unfiltered card set, or --formal-quarantine PATH to point at one")
        return cards, {}
    defects = formal_defect_ids(q)
    present = {c.id for c in cards}
    dropped = {cid: defects[cid] for cid in sorted(defects) if cid in present}
    return [c for c in cards if c.id not in dropped], dropped
