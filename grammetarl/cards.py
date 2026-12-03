"""Card loading without the extraction stack.

`pipeline.load_cards` sits in the PDF/LLM extraction module, so any consumer that only needs the verifier,
the reward or the dataset (scripts, the SFT/RL entrypoints, a verl environment) was forced to import
PyMuPDF. The loader lives here so those consumers have a dependency-free entry point; `pipeline` re-exports
it so existing callers keep working.
"""
from __future__ import annotations

from pathlib import Path

from .schema import MBGCard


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
