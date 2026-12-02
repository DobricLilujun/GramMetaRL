"""Structure-error injectors: the ONLY honest way to manufacture grammatical negatives for the
structural cards, given that the policy does not produce them (evidence 19.4, 20).

One definition shared by the bite probe and the pairwise-negative builder, because an operator
defined twice drifts, and the drift changes the measurement.

Rules the operator must obey, each learned from a bug:
  * MOVEMENT, not adjacent transposition: swapping neighbours never relocates the verb, so it
    measures 0.01-0.05 for order rules and would fail every structural card on a bad ruler.
  * Punctuation and capitalisation stay in their SLOTS. Moving "hoffnung," to clause-initial
    position moved the comma with it, which changed the clause segmentation the rule measures -
    two confounds in one edit.
  * Operate on the ORIGINAL text, not the normalised tokens, or the negative comes back
    lower-cased and proclitic-split, i.e. a different style, not just a different order.
  * The result must be a permutation of the same words (checked), so the pair differs in ORDER ONLY.
"""
from __future__ import annotations

import re

from grammetarl.poslite import (
    _TRAIL_PUNCT,
    index_map,
    is_finite,
    move_word_keep_punctuation,
    split_tokens,
    tag_tokens,
    words_equal_multiset,
)

PUNCT = re.compile(r"[,.;:!?\u201e\u201c\u201d\u2018\u2019\)\]]+$")


def clause_spans(text: str) -> list[list[int]]:
    """Spans of normalised-token indices, split where the ORIGINAL token carries boundary
    punctuation. `poslite.clauses` works on a token list whose punctuation the normaliser already
    stripped, so it cannot see these boundaries; here the boundary comes from the source text.
    Verb-less fragments merge into the next span (an apposition is not a clause)."""
    orig, norm, slots = index_map(text)
    raw: list[list[int]] = []
    cur: list[int] = []
    for i, t in enumerate(norm):
        cur.append(i)
        if PUNCT.search(orig[slots[i]]):
            raw.append(cur)
            cur = []
    if cur:
        raw.append(cur)
    cls = tag_tokens(norm)
    merged: list[list[int]] = []
    pending: list[int] = []
    for sp in raw:
        has_pred = any(is_finite(norm[i]) or cls[i] in ("FINITE", "PARTICIPLE") for i in sp)
        if has_pred:
            merged.append(pending + sp)
            pending = []
        else:
            pending += sp
    if pending and merged:
        merged[-1] += pending
    return [m for m in merged if m]


def inject(text: str, kind: str) -> tuple[str, bool]:
    """Return (rewritten_text, valid). `valid` is False when the sentence does not contain the
    construction, so the caller counts abstentions instead of inventing negatives."""
    _, norm, _ = index_map(text)
    cls = tag_tokens(norm)
    for sp in clause_spans(text):
        fin = next((i for i in sp if is_finite(norm[i]) or cls[i] == "FINITE"), None)
        neg = next((i for i in sp if cls[i] == "NEG"), None)
        if kind == "v1_fronting":
            if fin is not None and fin != sp[0] and sp[-1] - fin > 1:
                out, changed = move_word_keep_punctuation(text, fin, sp[0])
                return (out, changed and words_equal_multiset(text, out))
        elif kind == "neg_before_finite":
            if fin is not None and neg is not None and neg > fin:
                out, changed = move_word_keep_punctuation(text, neg, fin)
                return (out, changed and words_equal_multiset(text, out))
    return text, False


# card id -> injection family. Kept next to the operator so a card cannot be paired with an
# operator that does not produce its error.
CARD_OPERATOR = {
    "LB_POS_v1_forbidden": "v1_fronting",
    "LB_POS_negation_after_finite": "neg_before_finite",
}

__all__ = ["inject", "clause_spans", "CARD_OPERATOR", "_TRAIL_PUNCT", "split_tokens"]
