r"""Example-driven synthesis of applicability predicates, admitted by automata evidence.

Why: prose triggers cannot be evaluated, so the verifier charged rules that never applied
(85.2% of checks failed on 48k pairs). The LLM route to compile them is gated on a strong model
that this cluster cannot reach. But applicability predicates do not need a language model: they
need to (a) fire on the card's own examples and (b) not fire on sentences the rule does not
govern. Both halves are decidable over the finite model, so candidates are mined from the card's
own evidence and *admitted by proof-shaped tests* instead of by trusting a model's output.

Candidate families (all regex, all level-tagged):
  literal      a token that occurs in every target example (whole-token match)
  suffix       a word ending shared by every target example (`xyz$`, token level)
  prefix       a word beginning shared by every target example (`^abc`, token level)
  source_word  a literal token present in every source example (source side)

Rejection reasons are recorded, never swallowed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .card_analysis import Alphabet
from .regex_dfa import DFA, UnsupportedRegex, compile_pattern, infer_level, normalize_anchor

MIN_TARGETS = 2          # a rule with one example gives no generalization evidence
NEGATIVE_FIRE_LIMIT = 0.05   # predicate must fire on <=5% of unrelated targets
TOKEN_MIN_LEN = 3


@dataclass(slots=True)
class Candidate:
    pattern: str
    side: str
    level: str
    positives_hit: float
    negatives_fire: float
    accepted: bool
    reason: str = ""


def _tokens(text: str) -> list[str]:
    return [t.strip(".,;:!?\"'()[]{}«»-").lower() for t in text.split() if t.strip()]


def _escape(lit: str) -> str:
    return re.escape(lit)


def candidates_for(card, negatives: list[str], alpha: Alphabet,
                   neg_sample_cap: int = 400) -> list[Candidate]:
    """Mine candidate predicates from the card's examples and score them against negatives."""
    targets = [e.target_sentence for e in card.examples if (e.target_sentence or "").strip()]
    sources = [e.source_sentence for e in card.examples if (e.source_sentence or "").strip()]
    if len(targets) < MIN_TARGETS:
        return [Candidate("", "target", "sentence", 0.0, 0.0, False, "fewer than 2 examples")]
    negs = negatives[:neg_sample_cap]

    fams: list[tuple[str, str, str]] = []
    # literal tokens common to every target
    common = set(_tokens(targets[0]))
    for t in targets[1:]:
        common &= set(_tokens(t))
    for tok in sorted(x for x in common if len(x) >= TOKEN_MIN_LEN)[:6]:
        fams.append((f"^{_escape(tok)}$", "target", "token"))
    # shared suffixes / prefixes (word-level morphology is the common case here)
    for k in (4, 3, 2):
        suff = {t[-k:] for t in _tokens(targets[0]) if len(t) > k}
        pre = {t[:k] for t in _tokens(targets[0]) if len(t) > k}
        for t in targets[1:]:
            toks = _tokens(t)
            suff &= {x[-k:] for x in toks if len(x) > k}
            pre &= {x[:k] for x in toks if len(x) > k}
        for s in sorted(suff)[:4]:
            fams.append((_escape(s) + "$", "target", "token"))
        for s in sorted(pre)[:4]:
            fams.append(("^" + _escape(s), "target", "token"))
    # source-side literals
    if len(sources) >= MIN_TARGETS:
        scom = set(_tokens(sources[0]))
        for s in sources[1:]:
            scom &= set(_tokens(s))
        for tok in sorted(x for x in scom if len(x) >= TOKEN_MIN_LEN)[:6]:
            fams.append((f"^{_escape(tok)}$", "source", "token"))

    out: list[Candidate] = []
    seen: set[str] = set()
    for pat, side, level in fams:
        if pat in seen:
            continue
        seen.add(pat)
        try:
            core, infix = normalize_anchor(pat)
            dfa = DFA(compile_pattern(core, alpha.chars, search=infix), alpha.chars)
        except UnsupportedRegex as exc:
            out.append(Candidate(pat, side, level, 0.0, 0.0, False, f"outside fragment: {exc.reason}"))
            continue
        if dfa.overflow:
            out.append(Candidate(pat, side, level, 0.0, 0.0, False, "automaton state cap"))
            continue
        if dfa.is_empty():
            out.append(Candidate(pat, side, level, 0.0, 0.0, False, "dead in the model"))
            continue
        if dfa.universal():
            out.append(Candidate(pat, side, level, 0.0, 0.0, False, "universal: no signal"))
            continue
        corpus = targets if side == "target" else sources
        hit = sum(1 for s in corpus if any(dfa.accepts(t) for t in _tokens(s))) / len(corpus)
        if side == "target":
            neg_hit = sum(1 for s in negs if any(dfa.accepts(t) for t in _tokens(s))) / max(1, len(negs))
        else:
            # source-side predicates are observed on English sources; keep the same token test
            eng_words = [w for s in negs for w in _tokens(s)]
            neg_hit = sum(1 for w in eng_words if dfa.accepts(w)) / max(1, len(eng_words))
        ok = hit >= 1.0 and neg_hit <= NEGATIVE_FIRE_LIMIT
        reason = "" if ok else ("misses its own examples" if hit < 1.0
                                else f"fires on {neg_hit:.1%} of unrelated targets")
        out.append(Candidate(pat, side, level, hit, neg_hit, ok, reason))
    return out


def negative_targets(exclude_card_ids: set[str], pool: list[dict], cap: int = 400) -> list[str]:
    """Targets labeled with OTHER rules: the honest negative population for applicability tests."""
    out = []
    for row in pool:
        rules = set(row.get("gold_rules") or [])
        if rules and rules & exclude_card_ids:
            continue
        tgt = row.get("tgt_ref", "")
        if tgt:
            out.append(tgt)
        if len(out) >= cap:
            break
    return out
