r"""Static (automata-based) analysis of compiled grammar-card constraints.

Answers, per card and offline, the questions a string-level verifier cannot:
  * DEAD        the pattern can never match                -> guaranteed false penalty forever
  * VACUOUS     a must_exclude can never fire              -> the "pass" it grants proves nothing
  * UNIVERSAL   a must_include matches everything          -> the reward term is a constant
  * UNSAT       positives /\ not(exclusions) is empty      -> NO translation can satisfy the card
  * CONFLICT    two cards' obligations cannot hold together
Every "no match exists" answer is a bounded-model result over SIGMA*, and the alphabet is
recorded in the output so the claim's strength travels with the number.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict
from dataclasses import dataclass, field
from pathlib import Path

from .regex_dfa import (DFA, END, START, RegexCompiler, UnsupportedRegex, compile_pattern,
                     infer_level, normalize_anchor)


@dataclass(slots=True)
class Alphabet:
    chars: tuple[str, ...]

    @property
    def with_sentinels(self) -> tuple[str, ...]:
        return tuple([START] + [c for c in self.chars if c not in (START, END)] + [END])

    def out_of_alphabet(self, text: str) -> set[str]:
        return {c for c in text if c not in self.chars}


def build_alphabet(pair_files: list[Path], max_chars: int = 70,
                   field: str = "tgt_ref") -> Alphabet:
    """Corpus-derived finite alphabet: most frequent characters on ONE side of the pairs.

    `field` exists because a guard written against the SOURCE side must be decided over a SOURCE
    alphabet: reusing the target alphabet for an English guard would silently decide a question
    about a language the alphabet does not describe.

    A missing file is a hard error, not a skip. Measured failure: a typo in --pairs made every
    pair file absent, the alphabet collapsed to the 22 forced punctuation characters, and 21
    cards whose rules demonstrably fire on real text were reported as 'obligation unsatisfiable
    in SIGMA*'. A too-small alphabet manufactures false unsatisfiability certificates, and the
    filter that consumes them deletes live rules while exiting 0.
    """
    counts: Counter[str] = Counter()
    missing: list[str] = []
    for path in pair_files:
        if not path.exists():
            missing.append(str(path))
            continue
        with path.open("r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= 4000:
                    break
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                counts.update(row.get(field, ""))
    if missing:
        raise FileNotFoundError(
            f"build_alphabet: no characters were read and these pair files do not exist: "
            f"{missing}. A finite alphabet cannot be inferred from nothing; every 'no match "
            f"exists' certificate over a collapsed alphabet is false."
        )
    if not counts:
        raise ValueError(
            "build_alphabet: the pair files exist but yielded no characters for field "
            f"{field!r}; check the field name and the file format before trusting any "
            "satisfiability verdict."
        )
    common = [c for c, _ in counts.most_common(max_chars)]
    for must in " .,;:!?-'\"()0123456789":
        if must not in common:
            common.append(must)
    return Alphabet(tuple(sorted(set(common))))


def _wrap_search(alpha: Alphabet) -> DFA:
    return DFA(compile_pattern("[^\\x00\\x01]*" if False else ".*", alpha.with_sentinels, search=False),
               alpha.with_sentinels)


@dataclass(slots=True)
class ConstraintFact:
    card_id: str
    index: int
    kind: str
    level: str
    pattern: str | None
    status: str                 # ok | dead | vacuous | universal | out_of_fragment | missing_value
    reason: str = ""
    witness: str | None = None
    n_states: int = 0


def analyze_constraint(card_id: str, index: int, cons, alpha: Alphabet,
                       dfa_cache: dict[str, DFA]) -> ConstraintFact:
    kind = getattr(cons, "kind", "?")
    pattern = getattr(cons, "value", None)
    # The level must be resolved EXACTLY as the runtime verifier resolves it (`c.level or
    # infer_level(pattern)`), otherwise the certificate describes a different verifier than the one
    # that runs. This used to default to "sentence" here while the verifier inferred "token" for an
    # anchored whole-form pattern, and the two provably-unsatisfiable cards measured in section 26
    # were an artifact of that split: the production verifier returns `satisfied` for them on real
    # corpus sentences.
    level = getattr(cons, "level", None) or (infer_level(pattern) if pattern else "sentence")
    # Kinds that main added after this branch forked, lowered honestly:
    #   source_conditional  its TARGET half is an ordinary include/exclude obligation; its SOURCE
    #                       half is a guard, decided separately by analyze_applicability and never
    #                       folded into the target automaton.
    #   pos_conditional     its pattern lives over `word/TAG` symbols, a different alphabet. It is
    #                       reported out-of-fragment rather than forced into the character alphabet,
    #                       which would decide a question about a different structure.
    if kind == "source_conditional":
        kind = "must_exclude_regex" if getattr(cons, "negate", False) else "must_include_regex"
    elif kind == "pos_conditional":
        return ConstraintFact(card_id, index, kind, level, pattern, "out_of_fragment",
                              "alphabet is word/TAG pairs, not characters")
    if kind not in ("must_include_regex", "must_exclude_regex"):
        return ConstraintFact(card_id, index, kind, level, pattern,
                              "out_of_fragment", "not a regex constraint")
    if not pattern:
        return ConstraintFact(card_id, index, kind, level, pattern, "missing_value")
    if _looks_like_code_predicate(pattern):
        # Measured: a constraint value `adjective_suffix == '-em'` was compiled as a literal string,
        # came back `dead` (the `=` is not in the corpus alphabet), and the card was certified
        # unsatisfiable. The defect is that the value is not a pattern at all; say that instead.
        return ConstraintFact(card_id, index, kind, level, pattern, "out_of_fragment",
                              "value is a code predicate, not a regex pattern")
    try:
        # ONE alphabet for every level: mixing alpha.chars and alpha.with_sentinels makes the
        # conflict query (which intersects DFAs from different cards) ill-defined.
        compiler = RegexCompiler(alpha.with_sentinels)
        if level == "token":
            nfa = compiler.level_nfa(pattern, "token")
            dfa = DFA(nfa, alpha.with_sentinels)
        else:
            core, infix = normalize_anchor(pattern)
            nfa = compile_pattern(core, alpha.with_sentinels, search=infix)
            dfa = DFA(nfa, alpha.with_sentinels)
    except UnsupportedRegex as exc:
        return ConstraintFact(card_id, index, kind, level, pattern, "out_of_fragment", exc.reason)
    dfa_cache[f"{card_id}#{index}"] = dfa
    empty = dfa.is_empty()
    if kind == "must_exclude_regex" and empty:
        return ConstraintFact(card_id, index, kind, level, pattern, "vacuous",
                              "pattern matches nothing in SIGMA*", None, len(dfa.states))
    if kind == "must_include_regex" and empty:
        return ConstraintFact(card_id, index, kind, level, pattern, "dead",
                              "obligation unsatisfiable in SIGMA*", None, len(dfa.states))
    if not dfa.overflow and dfa.universal():
        return ConstraintFact(card_id, index, kind, level, pattern, "universal",
                              "matches every string in SIGMA*; carries no signal",
                              None, len(dfa.states))
    return ConstraintFact(card_id, index, kind, level, pattern, "ok",
                          "", dfa.witness(), len(dfa.states))


def analyze_applicability(cards: list, alpha_src: Alphabet,
                          dfa_cache: dict[str, DFA] | None = None) -> dict:
    """Decidable applicability. For every card whose obligation is guarded by a source pattern
    (kind=source_conditional): is the GUARD satisfiable at all?

    This is the certificate the sampled evidence kept failing to give cheaply. A guard that cannot
    be satisfied in SIGMA* means the rule can never fire, whatever the corpus shows - the
    hand-authored polite-address rule was measured applicable in 0 of 292 professional pairs, an
    expensive and contingent way to learn a static fact. A guard that is universal means the
    "condition" is not a condition and the rule is unguarded.

    Deliberately separate from analyze_cards: this query runs on the SOURCE alphabet, while the
    conflict machinery intersects DFAs from different cards and needs exactly one alphabet."""
    cache = dfa_cache if dfa_cache is not None else {}
    rows: list[dict] = []
    for card in cards:
        for i, cons in enumerate(getattr(card, "output_constraints", []) or []):
            if getattr(cons, "kind", "") != "source_conditional":
                continue
            guard = getattr(cons, "source_pattern", None)
            if not guard:
                rows.append({"card_id": card.id, "index": i, "guard": None,
                             "status": "no_explicit_guard",
                             "reason": "validator derives applicability from the constraint itself"})
                continue
            try:
                core, infix = normalize_anchor(guard)
                # DFA, not the NFA: emptiness/universality/witness queries are subset-construction
                # queries. This line used to be unreachable because every guard was refused for \b,
                # so the branch was never executed - implementing an assertion exposes dead code,
                # which is why the differential run below is part of the change.
                nfa = compile_pattern(core, alpha_src.with_sentinels, search=infix)
            except UnsupportedRegex as exc:
                rows.append({"card_id": card.id, "index": i, "guard": guard,
                             "status": "out_of_fragment", "reason": exc.reason})
                continue
            dfa = DFA(nfa, alpha_src.with_sentinels)
            if dfa.is_empty():
                rows.append({"card_id": card.id, "index": i, "guard": guard,
                             "status": "guard_unsatisfiable",
                             "reason": "no source string in SIGMA* triggers this rule: it can never "
                                       "apply, so it contributes neither reward nor penalty"})
            elif not dfa.overflow and dfa.universal():
                rows.append({"card_id": card.id, "index": i, "guard": guard,
                             "status": "guard_universal",
                             "reason": "every source string triggers it: the condition carries no "
                                       "information, the rule is effectively unguarded"})
            else:
                rows.append({"card_id": card.id, "index": i, "guard": guard, "status": "ok",
                             "witness": dfa.witness(), "n_states": len(dfa.states)})
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    return {"guards": len(rows), "by_status": counts, "rows": rows,
            "source_alphabet_size": len(alpha_src.chars)}


def _conjunction(dfas: list[DFA], cap_note: list[str]) -> DFA | None:
    if not dfas:
        return None
    acc = dfas[0]
    for d in dfas[1:]:
        acc = acc.intersect(d)
        if acc.overflow:
            cap_note.append("state-cap")
            return acc
    return acc


def _looks_like_code_predicate(pattern: str) -> bool:
    """A constraint VALUE that is source code, not a pattern (extraction artifact)."""
    return any(op in pattern for op in (" == ", " != ", ">= ", "<= ")) and not any(
        m in pattern for m in ("(", "[", "\\b", "^", "$"))


def _scope_of(facts: list[ConstraintFact]) -> tuple[str, list[str]]:
    """How a card's formalizable constraints compose into ONE language, if at all.

    The runtime verifier decides an anchored pattern like ^(dat|d')$ TOKEN-WISE: the sentence
    satisfies it if SOME token matches. So a card with two token-level constraints requires two
    (possibly different) tokens, which is a property of the SENTENCE, and the per-token languages
    must be lifted to Sigma* L Sigma* before they are combined. Intersecting the per-token
    languages directly was measured to manufacture false unsatisfiability: LB_b6ca111c6511
    (^(deei|d')$ and ^(deenen|den)$) was certified 'no translation can satisfy it' while the
    production verifier returns `satisfied` on real corpus sentences. A card whose constraint
    languages are ALL token-scoped is provably satisfiable when each is non-empty (concatenate
    one witness token per constraint), and pairs of such cards are provably co-satisfiable.
    Cards that mix token-scoped and whole-sentence constraints get no card-level certificate here.
    """
    formal = [f for f in facts if f.status in ("ok", "dead", "universal", "vacuous")
              and f.kind in ("must_include_regex", "must_exclude_regex")]
    if not formal:
        return "none", []
    levels = {f.level for f in formal}
    if levels == {"token"}:
        return "token_only", [f.card_id for f in formal]
    if "token" in levels:
        return "mixed", [f.card_id for f in formal]
    return "sentence_only", [f.card_id for f in formal]


def obligation_dfa(card, alpha: Alphabet, cache: dict[str, DFA], note: list[str]) -> DFA | None:
    parts: list[DFA] = []
    for i, cons in enumerate(card.output_constraints):
        d = cache.get(f"{card.id}#{i}")
        if d is None:
            continue
        if getattr(cons, "kind", "") == "must_exclude_regex":
            d = d.complement()
        parts.append(d)
    return _conjunction(parts, note)


def analyze_cards(cards, alpha: Alphabet) -> dict:
    cache: dict[str, DFA] = {}
    facts: list[ConstraintFact] = []
    obligations: dict[str, DFA] = {}
    notes: list[str] = []
    for card in cards:
        for i, cons in enumerate(card.output_constraints):
            facts.append(analyze_constraint(card.id, i, cons, alpha, cache))
        # Applicability predicates get the same treatment: a DEAD predicate means the rule can
        # never be in play (silently inert card); a UNIVERSAL one means applicability was never
        # actually restricted, i.e. abstention is a no-op and the old noise returns.
        for i, pred in enumerate(getattr(card, "applicability", []) or []):
            if getattr(pred, "kind", "") != "regex" or not getattr(pred, "pattern", None):
                continue
            pseudo = type("C", (), {})()
            pseudo.kind = "must_include_regex"
            pseudo.value = pred.pattern
            pseudo.level = getattr(pred, "level", "sentence")
            f = analyze_constraint(card.id, 1000 + i, pseudo, alpha, cache)
            f.kind = "applicability_regex"
            facts.append(f)
        ob = obligation_dfa(card, alpha, cache, notes)
        if ob is not None:
            obligations[card.id] = ob

    by_status = Counter(f.status for f in facts)
    dead_cards = sorted({f.card_id for f in facts if f.status == "dead"})
    vacuous_cards = sorted({f.card_id for f in facts if f.status == "vacuous"})
    universal_cards = sorted({f.card_id for f in facts if f.status == "universal"})
    out_of_fragment = sorted({f.card_id for f in facts if f.status == "out_of_fragment"})

    # Card-level certificates are only as good as the scope model. Split cards by how their
    # constraints compose, and withhold the ones this model cannot express.
    by_card_facts: dict[str, list[ConstraintFact]] = {}
    for f in facts:
        by_card_facts.setdefault(f.card_id, []).append(f)
    scope = {cid: _scope_of(fs)[0] for cid, fs in by_card_facts.items()}
    token_only = sorted(c for c, s in scope.items() if s == "token_only")
    mixed = sorted(c for c, s in scope.items() if s == "mixed")
    withheld = token_only + mixed
    token_witness: dict[str, str] = {}
    for cid in token_only:
        fs = [f for f in by_card_facts[cid] if f.kind == "must_include_regex"]
        if fs and all(f.status != "dead" for f in fs):
            token_witness[cid] = " ".join(
                str(f.witness) for f in fs if f.witness)[:120]
    for cid in withheld:
        obligations.pop(cid, None)

    unsat: list[dict] = []
    sat_witness: dict[str, str] = {}
    for cid, ob in obligations.items():
        if ob.is_empty():
            unsat.append({"card_id": cid, "why": "positives /\ not(exclusions) = empty in SIGMA*"})
        else:
            sat_witness[cid] = ob.witness()

    # pairwise conflicts, bounded to formalizable cards
    ids = sorted(obligations)
    conflicts: list[dict] = []
    budget = 4000
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if budget <= 0:
                break
            budget -= 1
            if obligations[ids[i]].is_empty() or obligations[ids[j]].is_empty():
                continue  # an unsatisfiable card conflicts with everything: reported separately
            inter = obligations[ids[i]].intersect(obligations[ids[j]])
            if not inter.overflow and inter.is_empty():
                conflicts.append({"cards": [ids[i], ids[j]],
                                  "why": "obligations cannot hold together in SIGMA*"})
        if budget <= 0:
            break

    reasons = Counter(f.reason for f in facts if f.status == "out_of_fragment")
    return {
        "alphabet_size": len(alpha.with_sentinels),
        "alphabet": "".join(alpha.with_sentinels).replace(START, "<^>").replace(END, "<$>"),
        "constraints": len(facts),
        "by_status": dict(by_status),
        "out_of_fragment_reasons": dict(reasons),
        "cards_dead": dead_cards,
        "cards_vacuous": vacuous_cards,
        "cards_universal": universal_cards,
        "cards_out_of_fragment": out_of_fragment,
        "cards_with_obligation": len(obligations),
        "obligation_scope": {
            "by_kind": dict(Counter(scope.values())),
            "token_only_cards": token_only,
            "mixed_scope_cards_withheld": mixed,
            "token_only_satisfiable_witnesses": token_witness,
            "note": ("token-scoped constraints are decided token-wise by the verifier (some token "
                     "matches), so per-token languages must be lifted to Sigma* L Sigma* before "
                     "they are combined; card-level satisfiability for token_only cards is proved "
                     "by concatenating one witness per constraint, and mixed-scope cards get no "
                     "card-level certificate in this model"),
        },
        "unsatisfiable_cards": unsat,
        "card_certificates_withheld_for_scope": sorted(withheld),
        "satisfiable_witnesses": sat_witness,
        "pair_conflicts": conflicts,
        "pair_conflicts_scope_note": ("computed over sentence-scoped cards only; two token_only "
                                      "cards are provably co-satisfiable (concatenate witnesses), "
                                      "and mixed-scope cards are excluded"),
        "pair_budget_used": 4000 - budget,
        "notes": notes,
        "facts": [asdict(f) for f in facts],
    }
