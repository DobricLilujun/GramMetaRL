import json
import re as _re
"""Word-boundary support in the formal regex fragment.

`\b` is what every source_conditional guard in the current card set is written with, so the whole
decidable-applicability layer was blocked on it. The tests below pin the two directions that matter:
a boundary must not be approximated away (an approximation makes a negative certificate wrong), and
the assertion must behave like Python's `re`, because `re` is the engine the production verifier uses.
"""
from grammetarl.formal.regex_dfa import (DFA, UnsupportedRegex, compile_pattern, is_word_sym,
                                         normalize_anchor)
from grammetarl.cards import load_cards
from pathlib import Path

# every literal used by a test string must be inside SIGMA, otherwise a failure is an alphabet
# artifact and not a boundary finding (the module docstring of test_p6_formal.py says the same)
AL = tuple(sorted(set("moreaxy thebigifthen most .,'0123456789"))) + ("\x00", "\x01")


def _dfa(pat: str, alpha=AL) -> DFA:
    core, infix = normalize_anchor(pat)
    return DFA(compile_pattern(core, alpha, search=infix), alpha)


def test_boundary_wrapped_word_is_a_word():
    d = _dfa(r"\bmore\b")
    assert d.accepts("more")
    assert d.accepts("a more x") and d.accepts("more.") and d.accepts(",more")
    # glued to letters on either side there is no boundary: this is the whole point
    assert not d.accepts("xmore")
    assert not d.accepts("morex")
    assert not d.accepts("moreover")


def test_boundary_is_not_dropped_or_made_a_literal():
    # \bx must not accept "ax": if the assertion were dropped, it would
    assert not _dfa(r"\bx").accepts("ax")
    assert _dfa(r"\bx").accepts(" x") and _dfa(r"\bx").accepts("x")
    # x\b must not accept "xa": if it were replaced by a literal space, it would
    assert not _dfa(r"x\b").accepts("xa")
    assert _dfa(r"x\b").accepts("x ") or _dfa(r"x\b").accepts("x")


def test_boundary_alone_compiles_and_its_emptiness_is_stated():
    d = _dfa(r"\b")
    # START is non-word, so a word-initial string has a boundary: the language is not empty
    assert not d.is_empty()
    assert d.accepts("a") and not d.accepts(" ")
    # doubled assertion at one adjacency: the condition is the same on both sides, so it is not a
    # contradiction. Python agrees, and Python is the engine the verifier uses.
    import re

    for s in ("x", "more", "a more", "more.", "x y", "xmore"):
        assert d.accepts(s) == bool(re.search(r"\b", s)), s
        assert _dfa(r"x\b\by").accepts(s) == bool(re.search(r"x\b\by", s)), s


def test_word_character_agrees_with_the_w_class():
    for c in "aé05_":
        assert is_word_sym(c), c
    for c in " .,'\x00\x01":
        assert not is_word_sym(c), c


def test_boundary_inside_a_class_is_refused_not_guessed():
    # inside a class Python reads \b as backspace; the finite alphabet has no backspace, so guessing
    # would silently change the pattern's language
    try:
        _dfa(r"[\b]")
    except UnsupportedRegex:
        return
    raise AssertionError("[\\b] must be reported out of fragment, not treated as a boundary")


def test_no_source_guard_is_blocked_by_word_boundary_anymore():
    """Before \\b was implemented, EVERY source_conditional guard in the current card set came back
    out_of_fragment. The claim being pinned here is the narrow one: \\b is no longer a blocker. The
    guards that still come back out_of_fragment do so because of negative lookahead (?! - a genuinely
    different gap, counted and reported rather than wished away."""
    cards = load_cards(str(Path(__file__).resolve().parents[1] / "data" / "rules"
                           / "mbg_cards_condv4.jsonl"))
    guards = [c.source_pattern for card in cards for c in (card.output_constraints or [])
              if getattr(c, "kind", "") == "source_conditional" and c.source_pattern]
    assert guards, "the card set carries source guards; if it does not, this test is vacuous"
    still_blocked = []
    for g in guards:
        core, infix = normalize_anchor(g)
        try:
            compile_pattern(core, AL, search=infix)
        except UnsupportedRegex as exc:
            still_blocked.append((g, exc.reason))
    # the narrow claim: nothing is refused because of \b any more
    boundary_blocked = [b for b in still_blocked if "boundary" in b[1]]
    assert not boundary_blocked, boundary_blocked
    # The honest remainder is named, not hidden. After \b the holdout was lookaround; implementing
    # (?! / (?= closed it, so the contract NOW is: no guard in the current set is refused at all.
    # If a future card introduces lookbehind, backreferences or a nested assertion, it lands here
    # with a named reason instead of silently becoming an unguarded rule.
    assert not still_blocked, [b[1] for b in still_blocked]


def test_nfa_and_dfa_agree_on_boundary_languages():
    """Two engines, one language: the emptiness queries run on the DFA, spot checks on the NFA."""
    from grammetarl.formal.regex_dfa import compile_pattern as cp
    for pat in (r"\bmore\b", r"\bx", r"x\b", r"\b(more|most)\b"):
        core, infix = normalize_anchor(pat)
        nfa = cp(core, AL, search=infix)
        dfa = DFA(nfa, AL)
        for s in ("more", "xmore", "morex", "a more x", "more.", "x", "ax", "xa", "most the"):
            assert nfa.accepts(s) == dfa.accepts(s), (pat, s)


def test_non_capturing_groups_parse_and_lookaround_support_is_bounded():
    """A second defect surfaced while implementing \\b: `(?:` was refused because the parser tested
    `self.pat.startswith("?")` (the whole pattern) instead of the character at the cursor, and on the
    rare pattern where the test passed, the cursor left ":" to be parsed as a literal.

    Lookahead is now SUPPORTED (tests/test_formal_lookahead.py pins its semantics against re); what
    must still be refused by name is what the fragment cannot resolve: lookbehind (needs a left
    context the automaton does not carry) and anchors or nested assertions inside a sub-pattern."""
    # literals stay inside SIGMA: a missing character would make a rejection an alphabet artifact
    d = _dfa(r"(?:mo|re)")
    assert d.accepts("mo") and d.accepts("re") and d.accepts("x re x")
    assert not d.accepts("mr") and not d.accepts(":mo")
    for pat in (r"(?=a)b", r"(?!a)bc"):        # compiled, and correct on the tested points
        d = _dfa(pat)
        assert d.accepts("b") == bool(_re.search(pat, "b")), pat
        assert d.accepts("ab") == bool(_re.search(pat, "ab")), pat
    for pat in (r"(?<=a)b", r"(?<!a)b", r"(?!x(?!y)z)", r"(?!^x)ab", r"(?=y$)ab"):
        try:
            _dfa(pat)
        except UnsupportedRegex:
            continue
        raise AssertionError(f"{pat} must be reported out of fragment, not compiled")


def test_plus_is_not_star():
    """Found while implementing \\b: the postfix `+` added both eps directions, which makes the atom
    optional, so `x+` accepted the empty word under fullmatch. A one-sided loop is `+`."""
    import re

    alpha = ("x", "y", " ", "\x00", "\x01")
    plus = DFA(compile_pattern("x+", alpha, search=False), alpha)
    star = DFA(compile_pattern("x*", alpha, search=False), alpha)
    assert not plus.accepts("") and bool(re.fullmatch("x+", "") is None)
    assert plus.accepts("x") and plus.accepts("xx")
    assert star.accepts("") and star.accepts("xx")
    # and the two languages really differ
    assert plus.accepts("x") == star.accepts("x")
    assert plus.accepts("") != star.accepts("")


def test_the_formal_quarantine_is_empty_because_the_certificates_were_retracted():
    """Post-retraction contract (main evidence section 29).

    The three 'provably unsatisfiable' cards turned out to be three bugs in our own scope model, a raw
    anchor compile and a data defect, so the decidable layer now certifies NOTHING and the filter
    removes nothing. This test pins that state on purpose: anything that starts removing cards again
    must be a real sound certificate or fail here. It also pins the hazard - `formal_clean.jsonl` is
    now a copy of the input, and this evidence file must never be wired into a reward run (main's
    loader refuses an evidence file with zero measured removals for exactly this reason).
    """
    from pathlib import Path

    from grammetarl.cards import load_cards
    from grammetarl.formal.admission import reward_active
    from grammetarl.formal.card_analysis import build_alphabet

    root = Path(__file__).resolve().parents[1]
    clean = root / "data" / "rules" / "mbg_cards_condv4_formal_clean.jsonl"
    ev = root / "artifacts" / "audit" / "formal_quarantine.json"
    assert clean.exists() and ev.exists(), "run scripts/quarantine_unsatisfiable_cards.py"
    d = json.loads(ev.read_text("utf-8"))
    assert d["removed_for_decidable_defect"] == [], (
        "the decidable layer re-certified unsatisfiability: replay it against the production "
        "verifier - the filter aborts unless the corpus agrees, and it is the corpus replay that "
        "contradicted the original certificates")
    assert d["cards_out"] == d["cards_in"] == 95
    cards = load_cards(str(clean))
    assert len(cards) == 95, "the 'clean' file is a copy now; do not treat it as a filtered set"
    alpha = build_alphabet([root / "data" / "external" / "pairs_en_lb.jsonl"], max_chars=90)
    _active, q = reward_active(cards, alpha)
    hard = [x for x in q
            if any("unsatisfiable in SIGMA*" in r or "pattern dead" in r for r in x["reasons"])]
    assert not hard, [x["card_id"] for x in hard]
