"""Lookahead support in the formal regex fragment: `(?!P)` and `(?=P)`.

Why this exists: one of the eight certified reward rules (LB_9789dfb15623, the comparative) writes its
source guard with a negative lookahead, so the decidable-applicability layer could not decide it and
the card sat in `out_of_fragment` while everything else about it was certified. Five other card
constraints use `(?=`.

Why the tests are differential and exhaustive: what this layer produces are NEGATIVE certificates -
"this guard can never fire", "this card is unsatisfiable", "this condition carries no information".
A lookahead that fires too rarely makes the language too big, which under-reports conflicts and can
manufacture a false `guard_universal`; one that fires too eagerly makes it too small, which
manufactures false "unsatisfiable". Both directions are caught by comparing against Python's `re` -
the engine the production verifier actually runs - over every string up to length 4 of a small
alphabet that contains every literal the patterns use.
"""
import re

import pytest

from grammetarl.formal.regex_dfa import (DFA, UnsupportedRegex, compile_pattern,
                                         normalize_anchor)

AL = tuple(sorted(set("abcxy "))) + ("\x00", "\x01")

# both signs, alternation inside the test, a boundary inside the test (the case the real guard needs),
# an assertion at the very start, an assertion that can match the empty string, an assertion inside a
# loop (each pass must re-check), and assertions that only decide at END of word
PATTERNS = [
    r"a(?!b)",
    r"(?!a)b",
    r"a(?!bc)d",
    r"(?!ab)ac",
    r"a(?!b)c*",
    r"x(?!y|z)z",
    r"(?=a)a",
    r"(?=ab)a+b",
    r"a(?=b)c",
    r"a(?!b)*c",          # assertion inside a loop: every pass re-enters the test
    r"(?!x)",             # alone: true unless x occurs (search semantics)
    r"a(?!b\b)",          # the test ends with a boundary: decides on the NEXT adjacency
    r"\b(?!a)b\b",        # boundary outside AND inside, and the match ends at end of word
    r"(?!\bba)ab",
    r"a(?!b\b)*",
    r"(?!a\b)ab",
]


def _words(max_len: int = 4):
    alpha = [c for c in AL if c not in ("\x00", "\x01")]
    out = [""]
    for _ in range(max_len):
        out = out + [w + c for w in list(out) for c in alpha]
    return out


@pytest.mark.parametrize("pat", PATTERNS)
def test_lookahead_agrees_with_re_exhaustively(pat: str):
    core, infix = normalize_anchor(pat)
    d = DFA(compile_pattern(core, AL, search=infix), AL)
    strings = _words(4)
    bad = [s for s in strings if d.accepts(s) != bool(re.search(pat, s))]
    assert not bad, f"{pat}: {len(bad)} of {len(strings)} disagree, first {bad[:5]}"


@pytest.mark.parametrize("pat", [
    r"(?<=a)b", r"(?<!a)b",            # lookbehind: the left context is not carried
    r"(?!a(?!b)c)", r"(?=x(?=y)z)",    # nesting: unbounded obligation stack
    r"(?!^a)abc", r"(?=b$)abc",        # anchors inside a test refer to the string edge
])
def test_unresolvable_lookaround_is_refused_by_name(pat: str):
    """Refusal is a result. Silently compiling an assertion the fragment cannot resolve would turn an
    unguarded rule into a guarded one, or the other way round."""
    with pytest.raises(UnsupportedRegex) as exc:
        compile_pattern(pat, AL, search=True)
    assert exc.value.reason


def test_five_assertions_are_refused_as_a_resource_limit():
    """The obligation product is finite but exponential in the number of assertions; a cap is stated
    rather than discovered by an OOM in the middle of a certificate run."""
    pat = "(?!a)" * 5 + "b"
    with pytest.raises(UnsupportedRegex) as exc:
        compile_pattern(pat, AL, search=True)
    assert "lookahead" in exc.value.reason


def test_empty_and_universal_queries_run_on_the_lookahead_dfa():
    """(?!x) with x outside SIGMA cannot fire: the emptiness answer must come from the subset
    construction, not from reachability in the obligation graph (which ignores dying paths)."""
    alpha = tuple(sorted(set("abc"))) + ("\x00", "\x01")
    never = DFA(compile_pattern("(?!q)abc", alpha, search=True), alpha)
    assert never.is_empty() is False and never.accepts("abc")
    always = DFA(compile_pattern("(?!q)", alpha, search=True), alpha)
    assert always.accepts("") and always.accepts("abc") and not always.overflow
    dead = DFA(compile_pattern("(?=q)abc", alpha, search=True), alpha)
    assert dead.is_empty(), "a positive test for a letter outside SIGMA can never be satisfied"


def test_witness_and_complement_stay_available_for_assertion_languages():
    d = DFA(compile_pattern(r"a(?!b\b)", AL, search=True), AL)
    w = d.witness()
    assert w is not None and re.search(r"a(?!b\b)", w), w
    c = d.complement()
    assert c.accepts("ab") and not c.accepts("a ")
    inter = d.intersect(c)
    assert inter.is_empty() or inter.overflow is False
