r"""Finite-alphabet automata semantics for the compiled card-constraint fragment.

Why this module exists
----------------------
The regex verifier is measurably noisy: on 48k real en->lb pairs, 85.2% of retrieved-rule checks
failed and 34,725 must_exclude checks were *vacuous* (the pattern matched nothing, so the "pass"
proved nothing). String-by-string testing cannot tell us whether a constraint is dead, always
true, or jointly unsatisfiable with another constraint. Automata can, and they do it offline,
once per card.

Guarantee directions are stated explicitly:
  * "a witness exists"            -> absolute; the witness string is returned
  * "no match / unsatisfiable"    -> relative to SIGMA*, a bounded model over a corpus-derived
                                     finite alphabet (documented, not a universe-wide proof)

Supported fragment (everything else is reported by construct name and demoted, never silently
formalized): literals, escapes, [.], [^], ( ), (?: ), |, *, +, ?, {n}, {n,m}, ^, $, \d \w \s.
Unsupported: (?= (?! (?<= (?<! backreferences \B.

\b IS supported and is resolved in the automaton, not by approximation: a boundary edge may be
crossed only when the adjacency on its two sides really differs in word-ness, using the same
word-character definition \w uses over the finite alphabet. An approximation here would make an
unsatisfiability verdict wrong, which is the only thing this layer exists to deliver.
"""
from __future__ import annotations

import random
import re as _re
from collections import deque
from dataclasses import dataclass, field

START = "\x00"   # boundary sentinel standing for re's ^
END = "\x01"     # boundary sentinel standing for re's $
BOUNDARY = "\x02"  # not an input symbol: a zero-width word-boundary edge in the NFA
MARK = "\x03"       # prefix of a zero-width lookahead edge: MARK + str(la_id)

# (?! and (?= ARE supported (see LookaheadNFA). What remains unsupported is reported by construct
# name and demoted, never silently formalized.
UNSUPPORTED_MARKERS = ("(?<=", "(?<!", r"\B", r"\g<", r"\1", r"\2", r"\3")
# Inside a lookahead sub-pattern a further assertion or a string anchor cannot be resolved: the
# assertion's left context is the enclosing position, and ^/$ refer to the STRING edge, which the
# sub-automaton never consumes. Refusing is sound; approximating would manufacture a certificate.
NESTED_UNSUPPORTED = ("(?=", "(?!", "(?<=", "(?<!", "^", "$")
MAX_LOOKAHEADS = 4
DIGITS = "0123456789"
WS = " \t\n"


def is_word_sym(c: str) -> bool:
    """Word character, defined exactly as \\w is defined below (alnum plus underscore over the
    finite alphabet). START/END are control sentinels, hence non-word, which matches re: a word
    char adjacent to the string edge IS a boundary because the edge itself is not a word char."""
    return c.isalnum() or c == "_"


class UnsupportedRegex(Exception):
    def __init__(self, reason: str, pattern: str):
        super().__init__(f"{reason}: {pattern!r}")
        self.reason = reason
        self.pattern = pattern


@dataclass(slots=True)
class NFAState:
    edges: dict[str, set[int]] = field(default_factory=dict)
    eps: set[int] = field(default_factory=set)
    final: bool = False


class NFA:
    def __init__(self) -> None:
        self.states: list[NFAState] = [NFAState()]
        # la_id -> (sign, sub-NFA); sign -1 = negative lookahead (?! , +1 = positive (?=
        self.lookaheads: dict[int, tuple[int, "NFA"]] = {}

    def clone(self) -> "NFA":
        """Index-preserving copy, including the lookahead registry.

        Two ad-hoc copies used to exist (_reroot and the token-level wrapper); a copy that drops the
        registry silently turns a guarded pattern into an unguarded one, so copying is one function."""
        out = NFA()
        out.states = [NFAState(final=st.final,
                               eps=set(st.eps),
                               edges={c: set(ts) for c, ts in st.edges.items()})
                      for st in self.states]
        out.lookaheads = dict(self.lookaheads)
        return out

    def new(self, final: bool = False) -> int:
        self.states.append(NFAState(final=final))
        return len(self.states) - 1

    def closure(self, states: set[int], prev_word: bool | None = None,
                next_word: bool | None = None) -> set[int]:
        """Epsilon closure. A BOUNDARY edge is crossed only when the adjacency either side of it
        differs in word-ness; when either side is unknown the edge is NOT crossed, which is what
        makes a trailing \b fail exactly as re's does."""
        cross = prev_word is not None and next_word is not None and prev_word != next_word
        out, stack = set(states), list(states)
        while stack:
            st = self.states[stack.pop()]
            for t in st.eps | (st.edges.get(BOUNDARY, set()) if cross else set()):
                if t not in out:
                    out.add(t)
                    stack.append(t)
        return out

    def raw_step(self, states: set[int], c: str) -> set[int]:
        nxt: set[int] = set()
        for s in states:
            nxt |= self.states[s].edges.get(c, set())
        return nxt

    def step(self, states: set[int], c: str, prev_word: bool = False) -> set[int]:
        """Consume one symbol. A boundary that sits between the previous symbol and this one is
        resolved BEFORE the symbol is consumed (its condition is that adjacency), and any boundary
        left pending afterwards waits for the next symbol."""
        opened = self.closure(states, prev_word, is_word_sym(c))
        return self.closure(self.raw_step(opened, c))

    def final_states(self, states: set[int], prev_word: bool) -> bool:
        """Finality at END of word: END is a non-word right context, exactly like re's $ adjacency,
        which is what lets a trailing \b close."""
        return any(self.states[s].final for s in self.closure(states, prev_word, False))

    def accepts(self, word: str) -> bool:
        cur = self.closure({0})
        prev = False                      # the START sentinel is non-word
        for c in word:
            cur = self.step(cur, c, prev)
            if not cur:
                return False
            prev = is_word_sym(c)
        return self.final_states(cur, prev)

    def is_empty(self) -> bool:
        seen, stack = set(), [0]
        while stack:
            s = stack.pop()
            if s in seen:
                continue
            seen.add(s)
            if self.states[s].final:
                return False
            for nxt in self.states[s].edges.values():
                stack.extend(nxt)
            stack.extend(self.states[s].eps)
        return True

    def shortest_word(self, cap: int = 200) -> str | None:
        start = self.closure({0})
        q, seen = deque([(start, "")]), {frozenset(start)}
        while q:
            cur, w = q.popleft()
            if any(self.states[s].final for s in cur):
                return w
            if len(w) >= cap:
                continue
            for s in cur:
                for c, nxt in self.states[s].edges.items():
                    if c == BOUNDARY or c.startswith(MARK):
                        continue          # zero-width: never part of the witness word
                    got = self.closure(nxt)
                    key = frozenset(got)
                    if got and key not in seen:
                        seen.add(key)
                        q.append((got, w + c))
        return None


class LookaheadNFA(NFA):
    """NFA with lookahead assertions resolved by carrying the assertion's progress in the state.

    Why the obligation has to live in the state identity
    ---------------------------------------------------
    A lookahead tests the REMAINDER of the word, so it cannot be compiled into a plain state graph:
    at the moment the assertion is passed we do not know yet whether the sub-pattern will match.
    The progress therefore travels with the state, exactly as word-ness travels with a DFA state for
    \b. It is resolved here - one closure/raw_step/final_states implementation - so that every
    decision procedure (subset construction, complement, intersection, emptiness, witness, and the
    Lean export that consumes them) stays shared with the non-lookahead path. A parallel
    implementation would drift, and a drifting certificate is worse than no certificate.

    A state is (base state, obligations, pw):
      obligations  frozenset of (la_id, sub-state-set) for assertions entered but not yet decided;
      pw           word-ness of the symbol just consumed (False at the start of the word).
    pw is not redundant: an assertion's own \b edges depend on the adjacency on their LEFT, and the
    closure called after consuming a symbol is handed prev_word=None, so the left context has to
    travel with the state.

    Direction of error if this is wrong: a negative assertion that never fires makes the language
    TOO BIG, which under-states conflicts and can manufacture a false "guard_universal" verdict
    (complement of a too-big language is too small). A positive assertion that fires too easily
    makes it TOO SMALL, which manufactures false "unsatisfiable" certificates. Both directions are
    tested against Python re in scripts/wordboundary_differential.py.
    """

    def __init__(self, base: NFA, alphabet: tuple[str, ...]) -> None:
        super().__init__()
        self.base = base
        self.alphabet = alphabet
        self.lookaheads = dict(base.lookaheads)
        self.states = base.states          # introspection only; ids below are pair ids
        self._marks: dict[int, list[tuple[int, int]]] = {}
        for q, st in enumerate(base.states):
            for key, ts in st.edges.items():
                if key.startswith(MARK):
                    lid = int(key[len(MARK):])
                    self._marks.setdefault(q, []).extend((lid, t) for t in ts)
        self._pid: dict[tuple[int, frozenset, bool], int] = {}
        self._key: list[tuple[int, frozenset, bool]] = []
        self._id((0, frozenset(), False))   # state 0, as every consumer assumes

    def _id(self, key: tuple[int, frozenset, bool]) -> int:
        pid = self._pid.get(key)
        if pid is None:
            pid = len(self._key)
            self._pid[key] = pid
            self._key.append(key)
        return pid

    # --- assertion mechanics --------------------------------------------------
    def _spawn(self, ob: frozenset, la_id: int, pw: bool, next_word: bool | None):
        """Enter an assertion. Returns the new obligation set, or None when the path is dead."""
        sign, sub = self.lookaheads[la_id]
        start = frozenset(sub.closure({0}, pw, next_word))
        if any(sub.states[s].final for s in start):
            # the assertion already matches (empty or zero-width form): a negative one kills the
            # path here; a positive one is simply satisfied and leaves no obligation behind
            return ob if sign > 0 else None
        return ob | {(la_id, start)}

    def _settle(self, ob: frozenset, pw: bool, next_word: bool | None):
        """Resolve every open assertion against the adjacency (pw, next_word).

        This is where a match that ENDS exactly at the current position is noticed: for a sub-pattern
        ending in \b the final state is reached only once the right-hand adjacency is known, so the
        test has to happen before the next symbol is consumed, not after."""
        out: set[tuple[int, frozenset[int]]] = set()
        for la_id, sset in ob:
            sign, sub = self.lookaheads[la_id]
            opened = frozenset(sub.closure(set(sset), pw, next_word))
            if any(sub.states[s].final for s in opened):
                if sign < 0:
                    return None           # negative assertion violated: this path dies
                continue                  # positive assertion satisfied
            if not opened:
                if sign > 0:
                    return None           # positive assertion can never be satisfied
                continue                  # negative can never fire: satisfied by absence
            out.add((la_id, opened))
        return frozenset(out)

    # --- NFA interface --------------------------------------------------------
    def closure(self, states, prev_word: bool | None = None,
                next_word: bool | None = None) -> set[int]:
        """Epsilon closure, settling every open assertion at the position first.

        Settling here is what catches an assertion whose sub-pattern ENDS at this position: for a
        sub-pattern ending in \b the final state only appears once the right-hand adjacency is known,
        which is exactly the (pw, next_word) pair the caller passes in the pre-consume closure.
        A pair whose negative assertion fires is dropped - that path dies."""
        out: set[int] = set()
        stack: list[int] = []
        for pid in states:
            q, ob, pw = self._key[pid]
            ob2 = self._settle(ob, pw, next_word)
            if ob2 is None:
                continue
            np = pid if ob2 == ob else self._id((q, ob2, pw))
            if np not in out:
                out.add(np)
                stack.append(np)
        while stack:
            pid = stack.pop()
            q, ob, pw = self._key[pid]
            bst = self.base.states[q]
            for t in bst.eps:
                np = self._id((t, ob, pw))
                if np not in out:
                    out.add(np)
                    stack.append(np)
            for la_id, t in self._marks.get(q, ()):
                ob2 = self._spawn(ob, la_id, pw, next_word)
                if ob2 is None:
                    continue
                np = self._id((t, ob2, pw))
                if np not in out:
                    out.add(np)
                    stack.append(np)
            if next_word is not None and pw != next_word:
                for t in bst.edges.get(BOUNDARY, set()):
                    np = self._id((t, ob, pw))
                    if np not in out:
                        out.add(np)
                        stack.append(np)
        return out

    def raw_step(self, states: set[int], c: str) -> set[int]:
        w = is_word_sym(c)
        nxt: set[int] = set()
        for pid in states:
            q, ob, pw = self._key[pid]
            ob2: set[tuple[int, frozenset[int]]] = set()
            dead = False
            for la_id, sset in ob:
                sign, sub = self.lookaheads[la_id]
                adv = frozenset(sub.closure(sub.raw_step(set(sset), c)))
                if not adv:
                    if sign > 0:
                        dead = True
                        break
                    continue
                ob2.add((la_id, adv))
            if dead:
                continue
            for t in self.base.states[q].edges.get(c, set()):
                nxt.add(self._id((t, frozenset(ob2), w)))
        return nxt

    def final_states(self, states: set[int], prev_word: bool) -> bool:
        # close with END as a non-word RIGHT CONTEXT first: that is what lets a trailing \b of the
        # outer pattern - and of an assertion's sub-pattern - close at end of word. Skipping the
        # closure made `\b(?!a)b\b` reject the word "b", which re.search accepts.
        for pid in self.closure(states, prev_word, False):
            q, ob, pw = self._key[pid]
            if not self.base.states[q].final:
                continue
            ok = True
            for la_id, sset in ob:
                sign, sub = self.lookaheads[la_id]
                hit = any(sub.states[s].final for s in sub.closure(set(sset), pw, False))
                if hit != (sign > 0):
                    ok = False
                    break
            if ok:
                return True
        return False

    # emptiness/witness go through the subset construction, not the pair graph: reachability in the
    # pair graph ignores assertions that die, which would make a language look non-empty.
    def is_empty(self) -> bool:
        return DFA(self, self.alphabet).is_empty()

    def shortest_word(self, cap: int = 200) -> str | None:
        return DFA(self, self.alphabet).witness(cap)


class DFA:
    """Subset construction over a fixed finite alphabet; a dead state is implicit.

    A DFA state is a pair (frozenset of NFA states, word-ness of the symbol just consumed), because a
    word boundary is a property of an ADJACENCY: the same NFA-state set reached after a word character
    and after a non-word character can take different boundary edges. Forgetting that bit would make
    the automaton accept strings the pattern does not match, and an unsatisfiability verdict built on
    it would be wrong in the direction that matters.
    """

    def __init__(self, nfa: NFA, alphabet: tuple[str, ...], cap: int = 60000):
        self.alphabet = alphabet
        self.cap = cap
        self.trans: dict[tuple[frozenset[int], str], frozenset[int]] = {}
        self.states: set[frozenset[int]] = set()
        self.finals: set[frozenset[int]] = set()
        self.overflow = False
        DEAD = (frozenset(), False)
        start = frozenset(nfa.closure({0}))
        self.start = (start, False) if start else DEAD     # START sentinel is non-word
        self.states.add(self.start)
        if nfa.final_states(start, False):
            self.finals.add(self.start)
        q = [self.start]
        while q:
            cur = q.pop()
            if not cur[0]:
                continue
            for c in alphabet:
                opened = frozenset(nfa.closure(set(cur[0]), cur[1], is_word_sym(c)))
                nxt = frozenset(nfa.closure(nfa.raw_step(opened, c)))
                got = (nxt, is_word_sym(c))
                self.trans[(cur, c)] = got
                if nxt and got not in self.states:
                    if len(self.states) >= cap:
                        self.overflow = True
                        return
                    self.states.add(got)
                    if nfa.final_states(nxt, is_word_sym(c)):
                        self.finals.add(got)
                    q.append(got)

    # --- queries ---------------------------------------------------------------
    def accepts(self, word: str) -> bool:
        cur = self.start
        for c in word:
            cur = self.trans.get((cur, c), (frozenset(), False))
            if not cur[0]:
                return False
        return cur in self.finals

    def is_empty(self) -> bool:
        seen, q = {self.start}, [self.start]
        while q:
            cur = q.pop()
            if cur in self.finals:
                return False
            for c in self.alphabet:
                nxt = self.trans.get((cur, c), (frozenset(), False))
                if nxt[0] and nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)
        return True

    def witness(self, cap: int = 80) -> str | None:
        q, seen = deque([(self.start, "")]), {self.start}
        while q:
            cur, w = q.popleft()
            if cur in self.finals:
                return w
            if len(w) >= cap:
                continue
            for c in self.alphabet:
                nxt = self.trans.get((cur, c), (frozenset(), False))
                if nxt[0] and nxt not in seen:
                    seen.add(nxt)
                    q.append((nxt, w + c))
        return None

    def complement(self) -> "DFA":
        """Complement over the same finite alphabet, using the implicit dead state."""
        out = DFA.__new__(DFA)
        out.alphabet, out.cap, out.overflow = self.alphabet, self.cap, self.overflow
        out.trans = dict(self.trans)
        out.states = set(self.states) | {(frozenset(), False)}
        out.start = self.start
        out.finals = {s for s in out.states if s not in self.finals}
        for s in out.states:
            for c in self.alphabet:
                out.trans.setdefault((s, c), (frozenset(), False))
        return out

    def intersect(self, other: "DFA") -> "DFA":
        assert self.alphabet == other.alphabet, "conflict queries need one alphabet"
        out = DFA.__new__(DFA)
        out.alphabet, out.cap = self.alphabet, self.cap
        out.overflow = self.overflow or other.overflow
        out.trans, out.states, out.finals = {}, set(), set()
        out.start = (self.start, other.start)
        out.states.add(out.start)
        if self.start in self.finals and other.start in other.finals:
            out.finals.add(out.start)
        q = [out.start]
        while q:
            cur = q.pop()
            a, b = cur
            for c in self.alphabet:
                na = self.trans.get((a, c), (frozenset(), False))
                nb = other.trans.get((b, c), (frozenset(), False))
                if not (na[0] and nb[0]):
                    continue
                nxt = (na, nb)
                out.trans[(cur, c)] = nxt
                if nxt not in out.states:
                    if len(out.states) >= self.cap:
                        out.overflow = True
                        return out
                    out.states.add(nxt)
                    if na in self.finals and nb in other.finals:
                        out.finals.add(nxt)
                    q.append(nxt)
        return out

    def universal(self) -> bool:
        return self.complement().is_empty()

    def random_word(self, rng: random.Random, lo: int = 1, hi: int = 14) -> str:
        pool = [c for c in self.alphabet if c not in (START, END)] or list(self.alphabet)
        return "".join(rng.choice(pool) for _ in range(rng.randint(lo, hi)))


class RegexCompiler:
    """Recursive-descent regex -> NFA over a fixed finite alphabet.

    `.` and negated classes are resolved against `alphabet` (finite model).
    `^`/`$` become the boundary sentinels; unanchored patterns are wrapped in alphabet*,
    matching re.search semantics rather than re.fullmatch.
    """

    def __init__(self, alphabet: tuple[str, ...]):
        self.alphabet = alphabet
        self.i = 0
        self.pat = ""

    def compile(self, pattern: str, search: bool = True) -> NFA:
        nfa = self._plain(pattern, search)
        if nfa.lookaheads:
            # Assertions are resolved by folding their progress into the state identity, after the
            # re-rooting (which is index arithmetic on a plain graph) and before anything queries the
            # automaton: wrapping late keeps the plain-NFA paths byte-identical for patterns that
            # have no assertion at all.
            nfa = LookaheadNFA(nfa, self.alphabet)
        return nfa

    def _plain(self, pattern: str, search: bool = True) -> NFA:
        """Compile to a plain NFA, with assertions left as zero-width MARK edges.

        Split from compile() because the token-level wrapper below has to copy the graph by index
        before any assertion is resolved: wrapping a LookaheadNFA and then copying `states` would
        copy the base graph under pair ids, which is a different automaton."""
        for bad in UNSUPPORTED_MARKERS:
            if bad in pattern:
                raise UnsupportedRegex(f"construct {bad}", pattern)
        self.pat, self.i = pattern, 0
        nfa, s, e = self._alt(NFA())
        if search:
            s0, e0 = nfa.new(), nfa.new(final=True)
            nfa.states[s0].eps.add(s)
            nfa.states[e].eps.add(e0)
            for c in self.alphabet:
                if c in (START, END):
                    continue
                nfa.states[s0].edges.setdefault(c, set()).add(s0)
                # the suffix loop must be a loop: the accepting state has to consume every remaining
                # symbol, not just one. It used to carry only an eps self-loop, which made every
                # search-mode language too small (measured: "more" rejected "morexx" while re.search
                # accepts), and a too-small language turns a satisfiable constraint into a false
                # "unsatisfiable" certificate.
                nfa.states[e].edges.setdefault(c, set()).add(e0)
                nfa.states[e0].edges.setdefault(c, set()).add(e0)
            nfa.states[s0].final = False
            return self._reroot(nfa, s0, e0)
        # Non-search (fullmatch) path: mark the terminal accepting, then re-root. Both steps are
        # load-bearing: without the final mark every anchored pattern looks empty, and NFA()
        # reserves state 0 so the real start would otherwise be unreachable.
        nfa.states[e].final = True
        return self._reroot(nfa, s, e)

    def _reroot(self, nfa: NFA, start: int, end: int) -> NFA:
        """Copy the automaton so that `start` becomes state 0 (invariant used everywhere)."""
        order = [start] + [s for s in range(len(nfa.states)) if s != start]
        idx = {s: k for k, s in enumerate(order)}
        out = NFA()
        out.states = [NFAState(final=nfa.states[s].final) for s in order]
        out.lookaheads = dict(nfa.lookaheads)
        for k, s in enumerate(order):
            out.states[k].eps = {idx[t] for t in nfa.states[s].eps}
            for c, ts in nfa.states[s].edges.items():
                out.states[k].edges[c] = {idx[t] for t in ts}
        return out

    # --- grammar ---------------------------------------------------------------
    def _peek(self) -> str | None:
        return self.pat[self.i] if self.i < len(self.pat) else None

    def _alt(self, nfa: NFA) -> tuple[NFA, int, int]:
        s, e = nfa.new(), nfa.new()
        nfa, branch_s, branch_e = self._cat(nfa)
        nfa.states[s].eps.add(branch_s)
        nfa.states[branch_e].eps.add(e)
        while self._peek() == "|":
            self.i += 1
            nfa, bs, be = self._cat(nfa)
            nfa.states[s].eps.add(bs)
            nfa.states[be].eps.add(e)
        return nfa, s, e

    def _cat(self, nfa: NFA) -> tuple[NFA, int, int]:
        s = None
        e = None
        while self.i < len(self.pat) and self._peek() not in ("|", ")"):
            nfa, ns, ne = self._postfix(nfa)
            if s is None:
                s, e = ns, ne
            else:
                nfa.states[e].eps.add(ns)
                e = ne
        if s is None:
            s = nfa.new()
            e = s
            nfa.states[s].final = False
        return nfa, s, e

    def _postfix(self, nfa: NFA) -> tuple[NFA, int, int]:
        atom_start = self.i
        nfa, s, e = self._atom(nfa)
        atom_end = self.i
        while self._peek() in ("*", "+", "?", "{"):
            op = self.pat[self.i]
            if op == "{":
                m = _re.match(r"\{(\d+)(?:,(\d*))?\}", self.pat[self.i:])
                if not m:
                    raise UnsupportedRegex("bad {n,m}", self.pat)
                lo = int(m.group(1))
                hi = int(m.group(2)) if m.group(2) not in (None, "") else lo
                if m.group(2) == "":
                    hi = lo + 4  # open-ended star bounded for the finite model
                self.i += m.end()
                return self._bounded(nfa, s, e, lo, hi, self.pat[atom_start:atom_end])
            self.i += 1
            if op == "?":
                nfa.states[s].eps.add(e)
            elif op == "*":
                nfa.states[e].eps.add(s)
                nfa.states[s].eps.add(e)
                s2, e2 = nfa.new(), nfa.new(final=False)
                nfa.states[s2].eps.add(s)
                nfa.states[e].eps.add(e2)
                s, e = s2, e2
            elif op == "+":
                # One-way loop back. The reverse eps (s -> e) that the star branch needs would make
                # the atom optional, and `+` was in fact implemented as `*`: measured, x+ accepted the
                # empty word under fullmatch while re.fullmatch("x+", "") does not match.
                nfa.states[e].eps.add(s)
        return nfa, s, e

    def _bounded(self, nfa: NFA, s: int, e: int, lo: int, hi: int,
                 atom_src: str) -> tuple[NFA, int, int]:
        """Expand x{lo,hi} by compiling the atom text `hi` times (hi is finite by construction).

        Re-compiling the source text is deliberately simpler and safer than graph copying:
        every copy is a fresh, independent fragment, so epsilon closure cannot leak between
        repetitions.
        """
        fin = nfa.new()
        start = nfa.new()
        prev = start
        for k in range(max(hi, 1)):
            if k >= lo:  # after k completed copies we may stop early
                nfa.states[prev].eps.add(fin)
            sub = RegexCompiler(self.alphabet)
            for bad in UNSUPPORTED_MARKERS:
                if bad in atom_src:
                    raise UnsupportedRegex(f"construct {bad}", atom_src)
            sub.pat, sub.i = atom_src, 0
            sub_nfa, ss, se = sub._alt(NFA())
            base = len(nfa.states)
            for st in sub_nfa.states:
                nfa.states.append(NFAState(final=False))
            for k2, st in enumerate(sub_nfa.states):
                nfa.states[base + k2].eps = {base + t for t in st.eps}
                for c, ts in st.edges.items():
                    if c.startswith(MARK):
                        continue      # re-keyed below: each repetition gets its own assertion id
                    nfa.states[base + k2].edges[c] = {base + t for t in ts}
            remap: dict[int, int] = {}
            for sid, val in sub_nfa.lookaheads.items():
                nid = len(nfa.lookaheads)
                nfa.lookaheads[nid] = val
                remap[sid] = nid
            for k2, st in enumerate(sub_nfa.states):
                for c, ts in st.edges.items():
                    if c.startswith(MARK):
                        nk = MARK + str(remap[int(c[len(MARK):])])
                        nfa.states[base + k2].edges[nk] = {base + t for t in ts}
            nfa.states[prev].eps.add(base + ss)
            prev = base + se
        nfa.states[prev].eps.add(fin)
        if lo == 0:
            nfa.states[start].eps.add(fin)
        return nfa, start, fin

    def _atom(self, nfa: NFA) -> tuple[NFA, int, int]:
        c = self._peek()
        if c == "(":
            self.i += 1
            # Non-capturing group. The test must look at the character AT the cursor: the previous
            # version asked `self.pat.startswith("?")`, i.e. whether the WHOLE pattern begins with
            # ?, so `(?:` was refused on essentially every real pattern (measured: 3 of the 16 source
            # guards in condv4) and the cursor left ":" to be parsed as a literal.
            if self.pat[self.i : self.i + 1] == "?":
                third = self.pat[self.i + 1 : self.i + 2]
                if third == ":":
                    self.i += 2
                elif third in ("!", "="):
                    return self._lookahead(nfa, -1 if third == "!" else 1)
                else:
                    raise UnsupportedRegex("(?...) group", self.pat)
            n, s, e = self._alt(nfa)
            if self._peek() != ")":
                raise UnsupportedRegex("unbalanced (", self.pat)
            self.i += 1
            return n, s, e
        if c == "[":
            chars = self._class()
            s, e = nfa.new(), nfa.new()
            for ch in chars:
                nfa.states[s].edges.setdefault(ch, set()).add(e)
            return nfa, s, e
        if c == ".":
            self.i += 1
            s, e = nfa.new(), nfa.new()
            for ch in self.alphabet:
                if ch not in (START, END):
                    nfa.states[s].edges.setdefault(ch, set()).add(e)
            return nfa, s, e
        if c == "^":
            self.i += 1
            return self._lit(nfa, START)
        if c == "$":
            self.i += 1
            return self._lit(nfa, END)
        if c == "\\":
            return self._escape(nfa)
        if c in ("*", "+", "?", "}", ")"):
            raise UnsupportedRegex(f"stray {c}", self.pat)
        self.i += 1
        return self._lit(nfa, c)

    def _lookahead(self, nfa: NFA, sign: int) -> tuple[NFA, int, int]:
        """`(?!P)` / `(?=P)`: a zero-width edge into the assertion, whose sub-automaton is compiled
        separately and tracked in the state from that point on (see LookaheadNFA).

        The sub-pattern is compiled WITHOUT the search wrapper: it is anchored at the position where
        the assertion sits, and "matches some prefix of the remainder" is decided by watching for its
        final state as the shared suffix is consumed. Wrapping it in search-mode would let it match a
        LATER occurrence, which is not what an assertion means."""
        if len(nfa.lookaheads) >= MAX_LOOKAHEADS:
            raise UnsupportedRegex(f"more than {MAX_LOOKAHEADS} lookahead assertions", self.pat)
        start = self.i + 2          # cursor is on "?", +2 skips "(?" and the sign character
        depth, j = 1, start
        while j < len(self.pat):
            ch = self.pat[j]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    break
            elif ch == "\\":
                j += 1
            j += 1
        if depth:
            raise UnsupportedRegex("unbalanced (", self.pat)
        sub_src = self.pat[start:j]
        for bad in NESTED_UNSUPPORTED:
            if bad in sub_src:
                raise UnsupportedRegex(f"{bad} inside a lookahead", self.pat)
        sub = RegexCompiler(self.alphabet)
        sub.pat, sub.i = sub_src, 0
        sub_nfa, ss, se = sub._alt(NFA())
        if sub.i != len(sub_src):
            raise UnsupportedRegex("trailing text in lookahead", self.pat)
        if sub_nfa.lookaheads:
            raise UnsupportedRegex("nested lookahead", self.pat)
        sub_nfa.states[se].final = True    # the sub-pattern must be able to END (fullmatch)
        # Re-root: every consumer here assumes state 0 is the start, and _alt's start is a fresh
        # state, not 0. Spawning the assertion from state 0 instead made the sub-automaton
        # unreachable, so a negative assertion never fired and a positive one never satisfied
        # (measured: a(?!b) accepted "ab" while re.search refuses it).
        sub_nfa = sub._reroot(sub_nfa, ss, se)
        la_id = len(nfa.lookaheads)
        nfa.lookaheads[la_id] = (sign, sub_nfa)
        self.i = j + 1
        s0, e0 = nfa.new(), nfa.new()
        nfa.states[s0].edges.setdefault(MARK + str(la_id), set()).add(e0)
        return nfa, s0, e0

    def _lit(self, nfa: NFA, ch: str) -> tuple[NFA, int, int]:
        s, e = nfa.new(), nfa.new()
        nfa.states[s].edges.setdefault(ch, set()).add(e)
        return nfa, s, e

    def _escape(self, nfa: NFA) -> tuple[NFA, int, int]:
        self.i += 1
        c = self._peek()
        if c is None:
            raise UnsupportedRegex("trailing backslash", self.pat)
        self.i += 1
        if c == "b":
            # zero-width assertion: an edge the automaton may cross only when the adjacency on its two
            # sides differs in word-ness (NFA.closure / DFA state pair). Dropping the assertion, or
            # replacing it with a literal, would make an unsatisfiability verdict wrong.
            s0, e0 = nfa.new(), nfa.new()
            nfa.states[s0].edges.setdefault(BOUNDARY, set()).add(e0)
            return nfa, s0, e0
        if c == "d":
            return self._set(nfa, set(DIGITS))
        if c == "w":
            return self._set(nfa, {a for a in self.alphabet if a.isalnum() or a == "_"})
        if c == "s":
            return self._set(nfa, set(WS))
        if c == "W":
            allw = {a for a in self.alphabet if a.isalnum() or a == "_"}
            return self._set(nfa, set(self.alphabet) - allw)
        if c == "D":
            return self._set(nfa, set(self.alphabet) - set(DIGITS))
        if c == "S":
            return self._set(nfa, set(self.alphabet) - set(WS))
        if c in ("n", "t", "r"):
            return self._lit(nfa, {"n": "\n", "t": "\t", "r": "\r"}[c])
        if c in "bB":
            raise UnsupportedRegex(rf"\{c} zero-width assertion", self.pat)
        if c.isdigit():
            raise UnsupportedRegex("backreference", self.pat)
        return self._lit(nfa, c)

    def _set(self, nfa: NFA, chars: set[str]) -> tuple[NFA, int, int]:
        s, e = nfa.new(), nfa.new()
        for ch in chars:
            nfa.states[s].edges.setdefault(ch, set()).add(e)
        return nfa, s, e

    def _class(self) -> set[str]:
        self.i += 1  # consume [
        neg = self._peek() == "^"
        if neg:
            self.i += 1
        chars: set[str] = set()
        while True:
            c = self._peek()
            if c is None:
                raise UnsupportedRegex("unterminated [", self.pat)
            if c == "]":
                self.i += 1
                break
            if c == "\\":
                self.i += 1
                e = self._peek()
                self.i += 1
                if e == "b":
                    # inside a class Python's re means backspace (\x08), not a boundary. Our finite
                    # alphabet has no backspace, so guessing here would silently change the pattern.
                    raise UnsupportedRegex("word-boundary inside a character class", self.pat)
                if e == "d":
                    chars |= set(DIGITS)
                elif e == "w":
                    chars |= {a for a in self.alphabet if a.isalnum() or a == "_"}
                elif e == "s":
                    chars |= set(WS)
                else:
                    chars.add(e if e else "\\")
                continue
            # possible range a-z
            if self.i + 2 < len(self.pat) and self.pat[self.i + 1] == "-" and self.pat[self.i + 2] != "]":
                a, b = self.pat[self.i], self.pat[self.i + 2]
                self.i += 3
                for o in range(ord(a), ord(b) + 1):
                    ch = chr(o)
                    if ch in self.alphabet:
                        chars.add(ch)
                continue
            self.i += 1
            if c in self.alphabet:
                chars.add(c)
        if neg:
            chars = {a for a in self.alphabet if a not in chars and a not in (START, END)}
        return chars


    # ------------------------------------------------------------------ level wrappers
    def level_nfa(self, pattern: str, level: str) -> NFA:
        """Build the automaton for a pattern *at its declared linguistic level*.

        The same pattern means different things at different levels, and evaluating a token-level
        obligation as a sentence-level one is what made two token cards look mutually exclusive
        (596 pairwise conflicts before this function existed):

          token    the pattern must match a whole token, possibly surrounded by word characters
          phrase   substring of the target (re.search semantics)
          sentence full string (anchors honoured via normalize_anchor)
          any      substring
        """
        core, infix = normalize_anchor(pattern)
        if level == "token":
            # A token-level obligation constrains a WHOLE token: SIGMAWORD* core SIGMAWORD*,
            # where core keeps the anchor semantics the card author wrote. Keeping those anchors
            # is the point: `^der$` at token level must reject "zuder", and an unanchored core such
            # as `der` still matches inside a longer word ("derx") because the surrounding word
            # characters supply the context. Stripping them (as an earlier version did) quietly
            # changed `^(dat|hatt)$` from a form inventory into a substring test.
            inner = self._plain(core, infix)
            nfa = inner.clone()
            s_in, e_in = 0, None
            for x, st in enumerate(nfa.states):
                if st.final:
                    e_in = x if e_in is None else e_in
            s0, e0 = nfa.new(), nfa.new()
            nfa.states[s0].eps.add(s_in)
            nfa.states[e_in].eps.add(e0)
            word = [c for c in self.alphabet if c not in (" ", "\\t", "\\n")]
            for c in word:
                nfa.states[s0].edges.setdefault(c, set()).add(s0)
                nfa.states[e0].edges.setdefault(c, set()).add(e0)
            nfa.states[e0].eps.add(e_in)  # the occurrence may start later inside the token
            nfa = self._reroot(nfa, s0, e0)
            if nfa.lookaheads:
                nfa = LookaheadNFA(nfa, self.alphabet)
            return nfa
        if level in ("phrase", "any"):
            return self.compile(core, search=True)
        return self.compile(core, search=infix)


def compile_pattern(pattern: str, alphabet: tuple[str, ...], search: bool = True) -> NFA:
    """Compile a pattern, normalising explicit anchors first.

    Measured footgun: `^der$` passed to the raw compiler compiled to an EMPTY language (the anchor
    characters are not in the alphabet), so a caller that forgot `normalize_anchor` got a dead
    pattern and therefore a false 'no string satisfies this card' certificate. Normalising here
    makes the footgun unreachable: the anchors decide the match mode, exactly as in
    `normalize_anchor` (single-sided anchors keep their wrapper), and callers that already
    normalise are unaffected because a core pattern has no anchors left to strip.
    """
    core, infix = normalize_anchor(pattern)
    if core != pattern.strip():
        search = infix
    return RegexCompiler(alphabet).compile(core, search=search)


def normalize_anchor(pattern: str) -> tuple[str, bool]:
    """Map a pattern to (core, allow_infix) using explicit wrapping instead of stripping anchors.

    Single-sided anchors matter: `.*en$` is a suffix obligation, not an infix one. Stripping `$`
    silently changes the language (measured: a 10% disagreement with the production checker that
    was our own encoding bug, not a card defect).
    """
    p = pattern.strip()
    start = p.startswith("^")
    end = p.endswith("$") and not p.endswith("\\$")
    core = p[1:] if start else p
    core = core[:-1] if end else core
    if start and end:
        return core, False          # full match
    if end:
        return ".*" + core, False   # suffix
    if start:
        return core + ".*", False   # prefix
    return core, True               # re.search-style infix




PHRASAL_MARKERS = (" ", r"\s", ".*", ".+", "{2", r"\W", "[^")


def infer_level(pattern: str) -> str:
    """Single shared rule for reading an unlabelled pattern (validator and formal layer agree).

    `^(dat|hatt|et|seng)$` is a word-form inventory -> token.
    `\b(well|datt)\b.*\b(ass|gaangen)$` spans words -> sentence, even though it is anchored.
    Cards that declare `level` explicitly never go through here.
    """
    p = pattern.strip()
    anchored = p.startswith("^") or p.endswith("$")
    phrasal = any(m in p for m in PHRASAL_MARKERS)
    return "token" if (anchored and not phrasal) else "sentence"
