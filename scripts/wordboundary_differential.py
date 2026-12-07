#!/usr/bin/env python3
"""Word-boundary support: differential test against Python's `re`, plus guard verdicts.

`\\b` is the one zero-width assertion the formal fragment now supports, and it is the assertion every
source_conditional guard in the current card set uses. Supporting it is only useful if it is SOUND,
because what this layer produces are negative certificates: "this guard can never fire", "this card
is unsatisfiable". A boundary approximation would produce exactly the wrong kind of certificate.

So the check is differential, not example-driven: for every pattern, our DFA over SIGMA* and Python's
`re.search` must agree on every string drawn from the same finite alphabet. Python `re` is the engine
the production verifier uses, so agreement with it is precisely the property a certificate rests on.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grammetarl.cards import load_cards  # noqa: E402
from grammetarl.formal.card_analysis import (Alphabet, analyze_applicability,  # noqa: E402
                                             build_alphabet)
from grammetarl.formal.regex_dfa import (DFA, UnsupportedRegex, compile_pattern,  # noqa: E402
                                         normalize_anchor)

PAIRS = Path("data/external/pairs_en_lb.jsonl")

SYNTHETIC = [
    r"\bmore\b", r"\bmore", r"more\b", r"\bx", r"x\b", r"\b\b", r"a\bb", r"\b.", r".\b",
    r"\bm\w*", r"\b(more|most)\b", r"\bthe\b.*\bbig\b", r"if\b.*\bthen\b", r"\bwéi\b",
]

# Lookahead battery. Same harness on purpose: one differential run proves both zero-width constructs,
# because a card guard mixes them (`\bmore\s+(?!than\b|...)`). The cases are chosen for the places the
# obligation can be decided late: the test ending on a boundary (decides on the NEXT adjacency), the
# test ending at end-of-word (decides only in the END-context finality check), and an assertion inside
# a loop (re-entered per pass).
SYNTHETIC_LA = [
    r"more(?!than)", r"more(?!than\b)", r"more\s+(?!than\b|or\b)", r"(?!more)most",
    r"(?!enough)\bthe\b", r"en\b(?!ough)\w*", r"(?=than)than\b", r"than(?!\b)",
    r"a(?!b)c", r"(?!a)ab", r"more(?!than|less)enough",
]


def corpus(rng: random.Random, sig: tuple[str, ...], n: int, maxlen: int) -> list[str]:
    """Strings over the SAME alphabet the automaton is built over: a character outside SIGMA would
    make a disagreement an alphabet artifact rather than a boundary finding."""
    pool = [c for c in sig if c not in ("\x00", "\x01")]
    words = ["more", "most", "the", "big", "if", "then", "en", "wéi", "méi", "d'", "x", "a"]
    out: list[str] = []
    for _ in range(n):
        s = "".join(rng.choice(pool) for _ in range(rng.randint(0, maxlen)))
        if rng.random() < 0.55:
            s = rng.choice(words) + rng.choice([" ", ".", "", "x", "able", "'"]) + s
        out.append(s)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cards", default="data/rules/mbg_cards_condv4.jsonl")
    ap.add_argument("--pairs", default=str(PAIRS))
    ap.add_argument("--samples", type=int, default=3000)
    ap.add_argument("--max-chars", type=int, default=120)
    ap.add_argument("--out", default="artifacts/audit/wordboundary_differential.json")
    a = ap.parse_args()

    cards = load_cards(a.cards)
    guards = [c.source_pattern for card in cards for c in (card.output_constraints or [])
              if getattr(c, "kind", "") == "source_conditional" and c.source_pattern]
    pair_paths = [Path(p) for p in a.pairs.split(",")]
    alpha_src = build_alphabet(pair_paths, max_chars=a.max_chars, field="src")

    rows: list[dict] = []
    disagreements: list[dict] = []
    rng = random.Random(20261204)

    def run(pat: str, alpha: Alphabet, is_guard: bool) -> None:
        # a literal used by the pattern must be inside SIGMA, otherwise emptiness is an alphabet
        # artifact; extend the alphabet with the pattern's own characters for the synthetic battery
        extra = [c for c in pat if c.isprintable() and c not in alpha.chars
                 and c not in r"\()|[]{}*+?.^$"]
        sig = Alphabet(tuple(list(alpha.chars) + sorted(set(extra)))).with_sentinels
        strings = corpus(rng, sig, a.samples, 14)
        core, infix = normalize_anchor(pat)
        try:
            dfa = DFA(compile_pattern(core, sig, search=infix), sig)
        except UnsupportedRegex as exc:
            rows.append({"pattern": pat, "status": "out_of_fragment", "reason": exc.reason})
            if is_guard:
                disagreements.append({"pattern": pat, "kind": "guard_still_undecidable",
                                      "reason": exc.reason})
            return
        bad = []
        for s in strings:
            ours, theirs = dfa.accepts(s), bool(re.search(pat, s))
            if ours != theirs:
                bad.append({"s": s, "ours": ours, "re_search": theirs})
                if len(bad) >= 5:
                    break
        rows.append({"pattern": pat, "status": "compiled", "tested": len(strings),
                     "disagreements": len(bad), "examples": bad,
                     "guard_empty": dfa.is_empty(), "guard_universal": dfa.universal()})
        for b in bad:
            disagreements.append({"pattern": pat, "kind": "disagreement_with_re", **b})

    for pat in SYNTHETIC:
        run(pat, alpha_src, False)
    for pat in SYNTHETIC_LA:
        run(pat, alpha_src, False)
    for pat in sorted(set(guards)):
        run(pat, alpha_src, True)

    app = analyze_applicability(cards, alpha_src)
    app_counts = collections.Counter(r["status"] for r in app["rows"])

    out = {
        "alphabet": f"src side of {a.pairs}, {len(alpha_src.chars)} chars",
        "patterns_tested": len(rows),
        "guard_patterns": len(guards),
        "lookahead_patterns": len(SYNTHETIC_LA),
        "strings_per_pattern": a.samples,
        "rows": rows,
        "applicability_statuses": dict(app_counts),
        "applicability_sample": app["rows"][:14],
        # two different findings, never merged: a disagreement with re means the automaton is WRONG;
        # a still-undecidable guard means the fragment does not cover a construct (lookahead was the
        # last one; it is covered now, so a non-empty list here names a NEW gap)
        "disagreements_with_re": [d for d in disagreements if d["kind"] == "disagreement_with_re"],
        "guards_still_undecidable": [d for d in disagreements
                                     if d["kind"] == "guard_still_undecidable"],
        "verdict": ("sound_on_this_alphabet"
                    if not any(d["kind"] == "disagreement_with_re" for d in disagreements)
                    else "UNSOUND"),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", "utf-8")
    print(f"patterns={len(rows)} (guards={len(guards)})  strings/pattern={a.samples}  "
          f"alphabet={len(alpha_src.chars)}")
    print(f"applicability statuses: {dict(app_counts)}")
    print(f"disagreements with re.search: {len(disagreements)}  -> {out['verdict']}")
    for d in disagreements[:8]:
        print("   ", d)
    print(f"-> {a.out}")
    raise SystemExit(0 if not disagreements else 1)


if __name__ == "__main__":
    main()
