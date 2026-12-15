#!/usr/bin/env python3
"""P6.3a - how many rules admit a program at all, when NOTHING is asked of a model?

Why this exists. P6.2b closed the rule-program route with a measured diagnostic: the dominant failure was
the EXAMPLES axis - the model's own regex does not match the sentences printed in its own prompt. That
supports two readings and they imply opposite next steps:

  (i) the model cannot write regex (capability) -> change the program space so matching is easy;
  (ii) almost no pattern clears the oracle's anti-vacuity axes on these rules (the corpus band, the
      minimal negatives) -> no program space and no policy will do better.

The cheap decisive test is to REMOVE the model and enumerate. A mechanical synthesiser over a rich but
legible space gives an UPPER BOUND on what any policy could find by searching: if enumeration admits few
rules, the wall is the oracle and the corpus, not the model, and P6 is closed on evidence. If enumeration
admits many, the failure was proposal, and a constrained-decoding policy is worth building.

Everything here is offline: no model, no GPU, no sampling. The oracle axes are imported from the P6.2b
probe so the two measurements cannot drift.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
from pathlib import Path

# Import the P6.2b probe as a module so the oracle (axes, card preparation, the production matcher it
# uses) is literally the same code, not a re-implementation.
_spec = importlib.util.spec_from_file_location(
    "p62b", Path(__file__).resolve().parent / "p62b_program_spread.py")
p62b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p62b)


# ----------------------------------------------------------------------------------------------
# The space. Deliberately legible: every atom is a shape a grammar description actually uses, and the
# conjunction depth is bounded so a policy could name it in one line. Deriving atoms from the card's own
# examples is what makes the examples axis easy BY CONSTRUCTION - that is the whole point of the test.
# ----------------------------------------------------------------------------------------------
WORD = re.compile(r"[A-Za-zÄÖÜäöüéèêëàâùûôçœ][A-Za-zÄÖÜäöüéèêëàâùûôçœ'-]*")


def esc(s: str) -> str:
    return re.escape(s)


def norm(t: str, v) -> str:
    return v.normalize_text(t)


def example_atoms(card: dict, v) -> list[str]:
    """Atom candidates drawn from the card's own positive examples."""
    toks: list[str] = []
    for t in card["targets"]:
        toks += WORD.findall(t)
    low = [norm(t, v) for t in toks]
    uniq = sorted(set(low), key=len, reverse=True)
    atoms: list[str] = []
    for w in uniq[:24]:
        if len(w) < 2:
            continue
        atoms.append(rf"\b{esc(w)}\b")            # an invariant content word
        if len(w) >= 5:
            atoms.append(rf"\b\w*{esc(w[-4:])}\b")   # a word-final 4-char shape
            atoms.append(rf"\b{esc(w[:4])}\w*\b")    # a word-initial 4-char shape
    # adjacent bigrams, the shape most analytic constructions actually have
    bigrams = set()
    for t in card["targets"]:
        ws = [norm(x, v) for x in WORD.findall(t)]
        for a, b in zip(ws, ws[1:]):
            if len(a) >= 2 and len(b) >= 2:
                bigrams.add(f"{a} {b}")
    for bg in sorted(bigrams, key=len, reverse=True)[:12]:
        a, b = bg.split(" ", 1)
        atoms.append(rf"\b{esc(a)}\s+{esc(b)}\b")
    return atoms


# Fixed atoms from the grammar of the pair, independent of any card: these are the shapes the certified
# rules describe (analytic comparative, negation, subordinate conjunction, possessive paradigm).
GRAMMAR_ATOMS = [
    r"\bm[ée]i\s+\w+(.{0,40}?\bw[ée]i\b)?",
    r"\b(w[ée]i)\b",
    r"\b(net|keng|keen)\b",
    r"\b(wann|well|wann\s+ech|datt|falls)\b",
    r"\b(m[ée]i|w[ée]nner|besser)\b",
    r"\b(m[äe]in|d[äe]in|[ée]isen?|[hw]ire?n?|sen)[a-z]*\b",
    r"\b(z|an|op|mam|beim|fir|mat)\b",
    r"\b\w+(er|sten)\b",
]


def candidates(card: dict, v, cap: int) -> list[str]:
    """Single atoms and depth-2 conjunctions, ordered so the shortest legible ones are tried first."""
    ex = example_atoms(card, v)
    single = ex + GRAMMAR_ATOMS
    out: list[str] = list(single)
    for a in single[:14]:
        for b in GRAMMAR_ATOMS:
            out.append(f"(?=.*{a})(?=.*{b})")
            if len(out) >= cap:
                return out
    return out


class Shim:
    """The P6.2b scorer takes an argparse namespace; reuse it rather than copy its logic."""
    level_mode = "both"
    corpus_token_subsample = 400
    max_pattern_len = 160
    min_example_hit = 1.0
    min_heldout_hit = 0.5
    max_corpus_fire = 0.05
    min_corpus_fire = 0.002
    require_heldout = True
    max_minimal_fire = 0.10


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cards", default="data/rules/mbg_cards_condv4_reward.jsonl")
    ap.add_argument("--relevance", default="artifacts/audit/relevance_audit_condv4.json")
    ap.add_argument("--pairs", default="data/external/pairs_en_lb.jsonl")
    ap.add_argument("--source-filter", default="techgov_lu_en")
    ap.add_argument("--corpus", type=int, default=1200)
    ap.add_argument("--heldout-max", type=int, default=40)
    ap.add_argument("--min-heldout", type=int, default=5)
    ap.add_argument("--cap", type=int, default=300, help="candidates per card")
    ap.add_argument("--card-ids", default="", help="restrict to a comma list (same flag as p62b)")
    ap.add_argument("--out", default="artifacts/audit/p63_template_oracle.json")
    args = ap.parse_args()

    audit = json.loads(Path(args.relevance).read_text("utf-8"))
    live = {r["card"] for r in audit.get("rows", []) if r["verdict"] == "live"}
    pool = [json.loads(l) for l in Path(args.pairs).read_text("utf-8").splitlines()
            if l.strip() and json.loads(l).get("source") == args.source_filter]
    corpus = [r["tgt_ref"] for r in pool][:args.corpus]
    cards = p62b.prepare_cards(args, pool, live)
    print(f"cards eligible={len(cards)}  corpus={len(corpus)}  candidates/card<= {args.cap}")

    shim = Shim()
    rows = []
    for i, cands_i in enumerate(cards, 1):
        c = cands_i
        cands = candidates(c, p62b.VERIFIER, args.cap)
        # Per-axis survival over the WHOLE candidate set, not just the best one. This is the actual
        # content of the measurement: the axis that kills the fewest candidates is the space's weakness,
        # and the axis that kills everything is the wall no policy can search past.
        surv = {"examples": 0, "heldout": 0, "corpus_band": 0, "minimal": 0, "admitted": 0}
        admitted: list[dict] = []
        best, best_key = None, (-1, -1.0, -1.0)
        for pat in cands:
            r = p62b.score_candidate(pat, c, corpus, shim)
            eh = r.get("example_hit")
            hh = r.get("heldout_hit")
            cf = r.get("corpus_fire_rate")
            mf = r.get("minimal_fire_rate")
            if eh is not None and eh >= shim.min_example_hit:
                surv["examples"] += 1
            if hh is not None and hh >= shim.min_heldout_hit:
                surv["heldout"] += 1
            if cf is not None and shim.min_corpus_fire <= cf <= shim.max_corpus_fire:
                surv["corpus_band"] += 1
            if mf is not None and mf <= shim.max_minimal_fire:
                surv["minimal"] += 1
            if r["admitted"]:
                surv["admitted"] += 1
                if len(admitted) < 3:
                    admitted.append({"pattern": pat, "corpus_fire_rate": cf, "heldout_hit": hh,
                                     "minimal_fire_rate": mf})
            key = (1 if r["admitted"] else 0, eh or 0.0, r["reward_graded"])
            if key > best_key:
                best, best_key = r, key
        tried = len(cands)
        # Binding axis is chosen among the FOUR axes only. Including "admitted" here is meaningless:
        # it is by definition the minimum whenever anything fails, which made every card read
        # binding=admitted and told us nothing.
        axes = ("examples", "heldout", "corpus_band", "minimal")
        binding = min(axes, key=lambda k: surv[k]) if tried else "none"
        rows.append({"card": c["id"], "candidates_tried": tried,
                     "admitted": bool(admitted), "admitted_examples": admitted,
                     "axis_survival": {k: {"n": v, "rate": round(v / max(1, tried), 4)}
                                       for k, v in surv.items()},
                     "binding_axis": binding,
                     "best_pattern": (best or {}).get("pattern"),
                     "best_example_hit": (best or {}).get("example_hit"),
                     "best_corpus_fire": (best or {}).get("corpus_fire_rate"),
                     "best_why": (best or {}).get("why"),
                     "heldout_n": len(c["heldout"]), "minimals_n": len(c["minimals"])})
        print(f"[{i:2d}/{len(cards)}] {c['id']:22s} tried {tried:4d} "
              f"surv ex={surv['examples']:4d} ho={surv['heldout']:4d} "
              f"band={surv['corpus_band']:4d} min={surv['minimal']:4d} "
              f"ADM={surv['admitted']:3d} binding={binding:12s} "
              f"{(best or {}).get('why','')[:30]}")

    n = len(rows)
    adm = [r for r in rows if r["admitted"]]
    ex_any = [r for r in rows if r["axis_survival"]["examples"]["n"]]
    # Which axis is binding, counted over cards rather than candidates, plus pooled survival rates.
    from collections import Counter
    binding = Counter(r["binding_axis"] for r in rows if not r["admitted"])
    pooled = {k: round(sum(r["axis_survival"][k]["n"] for r in rows)
                       / max(1, sum(r["candidates_tried"] for r in rows)), 4)
              for k in ("examples", "heldout", "corpus_band", "minimal")}
    pooled_admitted = round(sum(r["axis_survival"]["admitted"]["n"] for r in rows)
                            / max(1, sum(r["candidates_tried"] for r in rows)), 6)

    out = {
        "measurement": "mechanical enumeration, no model",
        "cards": n, "corpus": len(corpus), "cap_per_card": args.cap,
        "space": {"derived_from_examples": "word / 4-char prefix+suffix / adjacent bigram",
                  "grammar_atoms": len(GRAMMAR_ATOMS), "conjunction_depth": 2},
        "admitted_cards": len(adm),
        "admitted_card_ids": sorted(r["card"] for r in adm),
        "cards_with_any_examples_hit": len(ex_any),
        "axis_survival_pooled_over_candidates": {**pooled, "admitted": pooled_admitted},
        "binding_axis_by_card": dict(binding),
        "rows": rows,
        "verdict": "",
    }
    frac = len(adm) / max(1, n)
    out["verdict"] = (
        "enumeration_admits_most_cards_search_is_the_wall" if frac >= 0.5 else
        "enumeration_admits_few_cards_the_oracle_and_corpus_are_the_wall" if frac <= 0.25 else
        "mixed_the_space_helps_some_cards_only")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), "utf-8")
    print(f"\nadmitted {len(adm)}/{n} rules ({frac:.0%}) by mechanical enumeration alone")
    print(f"rules where at least one candidate hits the examples axis: {len(ex_any)}/{n}")
    print("binding axis when nothing is admitted:", json.dumps(binding))
    print(f"verdict: {out['verdict']}\n-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
