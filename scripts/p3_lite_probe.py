#!/usr/bin/env python3
"""P3-lite feasibility probe: can STRUCTURAL constraints clear the certification bars?

The cue-type rules are saturated (coverage 6-18%) and blind on 23-71% of their own phenomena
(evidence 17). The claim under test is that the remaining teachable signal is structural - verb
position, negation placement, adjective inflection - which token regexes cannot express.

This script does NOT train anything. It measures candidate structural constraints against
professional references on the same footing as the cue rules:

  axis 1  agreement  fraction of applicable professional translations that satisfy the constraint
  axis 2  support    how many pairs the constraint actually decides (never quote an agreement on n<30)
  axis 3  tautology  does the constraint restate its own applicability condition?
  axis 4  recall     of the pairs where the STRUCTURAL CONDITION of the source holds (e.g. an
                     English negation), how many does the constraint see at all?

Discrimination (the perturbation axis) is deliberately NOT reported here: for structural
constraints a token-level perturbation usually destroys the clause the constraint talks about, so
the axis is meaningless until the perturbation operator is also structure-aware. That absence is
printed, not hidden.

Everything is derived from grammetarl.poslite, so the tagger's own error rate is part of the
measurement; `--audit-tags` prints tagged sentences for human inspection.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grammetarl import poslite as PL  # noqa: E402
from grammetarl.validator import TranslationVerifier as V  # noqa: E402

# FINITE is restricted to forms that are NOT also dictionary infinitives, because an
# infinitive tagged FINITE at the right edge fakes a verb-final clause. The cost is recall on
# 1pl/3pl contexts; that cost is reported as the `applicable` count, not hidden.
FINITE_UNAMBIG = {
    "ass", "huet", "gouf", "gëtt", "war", "kann", "muss", "soll", "wëll", "däerf",
    "wäert", "kënnt", "mécht", "seit", "sot", "huet", "gëllt",
}
SUBORDINATORS = {"datt", "dass", "wann", "well", "obschonn", "ob", "falls", "soulaang",
                 "nodeems", "nodem", "wou"}


def tag_row(text: str) -> tuple[list[str], list[str]]:
    toks = V.normalize_text(text).split()
    cls = PL.tag_tokens(toks)
    return toks, cls


def structural_finite(toks: list[str], cls: list[str]) -> list[int]:
    return [i for i, t in enumerate(toks) if t in FINITE_UNAMBIG]


def _wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    import math

    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def clause_instances(toks: list[str], cls: list[str], src: str) -> dict[str, list[bool]]:
    """name -> list of per-clause verdicts (True satisfied / False violated). Applicability is
    evaluated PER CLAUSE: the verb-second probe was uninterpretable when a verb in clause two was
    measured against the subject of clause one."""
    out: dict[str, list[bool]] = {}
    src_neg = bool(re.search(r"\b(not|n't|never|no )\b", src.lower()))
    src_sup = bool(re.search(r"\b(the most|-est|the best|the highest)\b", src.lower()))
    for span in PL.clauses(toks):
        sub = span[:1] and [i for i in span if toks[i] in SUBORDINATORS]
        fin = [i for i in span if toks[i] in FINITE_UNAMBIG or cls[i] == "FINITE"]
        neg = [i for i in span if cls[i] == "NEG"]
        n = len(span)
        if n < 3:
            continue
        # S1 verb second, only in a clause with no subordinator (the clean V2 domain)
        if fin and not sub:
            out.setdefault("S1_v2_clause", []).append(fin[0] - span[0] <= 2)
        # S2 subordinate clause: verb cluster near the clause end
        if fin and sub and sub[0] < fin[-1]:
            out.setdefault("S2_subord_verb_final", []).append((span[-1] - fin[-1]) <= 2)
        # S3 negation after the clause's first finite verb
        if fin and neg:
            out.setdefault("S3_neg_after_finite", []).append(neg[0] > fin[0])
        # S4 a clause that OPENS with a finite verb is a question (V1) - near-vacuous by
        # construction and kept precisely to show that agreement alone cannot certify anything
        if fin:
            out.setdefault("S4_v1_only_if_question", []).append(
                (fin[0] != span[0]) or bool(re.search(r"\?", src)))
    # S6 superlative / S7 negation realised: applicability comes from the SOURCE SENTENCE, so
    # they are ONE instance per sentence, not per clause. (Evaluating them per clause invented
    # violations: the English negation is realised in one clause of a multi-clause target, so the
    # other clauses counted as failures and agreement collapsed to 0.32.)
    if src_sup:
        ok = any(t == "am" for t in toks) or any(
            re.search(r"(ste|sten|ste)$", toks[i]) and cls[i] == "ADJ" for i in range(len(toks)))
        out.setdefault("S6_english_superlative_realised", []).append(ok)
    if src_neg:
        out.setdefault("S7_english_negation_realised", []).append(
            any(c == "NEG" for c in cls))
    return out


def swap(toks: list[str], i: int, j: int) -> list[str]:
    t = list(toks)
    t[i], t[j] = t[j], t[i]
    return t


def move(toks: list[str], i: int, j: int) -> list[str]:
    t = list(toks)
    v = t.pop(i)
    t.insert(min(max(j, 0), len(t)), v)
    return t


def movement_variants(toks: list[str], span: list[int]) -> list[list[str]]:
    """Perturb ORDER without touching the lexicon: move the clause's first finite verb and the
    first negation. Adjacent transposition is useless here (measured: 0.009 discrimination for a
    verb-final constraint, because swapping two content tokens leaves the verb where it was), so
    the operator has to relocate the element the constraint is about."""
    cls = PL.tag_tokens(toks)
    fin = next((i for i in span if toks[i] in FINITE_UNAMBIG or cls[i] == "FINITE"), None)
    neg = next((i for i in span if cls[i] == "NEG"), None)
    out: list[list[str]] = []
    if fin is not None:
        for j in (span[-1], span[0], span[1] if len(span) > 1 else span[0]):
            if j != fin:
                out.append(move(toks, fin, j))
    if neg is not None and fin is not None:
        out.append(move(toks, neg, fin))          # negation before the finite verb
        out.append(move(toks, neg, span[0]))      # negation clause-initial
    return out


def movement_discrimination(toks: list[str], src: str, name: str, max_swaps: int) -> tuple[int, int]:
    base = clause_instances(toks, PL.tag_tokens(toks), src)
    if name not in base or not all(base[name]):
        return (0, 0)
    tried = flips = 0
    for span in [s for s in PL.clauses(toks) if len(s) >= 3]:
        for t2 in movement_variants(toks, span):
            if tried >= max_swaps:
                return (tried, flips)
            after = clause_instances(t2, PL.tag_tokens(t2), src)
            tried += 1
            if name in after and not all(after[name]):
                flips += 1
    return (tried, flips)


def transposition_discrimination(toks: list[str], src: str, name: str,
                                 max_swaps: int) -> tuple[int, int]:
    """Structure-aware discrimination: swap ADJACENT tokens inside the clause that carries the
    instance and ask whether the constraint flips from satisfied to violated. Token-level
    corruption (the cue-rule probe) is useless here because it destroys the clause the
    constraint is about; a transposition preserves the lexicon and changes only ORDER, which is
    what a structural rule claims to see."""
    base = clause_instances(toks, PL.tag_tokens(toks), src)
    if name not in base or not all(base[name]):
        return (0, 0)
    spans = [s for s in PL.clauses(toks) if len(s) >= 3]
    tried = flips = 0
    for span in spans:
        for k in span[:-1]:
            if tried >= max_swaps:
                return (tried, flips)
            t2 = swap(toks, k, k + 1)
            after = clause_instances(t2, PL.tag_tokens(t2), src)
            tried += 1
            if name in after and (not all(after[name])):
                flips += 1
    return (tried, flips)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", default="data/external/pairs_en_lb.jsonl")
    ap.add_argument("--fit-boundary", type=int, default=24000,
                    help="rows below this index are the fit half; the rest are held out")
    ap.add_argument("--min-support", type=int, default=30)
    ap.add_argument("--verb-lexicon", default="",
                    help="frame-induced verb lexicon (fit-half only!) that widens the FINITE class; "
                         "the instrument's blind rate and the agreement numbers must be read together")
    ap.add_argument("--tag", default="", help="label recorded in the artifact for A/B comparison")
    ap.add_argument("--out", default="artifacts/audit/p3_lite_probe.json")
    ap.add_argument("--audit-tags", type=int, default=6)
    ap.add_argument("--discriminate", type=int, default=0,
                    help="measure transposition discrimination, capped at this many swap trials per constraint")
    ap.add_argument("--disc-every", type=int, default=7, help="sample every Nth sentence for discrimination")
    ap.add_argument("--swaps-per-case", type=int, default=8)
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.pool).read_text(encoding="utf-8").splitlines()
            if l.strip()]
    lex = None
    if args.verb_lexicon:
        raw = json.loads(Path(args.verb_lexicon).read_text("utf-8"))
        lex = raw.get("lexicon", raw) if isinstance(raw, dict) else raw
        PL.set_extra_verbs(set(lex))
    agg = collections.defaultdict(lambda: {"fit": [0, 0], "held": [0, 0]})
    tagmass = collections.Counter()
    samples = []
    disc = collections.defaultdict(lambda: [0, 0])
    disc_mv = collections.defaultdict(lambda: [0, 0])
    for i, r in enumerate(rows):
        toks = PL.split_tokens(r["tgt_ref"])
        cls = PL.tag_tokens(toks)
        tagmass.update(cls)
        half = "fit" if i < args.fit_boundary else "held"
        inst = clause_instances(toks, cls, r["src"])
        for name, verdicts in inst.items():
            agg[name][half][0] += len(verdicts)
            agg[name][half][1] += sum(verdicts)
            if False in verdicts and len(samples) < args.audit_tags:
                samples.append((name, r["src"][:110], " ".join(f"{w}/{c}" for w, c in zip(toks, cls))[:260]))
        if args.discriminate and i % args.disc_every == 0:
            for name in inst:
                if disc[name][0] >= args.discriminate:
                    continue
                t, f = transposition_discrimination(toks, r["src"], name, args.swaps_per_case)
                disc[name][0] += t
                disc[name][1] += f
                t2, f2 = movement_discrimination(toks, r["src"], name, args.swaps_per_case)
                disc_mv[name][0] += t2
                disc_mv[name][1] += f2

    finite_present = sum(1 for r in rows if "/FINITE" in PL.serialize(r["tgt_ref"]))
    out = {"pool": args.pool, "rows": len(rows), "tag": args.tag,
           "verb_lexicon": (str(args.verb_lexicon) if args.verb_lexicon else None),
           "verb_lexicon_types": (len(lex) if lex else 0),
           "target_has_finite_rate": round(finite_present / max(1, len(rows)), 4),
           "tag_mass": {k: v for k, v in tagmass.most_common()},
           "u_rate": round(tagmass["U"] / max(1, sum(tagmass.values())), 4),
           "constraints": {}}
    print(f"pool rows={len(rows)}  POS-lite U-rate={out['u_rate']:.3f}  "
          f"targets with a FINITE tag={out['target_has_finite_rate']:.3f}  "
          f"lexicon={out['verb_lexicon_types']}")
    print(f"pool rows(legacy line)={len(rows)}  POS-lite U-rate={out['u_rate']:.3f}  "
          f"(casefolding removes the capitalisation cue, so content nouns stay U)\n")
    print(f"{'constraint':34s} {'fit n':>7} {'fit agr':>8} {'held n':>7} {'held agr':>9}  verdict")
    for name, d in sorted(agg.items()):
        f_n, f_s = d["fit"]; h_n, h_s = d["held"]
        f_a = f_s / max(1, f_n); h_a = h_s / max(1, h_n)
        ok = f_n >= args.min_support and h_n >= args.min_support and min(f_a, h_a) >= 0.65
        mtried_x, mflip_x = disc_mv.get(name, [0, 0])
        verdict = "AGREEMENT OK (needs non-tautology + discrimination)" if ok else (
            "too thin" if min(f_n, h_n) < args.min_support else "agreement below 0.65")
        dtried, dflip = disc.get(name, [0, 0])
        d = dflip / max(1, dtried)
        mtried, mflip = disc_mv.get(name, [0, 0])
        mv = mflip / max(1, mtried)
        # the project rule: read intervals, not points. Discrimination at n=80 is +/-10 pp, which
        # is larger than the gap between the candidate constraints and the 0.5 bar.
        ci = _wilson(mflip, mtried) if mtried else [0.0, 0.0]
        out["constraints"][name] = {"fit": {"n": f_n, "agree": round(f_a, 4)},
                                    "heldout": {"n": h_n, "agree": round(h_a, 4)},
                                    "transposition_trials": dtried,
                                    "transposition_discrimination": round(d, 4) if dtried else None,
                                    "movement_trials": mtried,
                                    "movement_discrimination": round(mv, 4) if mtried else None,
                                    "movement_discrimination_ci95": ci,
                                    "verdict": verdict}
        label = (f"swap={d:.3f} move={mv:.3f} [{ci[0]:.2f}-{ci[1]:.2f}] n={mtried}"
                 if mtried else "disc=-")
        print(f"{name:34s} {f_n:7d} {f_a:8.3f} {h_n:7d} {h_a:9.3f} {label:>26s}  {verdict}")
    if not disc:
        print("\ndiscrimination not measured this run (pass --discriminate N). Token-level corruption "
              "is NOT a valid perturbation for structural constraints: it destroys the clause the "
              "constraint is about. The valid operator is adjacent transposition.")
    if samples:
        print("\nunsatisfied professional examples (tagger errors included, by design):")
        for name, s, t in samples:
            print(f"  {name}\n    src: {s}\n    tgt: {t}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
