"""Does a constraint ever touch real text? An axis the verifier, the three certification axes,
and the Lean kernel all miss.

Every quality axis we have is conditional on the constraint firing: agreement and the false-penalty
rate are computed over governed checks, discrimination perturbs a check that already fired, and the
formal layer proves NON-EMPTINESS of the compiled language over a corpus-derived alphabet. None of
them asks the prior question: does this pattern match anything at all?

That gap is not hypothetical. Measured on 8,972 CC0 professional targets: four inclusion
constraints in the reward card set match NOTHING, so they are constant functions that guarantee a
false penalty on every pair they ever govern. Their causes are all ordinary: a code predicate string
(``adjective_suffix == '-em'``) stored where a regex belongs; a pattern with ``[A-Z]`` in it, which
can never match because ``normalize_text`` casefolds; an alternation over a word form that never
occurs in the corpus. One toothless exclusion is worse in a different way: ``^(den|d'|dem|der)\\s
+[a-z]+\\s+[a-z]+$`` is anchored to the whole string, so it can only fire on a three-token sentence.

Relevance is also the admission test a generated predicate must pass. A policy that writes rule
programs is only honest if positives PASS and negatives FAIL, and a pattern that never matches fails
its positives - which is why this axis belongs to the code-synthesis line (P3/P6) and is exactly
what kernel validity does not give you: the kernel happily proved a witness ('null') for a card
whose exclusion pattern is the serialization artifact of a null value.

Reports three verdicts per pattern-consuming constraint:
  inert_obligation  an inclusion whose pattern never matches: constant, guaranteed false penalty
  toothless_guard   an exclusion (or forbidden form) whose pattern never matches: cannot penalise
  live              it fires somewhere
and prints the two systematic causes it can name without guessing: a capital-class pattern under a
casefolding normaliser, and a whole-string anchor that no real sentence can satisfy.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from grammetarl.validator import TranslationVerifier

OBLIGATIONS = ("must_include_regex", "must_include_any_regex", "source_conditional")
GUARDS = ("must_exclude_regex",)


def patterns_of(v: TranslationVerifier, cons) -> tuple[list[str], str]:
    """Executable patterns for a constraint, plus the level they are evaluated at."""
    if cons.kind == "must_include_any_regex" and cons.values:
        pats = [p for p in cons.values if isinstance(p, str) and p.strip()]
    elif cons.kind == "source_conditional":
        pats = [cons.value] if cons.value else []
    else:
        pats = [cons.value] if isinstance(cons.value, str) and cons.value.strip() else []
    if not pats:
        return [], "none"
    return pats, v._resolve_level(cons, pats[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="data/rules/mbg_cards_condv4_reward.jsonl")
    ap.add_argument("--pairs", default="data/external/pairs_en_lb.jsonl")
    ap.add_argument("--source-filter", default="techgov_lu_en")
    ap.add_argument("--rows", type=int, default=0, help="0 = every CC0 pair")
    ap.add_argument("--out", default="artifacts/audit/relevance_audit.json")
    args = ap.parse_args()

    v = TranslationVerifier()
    targets: list[str] = []
    for line in Path(args.pairs).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        lic = r.get("license", "")
        if not lic.startswith("CC0"):
            continue
        if args.source_filter and r.get("source") != args.source_filter:
            continue
        tgt = r.get("tgt_ref") or r.get("tgt")
        if tgt:
            targets.append(v.normalize_text(tgt))
        if args.rows and len(targets) >= args.rows:
            break
    if not targets:
        raise SystemExit("no targets loaded - check --pairs / --source-filter")

    cards = [json.loads(l) for l in Path(args.cards).read_text(encoding="utf-8").splitlines() if l.strip()]
    rows: list[dict] = []
    for c in cards:
        for cons in c.get("output_constraints") or []:
            kind = cons.get("kind")
            if kind not in OBLIGATIONS + GUARDS:
                continue
            pats, level = patterns_of(v, _C(cons))
            if not pats:
                continue
            hits = 0
            for t in targets:
                n = 0
                for p in pats:
                    m, _how = v._pattern_hits(p, t, level)
                    n = max(n, m)
                if n:
                    hits += 1
            frac = hits / len(targets)
            causes = []
            joined = "|".join(pats)
            if "[A-Z]" in joined:
                causes.append("capital-class pattern under a casefolding normaliser")
            if kind != "source_conditional" and level != "token" and joined.startswith("^") and joined.endswith("$"):
                causes.append("whole-string anchor: only a sentence of exactly that shape can match")
            if any(p.strip().lower() in ("null", "none") for p in pats):
                causes.append("serialization artifact used as a pattern")
            if any("==" in p for p in pats):
                causes.append("code predicate stored where a pattern belongs")
            verdict = "live" if frac > 0 else (
                "inert_obligation" if kind in OBLIGATIONS else "toothless_guard")
            rows.append({"card": c["id"], "kind": kind, "patterns": pats[:3], "level": level,
                         "targets_matched": hits, "match_rate": round(frac, 6),
                         "verdict": verdict, "causes": causes})

    inert = [r for r in rows if r["verdict"] == "inert_obligation"]
    tooth = [r for r in rows if r["verdict"] == "toothless_guard"]
    out = {"cards": len(cards), "targets": len(targets), "constraints_measured": len(rows),
           "inert_obligation": len(inert), "toothless_guard": len(tooth),
           "live": len(rows) - len(inert) - len(tooth),
           "cause_tally": {}, "rows": rows,
           "verdict_definitions": {
               "inert_obligation": "inclusion whose pattern matches nothing: constant, and a "
                                   "guaranteed false penalty on every pair it governs",
               "toothless_guard": "forbidden form whose pattern matches nothing: can never penalise"}}
    for r in rows:
        for cs in r["causes"]:
            out["cause_tally"][cs] = out["cause_tally"].get(cs, 0) + 1

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"targets={len(targets)} constraints={len(rows)} live={out['live']} "
          f"inert_obligation={len(inert)} toothless_guard={len(tooth)}")
    for r in inert:
        print(f"  INERT  {r['card']:16s} {r['kind']:22s} {r['patterns'][0][:46]!r} "
              f"{'| ' + '; '.join(r['causes']) if r['causes'] else ''}")
    for r in tooth:
        print(f"  TOOTH  {r['card']:16s} {r['kind']:22s} {r['patterns'][0][:46]!r}")
    print(f"causes: {out['cause_tally']}")
    print(f"-> {args.out}")


class _C:
    """dict -> attribute view, so the validator helpers can be reused without re-loading cards."""

    __slots__ = ("kind", "value", "values", "level")

    def __init__(self, d: dict) -> None:
        self.kind = d.get("kind")
        self.value = d.get("value")
        self.values = d.get("values")
        self.level = d.get("level")


if __name__ == "__main__":
    main()
