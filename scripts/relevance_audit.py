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
# Kinds this ruler cannot measure (they consume something other than a target-side regex). They are
# emitted as `not_measured` rows so coverage is auditable instead of silently absent: an audit that
# skips a constraint kind reads exactly like an audit that found it clean.
UNMEASURABLE = ("pos_conditional", "llm_check", "equivalence", "optionality", "word_order",
                "morphology", "register")


def patterns_of(v: TranslationVerifier, cons) -> tuple[list[str], str]:
    """Executable patterns for a constraint, plus the level they are evaluated at.

    `source_conditional` carries its TARGET patterns in `values` (and `value` is null) - reading only
    `value` silently skips the six corpus-mined rules, which is how this audit first missed half the
    labelled dataset.
    """
    if cons.values:
        pats = [p for p in cons.values if isinstance(p, str) and p.strip()]
    elif isinstance(cons.value, str) and cons.value.strip():
        pats = [cons.value]
    else:
        pats = []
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
    sources: list[str] = []
    for line in Path(args.pairs).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        lic = r.get("license", "")
        if not lic.startswith("CC0"):
            continue
        if args.source_filter and r.get("source") != args.source_filter:
            continue
        tgt = r.get("tgt_ref") or r.get("tgt")
        src = r.get("src") or r.get("src_ref")
        if tgt:
            targets.append(v.normalize_text(tgt))
        if src:
            sources.append(v.normalize_text(src))
        if args.rows and len(targets) >= args.rows:
            break
    if not targets:
        raise SystemExit("no targets loaded - check --pairs / --source-filter")

    cards = [json.loads(l) for l in Path(args.cards).read_text(encoding="utf-8").splitlines() if l.strip()]
    rows: list[dict] = []
    for c in cards:
        for cons in c.get("output_constraints") or []:
            kind = cons.get("kind")
            if kind in UNMEASURABLE:
                # Explicit, not silent: this ruler measures target-side regex firing only.
                rows.append({"card": c["id"], "kind": kind, "patterns": [], "level": "n/a",
                             "targets_matched": None, "match_rate": None, "verdict": "not_measured",
                             "causes": ["kind consumes something other than a target-side regex"]})
                continue
            pats, level = patterns_of(v, _C(cons))
            if not pats:
                rows.append({"card": c["id"], "kind": kind, "patterns": [], "level": "none",
                             "targets_matched": None, "match_rate": None, "verdict": "no_pattern",
                             "causes": ["declares no pattern: the validator abstains on it"]})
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

            # A source_conditional also has an applicability guard on the SOURCE side. Its death is a
            # third failure mode: the rule never applies anywhere, so it contributes no checks while
            # looking like a live inclusion.
            sp = cons.get("source_pattern")
            if kind == "source_conditional" and sp:
                shits = 0
                for s in sources:
                    m, _how = v._pattern_hits(sp, s, "sentence")
                    if m:
                        shits += 1
                rows.append({"card": c["id"], "kind": "source_guard", "patterns": [sp],
                             "level": "sentence", "targets_matched": shits,
                             "match_rate": round(shits / max(1, len(sources)), 6),
                             "verdict": "live" if shits else "dead_source_guard",
                             "causes": ([] if shits else
                                        ["source cue absent from every professional source: the rule "
                                         "is never applicable"])})

    inert = [r for r in rows if r["verdict"] == "inert_obligation"]
    tooth = [r for r in rows if r["verdict"] == "toothless_guard"]
    deadsrc = [r for r in rows if r["verdict"] == "dead_source_guard"]
    out = {"cards": len(cards), "targets": len(targets), "sources": len(sources),
           "constraints_measured": len(rows),
           "inert_obligation": len(inert), "toothless_guard": len(tooth),
           "dead_source_guard": len(deadsrc),
           "not_measured": sum(1 for r in rows if r["verdict"] == "not_measured"),
           "no_pattern": sum(1 for r in rows if r["verdict"] == "no_pattern"),
           # `not_measured` and `no_pattern` rows are NEITHER live nor dead: counting them as live is
           # how an audit over-reports coverage.
           "live": sum(1 for r in rows if r["verdict"] == "live"),
           "measurable": sum(1 for r in rows if r["verdict"] not in ("not_measured", "no_pattern")),
           "cause_tally": {}, "rows": rows,
           "verdict_definitions": {
               "inert_obligation": "inclusion whose pattern matches nothing: constant, and a "
                                   "guaranteed false penalty on every pair it governs",
               "toothless_guard": "forbidden form whose pattern matches nothing: can never penalise",
               "dead_source_guard": "source-derived applicability cue absent from every professional "
                                    "source: the constraint is never applicable, so it contributes no "
                                    "check while its target pattern looks live",
               "not_measured": "constraint kind outside this ruler (pos_conditional, llm_check, ...): "
                               "reported so skipped kinds are not mistaken for clean kinds"}}
    for r in rows:
        for cs in r["causes"]:
            out["cause_tally"][cs] = out["cause_tally"].get(cs, 0) + 1

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"targets={len(targets)} sources={len(sources)} constraints={len(rows)} "
          f"measurable={out['measurable']} live={out['live']} "
          f"inert_obligation={len(inert)} toothless_guard={len(tooth)} "
          f"dead_source_guard={len(deadsrc)} not_measured={out['not_measured']} "
          f"no_pattern={out['no_pattern']}")
    for r in inert:
        print(f"  INERT  {r['card']:16s} {r['kind']:22s} {r['patterns'][0][:46]!r} "
              f"{'| ' + '; '.join(r['causes']) if r['causes'] else ''}")
    for r in tooth:
        print(f"  TOOTH  {r['card']:16s} {r['kind']:22s} {r['patterns'][0][:46]!r}")
    for r in deadsrc:
        print(f"  DEADSRC {r['card']:16s} source_pattern {r['patterns'][0][:40]!r}")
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
