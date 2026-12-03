#!/usr/bin/env python3
"""Measure the axis the certification protocol is blind to for CUE rules: missed applicability.

`source_conditional` derives applicability from a source-side cue ("if", "than", "our"). Discrimination
cannot test that (corrupting a one-token cue flips the check by construction - every candidate scores
discrimination 1.00), and agreement only looks at pairs where the cue already fired. So the protocol says
nothing about how often the rule goes blind on a real phenomenon instance.

This probe measures it model-free, using the professional references as the evidence that a phenomenon is
present: for each cue constraint, count pairs where the reference realizes one of the target forms but the
source does not contain the cue. That is an UPPER bound on missed applicability, because a target form can
also appear for other reasons (a homophone, a different construction that happens to share a word) - so the
probe prints samples per constraint for manual audit, and the honest metric is the pair of counts, not a
single rate.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grammetarl.cards import load_cards  # noqa: E402
from grammetarl.validator import TranslationVerifier  # noqa: E402


def constraint_forms(oc: dict) -> list[str]:
    forms = [f for f in (oc.get("values") or []) if f]
    if oc.get("value"):
        forms.append(oc["value"])
    return forms


def probe(cards: list, rule_ids: set[str], pairs_path: Path, source_filter: str,
          verifier: TranslationVerifier, samples_per_rule: int,
          evidence_overrides: dict[str, str]) -> dict:
    """One row per (rule, constraint) PLUS one row per rule with the UNION of that card's cues and forms.

    The rule-level union matters: LB_946a24dd25d6 has separate constraints for my/his/her/its, our and
    their, so a reference `eis` under an English 'our' is covered by a sibling constraint and must not be
    counted as a blind spot of the rule.
    """
    rows = []
    for c in cards:
        if rule_ids and c.id not in rule_ids:
            continue
        cons = [oc for oc in c.output_constraints
                if oc.kind == "source_conditional" and oc.source_pattern and constraint_forms(oc.model_dump())]
        scopes = [(i, oc) for i, oc in enumerate(cons)] + [(None, None)] if cons else []
        for i, oc in scopes:
            union = i is None
            if union:
                src_pats = [o.source_pattern for o in cons]
                forms = [f for o in cons for f in constraint_forms(o.model_dump())]
            else:
                src_pats = [oc.source_pattern]
                forms = constraint_forms(oc.model_dump())
            if union and len(cons) < 2:
                continue
            evidence = evidence_overrides.get("*" if union else f"{c.id}#{i}") or \
                       evidence_overrides.get(c.id if union else c.id)
            if evidence:
                forms = [evidence]
            try:
                src_res = [re.compile(sp) for sp in src_pats]
                form_res = [re.compile(f) for f in forms]
            except re.error as exc:
                rows.append({"rule_id": c.id, "constraint_index": i, "error": f"unparsable: {exc}"})
                continue
            both = cue_only = form_only = neither = 0
            samples = []
            with pairs_path.open("r", encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    if source_filter and rec.get("source") != source_filter:
                        continue
                    s = verifier.normalize_text(rec["src"])
                    t = verifier.normalize_text(rec["tgt_ref"])
                    has_cue = any(rx.search(s) for rx in src_res)
                    hit = next((rx for rx in form_res if rx.search(t)), None)
                    if has_cue and hit:
                        both += 1
                    elif has_cue:
                        cue_only += 1
                    elif hit:
                        form_only += 1
                        if len(samples) < samples_per_rule:
                            m = hit.search(t)
                            samples.append({"src": rec["src"][:160], "ref": rec["tgt_ref"][:160],
                                            "form": t[max(0, m.start() - 25):m.end() + 25]})
                    else:
                        neither += 1
            evidenced = both + form_only
            rows.append({
                "rule_id": c.id, "constraint_index": i, "scope": "rule_union" if union else "constraint",
                "source_patterns": src_pats, "forms": forms,
                "evidence_override": evidence,
                "cue_and_form": both, "cue_without_form": cue_only,
                "form_without_cue": form_only, "neither": neither,
                "missed_applicability_rate": (form_only / evidenced) if evidenced else None,
                "cue_precision_proxy": (both / (both + cue_only)) if (both + cue_only) else None,
                "note": ("missed_applicability_rate is an UPPER bound: a reference may realize a target "
                         "form for an unrelated reason; audit the samples"),
                "samples_form_without_cue": samples,
            })
    return {"pairs": str(pairs_path), "source_filter": source_filter, "constraints": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cards", default="data/rules/mbg_cards_condv3.jsonl")
    ap.add_argument("--pairs", default="data/external/pairs_en_lb.jsonl")
    ap.add_argument("--source-filter", default="techgov_lu_en")
    ap.add_argument("--quality", default="artifacts/audit/rule_quality_condv3_heldout.json",
                    help="three-axis matrix; its usable ids become the rule filter ('' to probe all)")
    ap.add_argument("--rule-ids", default="", help="explicit comma list (overrides --quality)")
    ap.add_argument("--samples-per-rule", type=int, default=6)
    ap.add_argument("--evidence-patterns", default="",
                    help="JSON {rule_id | 'rule_id#constraint_index' | '*': regex} replacing bare form "
                         "matching on the reference side; use it where a target form is homophonous "
                         "(wéi = 'than' AND 'how', all = 'every' AND an adverb)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    evidence_overrides = (json.loads(Path(args.evidence_patterns).read_text("utf-8"))
                          if args.evidence_patterns else {})

    ids: set[str] = set()
    if args.rule_ids:
        ids = {x.strip() for x in args.rule_ids.split(",") if x.strip()}
    elif args.quality and Path(args.quality).exists():
        # the three-axis matrix is keyed by rule id with a `usable` verdict (rule_quality_matrix.py)
        q = json.loads(Path(args.quality).read_text("utf-8"))
        if isinstance(q, dict):
            ids = {rid for rid, v in q.items() if isinstance(v, dict) and v.get("usable")}
        else:
            ids = {r["rule_id"] for r in q.get("rules", []) if r.get("usable")}
        print(f"rule filter from {args.quality}: {sorted(ids)}")
    out = probe(load_cards(Path(args.cards)), ids, Path(args.pairs), args.source_filter,
                TranslationVerifier(), args.samples_per_rule, evidence_overrides)
    out["evidence_overrides"] = evidence_overrides
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1, ensure_ascii=False)

    print(f"rules probed: {sorted({r['rule_id'] for r in out['constraints']})}")
    print(f"{'rule':22s} {'scope':12s} {'cue+form':>9} {'cue-only':>9} {'form-only':>10} "
          f"{'miss>=':>8} {'prec~':>7}")
    for r in out["constraints"]:
        if "error" in r:
            print(f"{r['rule_id']:22s} ERROR {r['error']}")
            continue
        miss = r["missed_applicability_rate"]
        prec = r["cue_precision_proxy"]
        print(f"{r['rule_id']:22s} {r.get('scope','?'):12s} {r['cue_and_form']:>9} "
              f"{r['cue_without_form']:>9} {r['form_without_cue']:>10} "
              f"{(f'{miss:.2f}' if miss is not None else '-'):>8} "
              f"{(f'{prec:.2f}' if prec is not None else '-'):>7}"
              f"{('  evidence=' + r['evidence_override']) if r.get('evidence_override') else ''}")
        for s in r["samples_form_without_cue"][:3]:
            print(f"    blind: [{s['form']}]  src: {s['src'][:70]}")
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
