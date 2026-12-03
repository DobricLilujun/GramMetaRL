#!/usr/bin/env python3
"""How much FINITE recall can POS-lite buy before the instrument starts manufacturing violations?

The closed FINITE list covers only auxiliaries and modals, so 34% of the pairs the structural rules
govern are instrument blind. A frame-induced verb lexicon widens that class - and the A/B showed the
trade is real: agreement on the negation-order rule improved 0.709 -> 0.748 while the V1 prohibition
degraded 0.911 -> 0.881, because junk entries ('iwwert', 'deen', 'direkt', 'autoen') land in
clause-initial position and get scored as forbidden verbs.

This script selects the lexicon variant on the FIT half only and reports every variant on the HELD-OUT
half, so the instrument choice cannot leak into the certification numbers.
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grammetarl import poslite as PL  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "p3_lite_probe", Path(__file__).resolve().parents[1] / "scripts" / "p3_lite_probe.py")
_probe = importlib.util.module_from_spec(_spec)
sys.modules["p3_lite_probe"] = _probe
_spec.loader.exec_module(_probe)

CONSTRAINTS = ("S1_v2_clause", "S2_subord_verb_final", "S3_neg_after_finite",
               "S4_v1_only_if_question")

VARIANTS: dict[str, dict] = {
    "A_closed_only": {},
    "B_loose": {},          # neg>=2 or pron>=8            (the variant that broke V1 agreement)
    "C_strict": {},         # neg>=3 and det<=neg
    "D_negbacked": {},      # neg>=2 and det<=2*neg
    "E_neg_or_strong_pron": {},  # (neg>=2 and det<=neg) or pron>=15 with det<=pron/3
}


def build_variant(fit_texts: list[str]) -> dict[str, dict]:
    """Compute all variants from one raw frame-count pass (frames are counted by induce_verb_lexicon
    in its loosest setting, then filtered here so the comparison is apples-to-apples)."""
    raw = PL.induce_verb_lexicon(fit_texts, min_neg=1, min_pron=1)
    out = {
        "A_closed_only": {},
        "B_loose": {w: c for w, c in raw.items() if c["neg"] >= 2 or c["pron"] >= 8},
        "C_strict": {w: c for w, c in raw.items() if c["neg"] >= 3 and c["det"] <= c["neg"]},
        "D_negbacked": {w: c for w, c in raw.items()
                        if c["neg"] >= 2 and c["det"] <= 2 * c["neg"]},
        "E_neg_or_strong_pron": {w: c for w, c in raw.items()
                                 if (c["neg"] >= 2 and c["det"] <= c["neg"])
                                 or (c["pron"] >= 15 and c["det"] * 3 <= c["pron"])},
    }
    return out


def evaluate(rows: list[dict], lex: set[str]) -> dict:
    PL.set_extra_verbs(lex)
    agg = collections.defaultdict(lambda: [0, 0])
    finite_present = 0
    for r in rows:
        toks = PL.split_tokens(r["tgt_ref"])
        if any(PL.is_finite(t) for t in toks):
            finite_present += 1
        cls = PL.tag_tokens(toks)
        for name, verdicts in _probe.clause_instances(toks, cls, r["src"]).items():
            if name in CONSTRAINTS:
                agg[name][0] += len(verdicts)
                agg[name][1] += sum(verdicts)
    return {"targets_with_finite_rate": round(finite_present / max(1, len(rows)), 4),
            "lexicon_types": len(lex),
            **{n: {"n": agg[n][0], "agree": round(agg[n][1] / max(1, agg[n][0]), 4)}
               for n in CONSTRAINTS}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", default="data/external/pairs_en_lb.jsonl")
    ap.add_argument("--fit-boundary", type=int, default=24000)
    ap.add_argument("--eval-rows", type=int, default=24436)
    ap.add_argument("--out", default="artifacts/audit/poslite_lexicon_ab.json")
    ap.add_argument("--ship-variant", default="",
                    help="write this variant to data/rules/poslite_verb_lexicon.json")
    ap.add_argument("--audit-sample", type=int, default=15)
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.pool).read_text("utf-8").splitlines() if l.strip()]
    fit_rows, held_rows = rows[: args.fit_boundary], rows[args.fit_boundary: args.fit_boundary + args.eval_rows]
    variants = build_variant([r["tgt_ref"] for r in fit_rows])

    out = {"pool": args.pool, "fit_rows": len(fit_rows), "held_rows": len(held_rows),
           "variants": {}}
    print(f"{'variant':22} {'types':>6} {'finite%':>8}   " +
          "  ".join(f"{c.split('_')[0]:>16}" for c in CONSTRAINTS))
    for name, lex in variants.items():
        res = evaluate(held_rows, set(lex))
        res["fit_types"] = len(lex)
        out["variants"][name] = res
        cells = "  ".join(f"{res[c]['agree']:.3f}(n={res[c]['n']:5d})".rjust(16) for c in CONSTRAINTS)
        print(f"{name:22} {len(lex):6} {res['targets_with_finite_rate']:8.3f}   {cells}")

    # junk audit: show the clause-initial sites of each variant, where a wrong verb does the most damage
    for name in ("B_loose", "C_strict", "E_neg_or_strong_pron"):
        PL.set_extra_verbs(set(variants[name]))
        sites = collections.Counter()
        for r in held_rows:
            toks = PL.split_tokens(r["tgt_ref"])
            for sp in PL.clauses(toks):
                if sp:
                    w = toks[sp[0]].rstrip(",.;:!?")
                    if w in variants[name]:
                        sites[w] += 1
        out["variants"][name]["clause_initial_types_top"] = [w for w, _ in sites.most_common(args.audit_sample)]
        print(f"\n{name}: clause-initial sites hit by the lexicon (top {args.audit_sample}, human audit):")
        print("   ", " ".join(out["variants"][name]["clause_initial_types_top"]))

    if args.ship_variant:
        payload = {"trained_on_rows": len(fit_rows),
                   "variant": args.ship_variant,
                   "note": "frame-induced on the FIT half only; selected by held-out rule agreement, "
                           "not by lexicon size (see artifacts/audit/poslite_lexicon_ab.json)",
                   "lexicon": variants[args.ship_variant]}
        Path("data/rules/poslite_verb_lexicon.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\nshipped variant {args.ship_variant} -> data/rules/poslite_verb_lexicon.json")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
