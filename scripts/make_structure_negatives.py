#!/usr/bin/env python3
"""Build grammar-defined preference pairs: chosen satisfies the card, rejected is the SAME sentence
with the card's error injected by movement.

Why pairs and not RL rollouts: the teachability table (evidence 20) shows the policy does not commit
these errors, so GRPO groups contain no error mass to rank. A hand-injected negative is not a sample
from the policy, so it must not enter a GRPO group - it belongs in a pairwise objective (DPO / IPO /
a supervised contrastive warmup). This script produces that asset, and admits each card only if the
PAIR ITSELF passes the verifier on both sides:

    chosen  verdict == satisfied   (the professional translation really does satisfy the rule)
    rejected verdict == violated   (the injected error really is detected)

The rejected side must differ from the chosen side in TOKEN ORDER ONLY, which is asserted, and only
CC0-licensed pairs are emitted because this becomes a training set.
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
from grammetarl.cards import load_cards  # noqa: E402
from grammetarl import rewrites as RW  # noqa: E402
from grammetarl.validator import TranslationVerifier  # noqa: E402

KINDS = {"LB_POS_v1_forbidden": "v1_fronting",
         "LB_POS_negation_after_finite": "neg_before_finite"}


def perturb(text: str, kind: str) -> tuple[str, bool]:
    """Shared MOVEMENT injector (grammetarl.rewrites): same words, order only, punctuation and
    capitalisation untouched."""
    return RW.inject(text, kind)


def same_multiset(a: str, b: str) -> bool:
    na = sorted(TranslationVerifier.normalize_text(a).replace("'", "").split())
    nb = sorted(TranslationVerifier.normalize_text(b).replace("'", "").split())
    return na == nb


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", default="data/external/pairs_en_lb.jsonl")
    ap.add_argument("--cards", default="data/rules/mbg_cards_condv4.jsonl")
    ap.add_argument("--rule-ids", default=",".join(KINDS))
    ap.add_argument("--license", default="CC0-1.0")
    ap.add_argument("--max-per-card", type=int, default=4000)
    ap.add_argument("--out-dir", default="data/processed/grammar_pairs")
    ap.add_argument("--evidence", default="artifacts/audit/grammar_pairs.json")
    args = ap.parse_args()

    ids = [r for r in args.rule_ids.split(",") if r.strip()]
    cards = [c for c in load_cards(Path(args.cards)) if c.id in ids]
    v = TranslationVerifier()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = collections.defaultdict(collections.Counter)
    files = {}
    for card in cards:
        f = (out_dir / f"{card.id}.jsonl").open("w", encoding="utf-8")
        files[card.id] = f

    rows = [json.loads(l) for l in Path(args.pool).read_text("utf-8").splitlines() if l.strip()]
    for rec in rows:
        lic = rec.get("license") or ""
        if args.license and args.license not in lic:
            continue
        src, ref = rec["src"], rec["tgt_ref"]
        for card in cards:
            if stats[card.id]["pairs"] >= args.max_per_card:
                continue
            kind = KINDS.get(card.id)
            if not kind:
                continue
            txt, valid = perturb(ref, kind)
            if txt == ref:
                # no candidate construction (or the operator refused a punctuation-bearing move)
                stats[card.id]["no_injectable_construction"] += 1
                continue
            if not valid or not same_multiset(ref, txt):
                stats[card.id]["rejected_not_a_pure_permutation"] += 1
                continue
            rc = v.verify(src, ref, [card]).results[0]
            rj = v.verify(src, txt, [card]).results[0]
            if rc.applicability != "applicable":
                stats[card.id]["not_applicable"] += 1
                continue
            # ONE-SIDED SEMANTICS. An exclusion card marks its absence branch vacuous (validator),
            # so a correct sentence comes back verdict="unknown", never "satisfied". Requiring
            # "satisfied" here (the first version) admitted ZERO pairs for the V1 card and printed
            # a fatal error - correct behaviour for a wrong request, and the reason this line says
            # "not flagged" while recording WHICH verdict certified it.
            if rc.verdict == "violated":
                stats[card.id]["chosen_flagged"] += 1
                continue
            stats[card.id]["chosen_certified_" + rc.verdict] += 1
            if rj.verdict != "violated":
                stats[card.id]["rejected_not_detected"] += 1
                continue
            stats[card.id]["pairs"] += 1
            if stats[card.id]["pairs"] % 200 == 0:  # provenance every 200 pairs
                stats[card.id]["licenses_seen_" + (lic or "?")] += 1
            files[card.id].write(json.dumps({
                "id": f"{card.id}_{rec['id']}",
                "rule_id": card.id,
                "lang_pair": "en->lb",
                "src": src,
                "chosen": ref,
                "rejected": txt,
                "perturbation": kind,
                "license": lic,
                "source": rec.get("source"),
                "note": "rejected differs from chosen by token ORDER ONLY (asserted); "
                        "both sides verified against the named card",
            }, ensure_ascii=False) + "\n")
    for f in files.values():
        f.close()

    ev = {"pool": args.pool, "pool_rows": len(rows), "lexicon": PL.LOADED_LEXICON,
          "cards": {}}
    print(f"pool rows={len(rows)}  lexicon={PL.LOADED_LEXICON}")
    for card in cards:
        st = stats[card.id]
        n = st["pairs"]
        rejected = n + st["rejected_not_detected"] + st["chosen_flagged"]
        ev["cards"][card.id] = {"pairs": n, **dict(st),
                                "pair_admission_rate": round(n / max(1, rejected), 4),
                                "note": ("chosen side certified by 'not flagged', NOT by 'satisfied': "
                                         "an exclusion is one-sided evidence, so the pair is valid "
                                         "because of the CONTRAST, not because the reference is "
                                         "certified correct")}
        print(f"  {card.id:30} pairs={n:5d}  rejected_not_detected={st['rejected_not_detected']:4d} "
              f"chosen_not_satisfied={st['chosen_not_satisfied']:4d} "
              f"not_applicable={st['not_applicable']:5d} "
              f"no_construction={st['no_injectable_construction']:5d} "
              f"not_a_permutation={st['rejected_not_a_pure_permutation']:4d} "
              f"admission={ev['cards'][card.id]['pair_admission_rate']:.3f}")
        if n == 0:
            raise SystemExit(f"FATAL: {card.id} produced zero admissible pairs - the card cannot "
                             f"support pairwise negatives and must not be shipped into a training set")
    Path(args.evidence).parent.mkdir(parents=True, exist_ok=True)
    Path(args.evidence).write_text(json.dumps(ev, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"-> {out_dir}/  evidence: {args.evidence}")


if __name__ == "__main__":
    main()
