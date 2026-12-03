#!/usr/bin/env python3
"""How often does the policy ALREADY make the error the card detects?

The bite experiment (evidence 19.2) shows the structural detector works on injected errors. The
complement question decides teachability: on the policy's OWN output, at scale, how many rollouts
spontaneously violate the card? If that rate is ~0 while professionals sit at ~0 too, the card can
verify but cannot teach this phenomenon to this policy - and the honest move is an error model
(pairwise negatives / a weaker policy), not more corpus.

Zero model calls: scores stored rollout logs. Reports per log and per model stack, alongside the
same rate on the professional references of the same prompts, so a difference is attributable to the
policy and not to the prompt distribution.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grammetarl import poslite as PL  # noqa: E402
from grammetarl.cards import load_cards  # noqa: E402
from grammetarl.validator import TranslationVerifier  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logs", default="artifacts/p1/rollouts_*.jsonl")
    ap.add_argument("--cards", default="data/rules/mbg_cards_condv4.jsonl")
    ap.add_argument("--rule-ids", default="LB_POS_v1_forbidden,LB_POS_negation_after_finite")
    ap.add_argument("--out", default="artifacts/audit/spontaneous_violation_rates.json")
    args = ap.parse_args()

    ids = [r for r in args.rule_ids.split(",") if r.strip()]
    cards = [c for c in load_cards(Path(args.cards)) if c.id in ids]
    v = TranslationVerifier()
    out = {"lexicon": PL.LOADED_LEXICON, "cards": ids, "logs": {}}

    agg = collections.defaultdict(collections.Counter)
    for path in sorted(glob.glob(args.logs)):
        rows = [json.loads(l) for l in Path(path).read_text("utf-8").splitlines() if l.strip()]
        per_prompt: dict[str, dict] = {}
        for r in rows:
            per_prompt.setdefault(r["prompt_id"], r)
        stack = rows[0].get("policy_stack") or rows[0].get("stack") or "unknown"
        cnt = collections.Counter()
        for pid, r in per_prompt.items():
            for label, txt in (("hyp", r.get("hyp")), ("ref", r.get("tgt_ref"))):
                if not txt:
                    continue
                for card in cards:
                    res = v.verify(r["src"], txt, [card]).results[0]
                    key = (card.id, label)
                    if res.applicability != "applicable":
                        cnt[(key, "not_applicable")] += 1
                        continue
                    if any("instrument blind" in m for m in res.messages):
                        cnt[(key, "blind")] += 1
                        continue
                    cnt[(key, "governed")] += 1
                    if res.verdict == "violated":
                        cnt[(key, "violated")] += 1
        out["logs"][path] = {"rows": len(rows), "prompts": len(per_prompt), "policy_stack": stack,
                             "counts": {f"{k[0][0]}|{k[0][1]}|{k[1]}": c for k, c in cnt.items()}}
        for k, c in cnt.items():
            agg[(k[0][0], k[0][1], k[1])][stack] += c
        hv = cnt[((ids[0], "hyp"), "violated")]
        hg = cnt[((ids[0], "hyp"), "governed")]
        rg = cnt[((ids[0], "ref"), "governed")]
        rv = cnt[((ids[0], "ref"), "violated")]
        print(f"{Path(path).name:42s} prompts={len(per_prompt):4d}  "
              f"{ids[0]}: policy {hv}/{hg} ({hv / max(1, hg):.3f})  "
              f"reference {rv}/{rg} ({rv / max(1, rg):.3f})")

    tot = collections.Counter()
    for (cid, label, kind), by_stack in agg.items():
        tot[(cid, label, kind)] += sum(by_stack.values())
    combined = {f"{k[0]}|{k[1]}|{k[2]}": c for k, c in sorted(tot.items())}
    out["combined"] = combined
    print("\nCOMBINED over every stored rollout corpus:")
    for cid in ids:
        for label in ("hyp", "ref"):
            g = tot[(cid, label, "governed")]
            vio = tot[(cid, label, "violated")]
            blind = tot[(cid, label, "blind")]
            print(f"  {cid:30} {label:4s} violated {vio:4d}/{g:5d} = {vio / max(1, g):.4f} "
                  f"(instrument blind {blind})")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
