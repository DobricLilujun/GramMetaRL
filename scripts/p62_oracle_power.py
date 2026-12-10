"""P6.2a - how much can a miner do WITHOUT a language model?

The P6.2 line (paper/research_plans/P6_*.md) proposes training a policy to write rule predicates.
That is only worth building if the task has headroom: if the four trivial candidate families in
`grammetarl/formal/predicate_synthesis.py` already admit a predicate for most cards, a model adds
nothing and the bottleneck is the DSL, not the policy. This script measures that ceiling before any
model is consulted.

Run from the p6 worktree. Cards are read from the main checkout because this branch's schema does
not know `source_conditional` / `pos_conditional`; the synthesiser only needs `examples`, so the
cards are rebuilt as plain objects rather than validated.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grammetarl.formal.card_analysis import Alphabet  # noqa: E402
from grammetarl.formal.predicate_synthesis import candidates_for, negative_targets  # noqa: E402

MAIN = Path("/raid/yewei/projects_yewei/GramMetaRL")
PAIRS = MAIN / "data" / "external" / "pairs_en_lb.jsonl"
CARDS = MAIN / "data" / "rules" / "mbg_cards_condv4_reward.jsonl"
RELEVANCE = MAIN / "artifacts" / "audit" / "relevance_audit.json"
NOTE = re.compile(r"\s*\[[^\]]*\]\s*")  # example targets carry bracketed IPA notes


def load_pool() -> list[dict]:
    out = []
    for line in PAIRS.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("license", "").startswith("CC0") and r.get("tgt_ref") and r.get("src"):
            out.append(r)
    return out


def main() -> None:
    pool = load_pool()
    alpha = Alphabet(tuple(sorted({c for r in pool[:4000] for c in r["tgt_ref"]})))
    live = set()
    if RELEVANCE.exists():
        rows = json.loads(RELEVANCE.read_text(encoding="utf-8")).get("rows", [])
        by = {}
        for r in rows:
            by.setdefault(r["card"], []).append(r["verdict"])
        live = {cid for cid, vs in by.items() if any(v == "live" for v in vs)}

    tally: dict[str, int] = {}
    admitted_live: list[str] = []
    not_admitted_live: list[str] = []
    cards = [json.loads(l) for l in CARDS.read_text(encoding="utf-8").splitlines() if l.strip()]
    for c in cards:
        exs = []
        for e in c.get("examples") or []:
            tgt = NOTE.sub(" ", e.get("target_sentence") or "").strip()
            exs.append(SimpleNamespace(source_sentence=(e.get("source_sentence") or "").strip(),
                                       target_sentence=tgt))
        ns = SimpleNamespace(id=c["id"], examples=exs)
        negs = negative_targets({c["id"]}, pool)
        cands = candidates_for(ns, negs, alpha)
        acc = [x for x in cands if x.accepted]
        reason = cands[0].reason if len(cands) == 1 else ("admitted" if acc else "no candidate passed")
        tally[reason] = tally.get(reason, 0) + 1
        if c["id"] in live:
            (admitted_live if acc else not_admitted_live).append(c["id"])

    out = {"cards": len(cards), "pool": len(pool), "cards_live_per_relevance": len(live),
           "admitted": len(admitted_live), "not_admitted": len(not_admitted_live),
           "reason_tally": tally, "admitted_live_ids": sorted(admitted_live),
           "note": "oracle = 4 regex families (literal / suffix / prefix / source_word) admitted by "
                   "firing on >=2 own examples and firing on <=5% of unrelated professional targets"}
    p = Path("artifacts/p62_oracle_power.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"cards={out['cards']} live_per_relevance={out['cards_live_per_relevance']} "
          f"admitted_by_miner={out['admitted']} NOT_admitted={out['not_admitted']}")
    for k, v in sorted(tally.items(), key=lambda kv: -kv[1]):
        print(f"   {v:3d}  {k}")
    print(f"-> {p}")


if __name__ == "__main__":
    main()
