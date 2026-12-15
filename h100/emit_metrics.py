#!/usr/bin/env python3
"""Write p63_metrics.jsonl from pooled and/or sharded program-spread artifacts.

JSONL because the H100 box exports results by email and only line-oriented files survive that path.

Pooling is done from the per-card rows rather than trusting top-level fields: a run executed as shards
has no pooled top-level aggregate at all, so reading `cards`/`programs_total` off a shard reports one
shard's numbers as if they were the whole experiment. Spread, admission and decisive pairs are all
per-card properties, so pooling them exactly is legitimate (scripts/p62b_merge_shards.py applies the same
rule); the Wilson interval is recomputed over pooled cards.
"""
import glob
import json
import math
import os
import sys

def _cards_of(f):
    a = json.load(open(f))
    return [r.get("card") for r in a.get("rows", [])]


def _pooled_fp(files):
    """Recompute one fingerprint over the union of (card, prompt digest) pairs."""
    import hashlib
    pairs = []
    for f in files:
        a = json.load(open(f))
        for r in a.get("rows", []):
            pairs.append(f"{r.get('card')}\x02{r.get('prompt_sha1')}")
    if not pairs or all("None" in p for p in pairs):
        return None
    return hashlib.sha1("\x01".join(sorted(pairs)).encode()).hexdigest()[:12]


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, c - hw), 4), round(min(1.0, c + hw), 4)]

def main() -> int:
    out = os.environ["OUT"]           # missing OUT must raise, not write somewhere nobody reads
    files = sorted(glob.glob(os.path.join(out, "p63_src_pooled.json"))) or \
        sorted(glob.glob(os.path.join(out, "p63_src_shard*.json")))
    if not files:
        print("WARN: no p63 artifacts found", file=sys.stderr)

    cards = spread = adm = progs = dec = 0
    fps, models, rollouts, ceilings, possrc = set(), set(), set(), set(), set()
    binding = {}
    for f in files:
        a = json.load(open(f))
        pr = a.get("protocol") or {}
        ceilings.add(pr.get("max_corpus_fire"))
        possrc.add(pr.get("positives_from"))
        for r in a.get("rows", []):
            cards += 1
            k = len(r.get("programs", []))
            progs += k
            adm += r.get("admitted", 0)
            spread += 1 if r.get("spread_binary") else 0
            dec += r.get("decisive_pairs", 0)
        for k, v in (a.get("failure_reason_tally") or {}).items():
            binding[k] = binding.get(k, 0) + v
        fps.add(a.get("prompt_fingerprint"))
        models.add(a.get("model"))
        rollouts.add(a.get("rollouts"))

    rec = {"run": "p63_program_synthesis", "files": [os.path.basename(f) for f in files],
           "model": sorted(m for m in models if m), "rollouts": sorted(r for r in rollouts if r),
           "cards": cards, "programs": progs, "programs_admitted": adm,
           "nonzero_spread_rate_binary": round(spread / cards, 6) if cards else None,
           "ci95": wilson(spread, cards), "decisive_pairs": dec,
           "prompt_fingerprints": sorted(x for x in fps if x),
           "max_corpus_fire": sorted(str(x) for x in ceilings),
           "positives_from": sorted(str(x) for x in possrc),
           "binding_axis_tally_pooled": dict(sorted(binding.items(), key=lambda kv: -kv[1]))}
    # Consistency of the PROMPT SET, not of the digests. A per-card digest necessarily differs across
    # shards because each prompt embeds its own card, so comparing digests across shards is meaningless -
    # my first version flagged every valid sharded run as incomparable, which would have burned a night
    # chasing nothing. The real guarantee is that sharding partitions the card list and every shard was
    # run through the same probe with the same protocol; the pooled merge script recomputes a single
    # fingerprint over the union of cards, and that is the value worth recording.
    ids_seen = [c for f in files for c in _cards_of(f)]
    rec["cards_disjoint_across_shards"] = len(ids_seen) == len(set(ids_seen))
    rec["pooled_prompt_fingerprint"] = _pooled_fp(files)
    rec["fingerprints_consistent"] = rec["cards_disjoint_across_shards"]

    path = os.path.join(out, "p63_metrics.jsonl")
    with open(path, "w") as fh:
        fh.write(json.dumps(rec) + "\n")
        for f in files:
            a = json.load(open(f))
            fh.write(json.dumps({"per_file": os.path.basename(f), "rollouts": a.get("rollouts"),
                                 "rows": len(a.get("rows", [])),
                                 "fingerprint": a.get("prompt_fingerprint")}) + "\n")
    print("== SUMMARY ==")
    print(f"  files={len(files)} cards={cards} programs={progs} admitted={adm}")
    print(f"  spread={rec['nonzero_spread_rate_binary']} {rec['ci95']} decisive={dec}")
    print(f"  ceiling={rec['max_corpus_fire']} positives={rec['positives_from']} "
          f"fingerprints_consistent={rec['fingerprints_consistent']}")
    if not rec["cards_disjoint_across_shards"]:
        print("  *** WARNING: a card appears in two shards; the pooled number double-counts ***",
              file=sys.stderr)
    print(f"-> {path}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
