#!/usr/bin/env python3
"""P6.3c - re-score every STORED rule program under a corrected corpus axis. Zero model calls.

The control (artifacts/audit/p63_own_pattern_control.json) showed the four-axis oracle admits 1 of the 34
rules it was BUILT to grade, and the axis binding most often is `corpus too high`. That is a design error
in my own instrument: a grammar rule's corpus firing rate is its COVERAGE, and real grammar is frequent
(`net` fires on 20.8% of professional sentences; the certified comparative rule on 11.4%). A band with a
5% ceiling rejects near-constant patterns and real rules alike.

Raw axis counts are computed ONCE per program and each setting's admission is derived analytically - the
corpus hit count does not depend on the band, and re-scanning the corpus per setting made this script
indistinguishable from a hang.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location("p62b", ROOT / "scripts" / "p62b_program_spread.py")
p62b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p62b)


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    hw = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, c - hw), 4), round(min(1.0, c + hw), 4)]


class Shim:
    """Band semantics only. min_heldout_hit < 0 means the held-out axis does not gate."""
    level_mode = "both"
    corpus_token_subsample = 400
    max_pattern_len = 400
    min_example_hit = 1.0
    max_minimal_fire = 0.10
    require_heldout = True

    def __init__(self, min_fire, max_fire, min_heldout_hit=0.5):
        self.min_corpus_fire = min_fire
        self.max_corpus_fire = max_fire
        self.min_heldout_hit = min_heldout_hit


def admit(pr, s):
    """Derive admission analytically from raw axis values."""
    fails = []
    if (pr["ex"] or 0) < s.min_example_hit:
        fails.append("examples")
    if s.min_heldout_hit >= 0 and pr["ho"] is not None and pr["ho"] < s.min_heldout_hit:
        fails.append("held-out")
    if pr["cf"] is None:
        fails.append("invalid")
    elif pr["cf"] > s.max_corpus_fire:
        fails.append("corpus(near-constant)" if s.max_corpus_fire > 0.5 else "corpus(too-high)")
    elif pr["cf"] < s.min_corpus_fire:
        fails.append("corpus(inert)")
    if (pr["mf"] or 0) > s.max_minimal_fire:
        fails.append("minimal")
    if (pr["len"] or 0) > s.max_pattern_len:
        fails.append("length")
    return (not fails), (fails[0] if fails else "")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("artifacts", nargs="+")
    ap.add_argument("--cards", default="data/rules/mbg_cards_condv4_reward.jsonl")
    ap.add_argument("--relevance", default="artifacts/audit/relevance_audit_condv4.json")
    ap.add_argument("--pairs", default="data/external/pairs_en_lb.jsonl")
    ap.add_argument("--corpus", type=int, default=1200)
    ap.add_argument("--heldout-max", type=int, default=40)
    ap.add_argument("--min-heldout", type=int, default=5)
    ap.add_argument("--card-ids", default="")
    ap.add_argument("--min-fire", type=float, default=0.002)
    ap.add_argument("--near-constant", type=float, default=0.85)
    ap.add_argument("--out", default="artifacts/audit/p63_rescored_corpus_axis.json")
    args = ap.parse_args()

    audit = json.loads(Path(args.relevance).read_text("utf-8"))
    live = {r["card"] for r in audit.get("rows", []) if r["verdict"] == "live"}
    pool = [json.loads(l) for l in Path(args.pairs).read_text("utf-8").splitlines()
            if l.strip() and json.loads(l).get("source") == "techgov_lu_en"]
    corpus = [r["tgt_ref"] for r in pool][:args.corpus]
    cards = {c["id"]: c for c in p62b.prepare_cards(args, pool, live)}

    # Widest possible band: used only to obtain raw axis counts, never to judge.
    probe = Shim(args.min_fire, 1.01, -1.0)
    settings = {
        "old_band_0.002_0.05": Shim(args.min_fire, 0.05),
        "near_constant_0.85": Shim(args.min_fire, args.near_constant),
        "near_constant_0.85_no_heldout": Shim(args.min_fire, args.near_constant, -1.0),
    }
    out = {"protocol": {"min_fire": args.min_fire, "near_constant": args.near_constant,
                        "corpus": len(corpus), "cards_reprepared": len(cards),
                        "why": "the old 0.05 ceiling rejects real grammar: measured own-pattern firing "
                               "is 0.05-0.97 on 12 of 34 rules"},
           "regimes": {}}

    for f in args.artifacts:
        art = json.loads(Path(f).read_text("utf-8"))
        if any("programs" not in r for r in art.get("rows", [])):
            raise SystemExit(
                f"FATAL: {f} has rows without stored programs - this is a POOLED artifact written by "
                "p62b_merge_shards.py, which drops programs on purpose. Re-score the shard files "
                "instead (they are what contain the patterns).")
        raw = []
        for row in art["rows"]:
            c = cards.get(row["card"])
            if c is None:
                continue
            prs = []
            for pg in row["programs"]:
                pat = pg.get("pattern")
                r = p62b.score_candidate(pat, c, corpus, probe) if pat else None
                prs.append(None if not (r and r.get("ok")) else
                           {"ex": r.get("example_hit"), "ho": r.get("heldout_hit"),
                            "cf": r.get("corpus_fire_rate"), "mf": r.get("minimal_fire_rate"),
                            "len": r.get("pattern_len")})
            raw.append((c, prs))
            print(f"  scored {row['card']} ({len(prs)} programs)", flush=True)

        per = {}
        for name, s in settings.items():
            n_cards = adm_cards = spread_b = spread_g = decisive = pairs_total = 0
            adm_progs = progs_total = 0
            binding: dict[str, int] = {}
            for _c, prs in raw:
                vb, vg, adm = [], [], 0
                for pr in prs:
                    progs_total += 1
                    if pr is None:
                        vb.append(0.0)
                        vg.append(0.0)
                        binding["unparsable_or_invalid"] = binding.get("unparsable_or_invalid", 0) + 1
                        continue
                    ok, why = admit(pr, s)
                    vb.append(1.0 if ok else 0.0)
                    vg.append(round(min(pr["ex"] or 0.0, 1.0)
                                    * (pr["ho"] if pr["ho"] is not None else (pr["ex"] or 0.0)), 6))
                    if ok:
                        adm += 1
                        adm_progs += 1
                    else:
                        binding[why] = binding.get(why, 0) + 1
                n_cards += 1
                adm_cards += 1 if adm else 0
                spread_b += 1 if len(set(vb)) > 1 else 0
                spread_g += 1 if len(set(vg)) > 1 else 0
                k = len(vb)
                pairs_total += k * (k - 1) // 2
                decisive += adm * (k - adm)
            per[name] = {"cards": n_cards, "programs": progs_total,
                         "programs_admitted": adm_progs, "cards_with_any_admitted": adm_cards,
                         "nonzero_spread_rate_binary": round(spread_b / max(1, n_cards), 6),
                         "nonzero_spread_rate_binary_ci95": wilson(spread_b, max(1, n_cards)),
                         "nonzero_spread_rate_graded": round(spread_g / max(1, n_cards), 6),
                         "decisive_pairs": decisive, "pairs_total": pairs_total,
                         "binding_axis_over_rejected": dict(
                             sorted(binding.items(), key=lambda kv: -kv[1]))}
        out["regimes"][Path(f).name] = {"model": art.get("model"), "rollouts": art.get("rollouts"),
                                        "protocol": art.get("protocol"), "per_corpus_axis": per}
        o, nw = per["old_band_0.002_0.05"], per["near_constant_0.85"]
        print(f"{Path(f).name:50s} k={art.get('rollouts'):2d} | OLD band adm {o['programs_admitted']:3d} "
              f"spread {o['nonzero_spread_rate_binary']:.1%} dec {o['decisive_pairs']:4d} | "
              f"NEW adm {nw['programs_admitted']:3d} spread {nw['nonzero_spread_rate_binary']:.1%} "
              f"[{nw['nonzero_spread_rate_binary_ci95'][0]:.1%}-"
              f"{nw['nonzero_spread_rate_binary_ci95'][1]:.1%}] dec {nw['decisive_pairs']:4d}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), "utf-8")
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
