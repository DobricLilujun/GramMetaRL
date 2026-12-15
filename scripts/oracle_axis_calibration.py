#!/usr/bin/env python3
"""Calibrate the oracle's corpus axis against NAMED rules instead of taste.

Two published measurements bracket the answer, and they are the only honest way to set the ceiling:

  * `LB_9789dfb15623` (comparative, three-axis CERTIFIED) has a real constraint whose professional-text
    firing rate is 0.114. Any ceiling below that rejects a rule this project certified, which is the
    defect that made the P6.2b closure an artifact of its own instrument.
  * `LB_d121073f582e` (`\w*en`) is the repo's reference case of a VACUOUS rule: agreement 1.00,
    discrimination 5.3%, "a rule that cannot fail to penalise" (section 11). It fires on 0.812 of the
    corpus. Any ceiling above that re-admits the one thing anti-vacuity is supposed to reject.

So the ceiling must sit strictly between 0.114 and 0.812. This script sweeps it and reports, at every
value, what is admitted, the resulting advantage spread, and whether each anchor passes - so the choice
is a measurement with named witnesses rather than a constant I liked.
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
    level_mode = "both"
    corpus_token_subsample = 400
    max_pattern_len = 400
    min_example_hit = 1.0
    min_heldout_hit = 0.5
    max_minimal_fire = 0.10
    require_heldout = True

    def __init__(self, min_fire, max_fire):
        self.min_corpus_fire = min_fire
        self.max_corpus_fire = max_fire


def raw_axes(pat, card, corpus, probe):
    r = p62b.score_candidate(pat, card, corpus, probe)
    if not r.get("ok"):
        return None
    return {"ex": r.get("example_hit"), "ho": r.get("heldout_hit"), "cf": r.get("corpus_fire_rate"),
            "mf": r.get("minimal_fire_rate"), "len": r.get("pattern_len")}


def admitted(ax, s):
    if ax["ex"] is None or (ax["ex"] or 0) < s.min_example_hit:
        return False, "examples"
    if ax["ho"] is not None and ax["ho"] < s.min_heldout_hit:
        return False, "held-out"
    if ax["cf"] is None:
        return False, "invalid"
    if ax["cf"] > s.max_corpus_fire:
        return False, "corpus-high"
    if ax["cf"] < s.min_corpus_fire:
        return False, "corpus-inert"
    if (ax["mf"] or 0) > s.max_minimal_fire:
        return False, "minimal"
    return True, ""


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
    ap.add_argument("--ceilings", default="0.05,0.10,0.15,0.20,0.30,0.50,0.85")
    ap.add_argument("--certified-anchor", default="LB_9789dfb15623")
    ap.add_argument("--vacuous-anchor", default="LB_d121073f582e")
    ap.add_argument("--out", default="artifacts/audit/oracle_axis_calibration.json")
    args = ap.parse_args()

    audit = json.loads(Path(args.relevance).read_text("utf-8"))
    live = {r["card"] for r in audit.get("rows", []) if r["verdict"] == "live"}
    pool = [json.loads(l) for l in Path(args.pairs).read_text("utf-8").splitlines()
            if l.strip() and json.loads(l).get("source") == "techgov_lu_en"]
    corpus = [r["tgt_ref"] for r in pool][:args.corpus]
    cards = {c["id"]: c for c in p62b.prepare_cards(args, pool, live)}
    probe = Shim(args.min_fire, 1.01)  # widest band: raw counts only

    # One raw pass over every stored program; ceilings are applied analytically afterwards.
    programs = []
    for f in args.artifacts:
        art = json.loads(Path(f).read_text("utf-8"))
        if any("programs" not in r for r in art.get("rows", [])):
            raise SystemExit(f"FATAL: {f} is a pooled artifact without programs; pass the shards.")
        for row in art["rows"]:
            c = cards.get(row["card"])
            if c is None:
                continue
            axs = [raw_axes(pg.get("pattern"), c, corpus, probe) if pg.get("pattern") else None
                   for pg in row["programs"]]
            programs.append((Path(f).name, row["card"], axs))
            print(f"  {row['card']} {len(axs)} programs", flush=True)

    out = {"protocol": {"min_fire": args.min_fire, "corpus": len(corpus),
                        "anchors": {"certified_must_pass": args.certified_anchor,
                                    "vacuous_must_fail": args.vacuous_anchor},
                        "why": "the ceiling is set between two named measurements, not by preference"},
           "sweep": {}}
    for ceil in [float(x) for x in args.ceilings.split(",")]:
        sh = Shim(args.min_fire, ceil)
        by_art, anchors = {}, {}
        for fname, cid, axs in programs:
            d = by_art.setdefault(fname, {"cards": 0, "cards_with_adm": 0, "adm": 0, "progs": 0,
                                          "spread": 0, "decisive": 0})
            vb = []
            for ax in axs:
                d["progs"] += 1
                ok = False
                if ax is not None:
                    ok, _ = admitted(ax, sh)
                vb.append(1 if ok else 0)
                if ok:
                    d["adm"] += 1
                    if cid == args.certified_anchor:
                        anchors.setdefault("certified_admitted", 0)
                        anchors["certified_admitted"] += 1
                    if cid == args.vacuous_anchor:
                        anchors.setdefault("vacuous_admitted", 0)
                        anchors["vacuous_admitted"] += 1
            d["cards"] += 1
            k = len(vb)
            adm = sum(vb)
            d["cards_with_adm"] += 1 if adm else 0
            d["spread"] += 1 if len(set(vb)) > 1 else 0
            d["decisive"] += adm * (k - adm)
        # pooled over artifacts
        tot = {"cards": sum(d["cards"] for d in by_art.values()),
               "adm": sum(d["adm"] for d in by_art.values()),
               "progs": sum(d["progs"] for d in by_art.values()),
               "cards_with_adm": sum(d["cards_with_adm"] for d in by_art.values()),
               "decisive": sum(d["decisive"] for d in by_art.values())}
        spr = sum(d["spread"] for d in by_art.values())
        n = max(1, tot["cards"])
        entry = {"programs_admitted": tot["adm"], "admission_rate": round(tot["adm"] / max(1, tot["progs"]), 4),
                 "cards_with_any_admitted": tot["cards_with_adm"], "cards": tot["cards"],
                 "nonzero_spread_rate_binary": round(spr / n, 6),
                 "nonzero_spread_rate_binary_ci95": wilson(spr, n),
                 "decisive_pairs": tot["decisive"], "per_artifact": by_art}
        cert = anchors.get("certified_admitted", 0)
        vac = anchors.get("vacuous_admitted", 0)
        entry["anchors"] = {"certified_admitted": cert, "vacuous_admitted": vac,
                            "consistent": cert > 0 and vac == 0}
        out["sweep"][str(ceil)] = entry
        print(f"ceiling {ceil:.2f}: adm {tot['adm']:3d}/{tot['progs']:4d} "
              f"({entry['admission_rate']:.1%}) cards_with_adm {tot['cards_with_adm']:2d}/{tot['cards']:2d} "
              f"spread {entry['nonzero_spread_rate_binary']:.1%} "
              f"[{entry['nonzero_spread_rate_binary_ci95'][0]:.1%}-"
              f"{entry['nonzero_spread_rate_binary_ci95'][1]:.1%}] dec {tot['decisive']:4d} | "
              f"anchors: certified {cert}, vacuous {vac} -> "
              f"{'CONSISTENT' if entry['anchors']['consistent'] else 'INCONSISTENT'}", flush=True)

    ok = [c for c, e in out["sweep"].items() if e["anchors"]["consistent"]]
    out["consistent_ceilings"] = sorted(ok, key=float)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), "utf-8")
    print(f"ceilings consistent with both anchors: {out['consistent_ceilings']}\n-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
