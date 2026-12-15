#!/usr/bin/env python3
"""Re-measure the rule-program signal WITHOUT the grammar-book examples axis.

Why this decides whether the H100 time gets spent. Section 35 reported 32.4% [19.1-49.2] advantage spread
for the program objective, and that number is now the sole justification for a training run. It was
measured with an `examples` axis that reads card examples, and section 36 established that those examples
are grammar-book material - paradigm lists, optional endings written (n), inline counter-examples,
contrast sets - i.e. an axis I have mis-specified three times. A signal resting on a suspect axis is not
a signal.

This replaces the axis with the only corpus-derived, non-circular notion of a positive available in this
project. The card claims: WHEN the English side exhibits condition X, the Luxembourgish translation must
realise shape Y. So for every professional pair whose SOURCE matches X, the professional TARGET is a
witness of a legitimate realisation. Positives come from the SOURCE only - no target-side pattern, not
the card's own, not the candidate's, contributes a positive - which removes the circularity that made
the old held-out axis weaker than it looked.

Coverage limit, stated rather than hidden: only cards carrying an independent source condition can be
judged this way. That is 13 of the 81 reward cards. For the rest there is no applicability notion that
does not presuppose a target pattern, and no claim is made.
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
V = p62b.VERIFIER


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    hw = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, c - hw), 4), round(min(1.0, c + hw), 4)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("artifacts", nargs="+", help="sharded p62b artifacts containing stored programs")
    ap.add_argument("--cards", default="data/rules/mbg_cards_condv4_reward.jsonl")
    ap.add_argument("--relevance", default="artifacts/audit/relevance_audit_condv4.json")
    ap.add_argument("--pairs", default="data/external/pairs_en_lb.jsonl")
    ap.add_argument("--source-filter", default="techgov_lu_en")
    ap.add_argument("--corpus", type=int, default=1200)
    ap.add_argument("--positives-max", type=int, default=60)
    ap.add_argument("--min-positives", type=int, default=10)
    ap.add_argument("--min-coverage", type=float, default=0.5)
    ap.add_argument("--min-fire", type=float, default=0.002)
    ap.add_argument("--max-fire", type=float, default=0.20)
    ap.add_argument("--max-minimal", type=float, default=0.10)
    ap.add_argument("--out", default="artifacts/audit/p63_source_positive_remeasure.json")
    args = ap.parse_args()

    audit = json.loads(Path(args.relevance).read_text("utf-8"))
    live = {r["card"] for r in audit.get("rows", []) if r["verdict"] == "live"}

    pool = []
    for line in Path(args.pairs).read_text("utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("source") == args.source_filter and r.get("tgt_ref", "").strip():
            pool.append(r)
    corpus = [r["tgt_ref"] for r in pool][:args.corpus]

    # --- source-derived positives: chosen by the ENGLISH side alone -------------------------------
    src_cards = {}
    for line in Path(args.cards).read_text("utf-8").splitlines():
        if not line.strip():
            continue
        c = json.loads(line)
        conds = [con["source_pattern"] for con in (c.get("output_constraints") or [])
                 if con.get("kind") in ("source_conditional", "pos_conditional")
                 and con.get("source_pattern") and not con.get("negate")]
        if not conds:
            continue
        pats = []
        for con in c.get("output_constraints") or []:
            if con.get("kind") in ("must_include_regex", "must_include_any_regex",
                                   "source_conditional") and not con.get("negate"):
                pats += [v for v in (con.get("values") or []) if v]
                if con.get("value"):
                    pats.append(con["value"])
        pos = []
        for r in pool:
            sn = V.normalize_text(r["src"])
            if any((V._pattern_hits(p, sn, "sentence")[0] or 0) > 0 for p in conds):
                pos.append(r["tgt_ref"])
            if len(pos) >= args.positives_max:
                break
        if len(pos) >= args.min_positives and c["id"] in live and pats:
            src_cards[c["id"]] = {"positives": pos, "patterns": pats,
                                  "minimals": build_minimals(pos, pats)[:24]}

    print(f"cards with source-derived positives: {len(src_cards)} "
          f"(median |positives| = {sorted(len(v['positives']) for v in src_cards.values())[max(0, len(src_cards)//2)] if src_cards else 0})")

    settings = {
        "source_positives_only": (True, False),     # (use_src, use_book_examples)
        "source_positives_plus_book": (True, True),  # the section-35 configuration, for comparability
        "book_examples_only": (False, True),         # what section 35 actually relied on, isolated
    }
    out = {"protocol": {k: getattr(args, k) for k in
                        ("corpus", "min_fire", "max_fire", "max_minimal", "min_coverage",
                         "min_positives", "positives_max")},
           "cards_judgeable": len(src_cards), "regimes": {}}

    for f in args.artifacts:
        art = json.loads(Path(f).read_text("utf-8"))
        if any("programs" not in r for r in art.get("rows", [])):
            raise SystemExit(f"FATAL: {f} is a pooled artifact without programs; pass the shards.")
        per = {}
        for name, (use_src, use_book) in settings.items():
            n_cards = spread = adm_progs = progs_total = decisive = 0
            for row in art["rows"]:
                c = src_cards.get(row["card"])
                if c is None:
                    continue
                vb = []
                for pg in row["programs"]:
                    pat = pg.get("pattern")
                    progs_total += 1
                    if not pat:
                        vb.append(0.0)
                        continue
                    ok = True
                    if use_src:
                        hit = sum(1 for t in c["positives"]
                                  if (V._pattern_hits(pat, V.normalize_text(t), "sentence")[0] or 0) > 0)
                        if hit / max(1, len(c["positives"])) < args.min_coverage:
                            ok = False
                    if use_book:
                        ex = all((max(V._pattern_hits(pat, V.normalize_text(t), "token")[0] or 0,
                                      V._pattern_hits(pat, V.normalize_text(t), "sentence")[0] or 0) > 0)
                                 for t in book_examples(f, row["card"]))
                        if not ex:
                            ok = False
                    if ok:
                        cf = raw_fire(pat, corpus)
                        if cf < args.min_fire or cf > args.max_fire:
                            ok = False
                    if ok and c["minimals"]:
                        bad = sum(1 for t in c["minimals"]
                                  if (V._pattern_hits(pat, V.normalize_text(t), "sentence")[0] or 0) > 0)
                        if bad / len(c["minimals"]) > args.max_minimal:
                            ok = False
                    vb.append(1.0 if ok else 0.0)
                    if ok:
                        adm_progs += 1
                if not vb:
                    continue
                n_cards += 1
                spread += 1 if len(set(vb)) > 1 else 0
                adm = int(sum(vb))
                k = len(vb)
                decisive += adm * (k - adm)
            per[name] = {"cards": n_cards, "programs": progs_total, "programs_admitted": adm_progs,
                         "nonzero_spread_rate_binary": round(spread / max(1, n_cards), 6),
                         "nonzero_spread_rate_binary_ci95": wilson(spread, max(1, n_cards)),
                         "decisive_pairs": decisive}
        out["regimes"][Path(f).name] = {"model": art.get("model"), "rollouts": art.get("rollouts"),
                                        "per_axis_set": per}
        a = per["source_positives_only"]
        b = per["book_examples_only"]
        print(f"{Path(f).name:34s} k={art.get('rollouts'):2d} | SOURCE-only: adm {a['programs_admitted']:3d}/"
              f"{a['programs']} spread {a['nonzero_spread_rate_binary']:.1%} "
              f"[{a['nonzero_spread_rate_binary_ci95'][0]:.1%}-{a['nonzero_spread_rate_binary_ci95'][1]:.1%}] "
              f"dec {a['decisive_pairs']:4d} | book-only: adm {b['programs_admitted']:3d} spread "
              f"{b['nonzero_spread_rate_binary']:.1%}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), "utf-8")
    print(f"-> {args.out}")
    return 0


def raw_fire(pat, corpus):
    hits = 0
    for t in corpus:
        n, _ = V._pattern_hits(pat, V.normalize_text(t), "sentence")
        if n and n > 0:
            hits += 1
    return hits / max(1, len(corpus))


def build_minimals(positives, patterns):
    out = []
    for t in positives[:24]:
        corrupted, _ = p62b.corrupt_all(V, t, patterns, seed=0, min_instances=1)
        if corrupted and corrupted != t:
            out.append(corrupted)
    return out


_BOOK = {}


def book_examples(fname, card_id):
    key = (fname, card_id)
    if key not in _BOOK:
        _BOOK[key] = []
        # examples are re-read from the card file so the comparison uses exactly the axis §35 used
        for line in Path(ROOT / "data/rules/mbg_cards_condv4_reward.jsonl").read_text("utf-8").splitlines():
            if not line.strip():
                continue
            c = json.loads(line)
            if c["id"] != card_id:
                continue
            import re
            note = re.compile(r"\s*\[[^\]]*\]\s*")
            _BOOK[key] = [note.sub(" ", e.get("target_sentence") or "").strip()
                          for e in (c.get("examples") or [])
                          if (e.get("target_sentence") or "").strip()]
    return _BOOK[key]


if __name__ == "__main__":
    raise SystemExit(main())
