"""P6.2b follow-up - is the program reward STABLE enough to train on?

A nonzero spread only matters if the reward ranks programs consistently. This re-scores the programs
already stored by `p62b_program_spread.py` (zero model calls) on two disjoint halves of the same
evidence - half the corpus, half the held-out positives, half the minimal negatives - and reports:

  split_half_binary_agreement   how often the admit/reject decision survives a half-split
  within-card Kendall tau       does the graded reward rank programs the same way on both halves
  admit_flip_rate               programs admitted on one half and rejected on the other

If agreement is low, the graded reward is noise a policy could chase, and the spread measured in
p62b is not signal. Uses `prepare_cards`/`hit_any_level` from the probe itself so the construction
cannot drift.
"""
from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from p62b_program_spread import (  # noqa: E402
    VERIFIER, hit_any_level, prepare_cards,
)


def per_text_hits(pattern: str, texts: list[str]) -> list[bool]:
    """Match each text at token or sentence level, remembering WHICH texts matched so halves can be
    aggregated from ONE pass instead of scoring each half separately."""
    out = []
    for t in texts:
        nt = VERIFIER.normalize_text(t)
        a, _ = VERIFIER._pattern_hits(pattern, nt, "token")
        if a < 0:
            return []
        b, _ = VERIFIER._pattern_hits(pattern, nt, "sentence")
        if b < 0:
            return []
        out.append(bool(a or b))
    return out


def kendall_tau(a: list[float], b: list[float]) -> tuple[float | None, int]:
    n = len(a)
    if n < 2:
        return None, 0
    num = den_p = den_q = 0
    for i in range(n):
        for j in range(i + 1, n):
            x, y = a[i] - a[j], b[i] - b[j]
            if x == 0 or y == 0:
                continue
            num += 1 if (x > 0) == (y > 0) else -1
            den_p += 1
            den_q += 1
    if den_p == 0 or den_q == 0:
        return None, 0
    return num / ((den_p * den_q) ** 0.5), den_p


def decide(s: dict, proto: dict) -> bool:
    if s["invalid"]:
        return False
    if s["example_hit"] < proto["min_example_hit"]:
        return False
    if s["heldout_hit"] is None and proto["require_heldout"]:
        return False
    if s["heldout_hit"] is not None and s["heldout_hit"] < proto["min_heldout_hit"]:
        return False
    if not (proto["min_corpus_fire"] <= s["corpus_fire_rate"] <= proto["max_corpus_fire"]):
        return False
    if s["minimal_fire_rate"] > proto["max_minimal_fire"]:
        return False
    return True


def graded(s: dict, proto: dict) -> float:
    if s["invalid"]:
        return 0.0
    ex = min(1.0, s["example_hit"])
    ho = s["heldout_hit"] if s["heldout_hit"] is not None else ex
    return round(ex * ho * (1.0 - min(1.0, s["corpus_fire_rate"] / max(proto["min_corpus_fire"], 1e-9)))
                 * (1.0 - s["minimal_fire_rate"]), 6)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--cards", default="data/rules/mbg_cards_condv4_reward.jsonl")
    ap.add_argument("--relevance", default="artifacts/audit/relevance_audit_condv4.json")
    ap.add_argument("--pairs", default="data/external/pairs_en_lb.jsonl")
    ap.add_argument("--source-filter", default="techgov_lu_en")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    art = json.loads(Path(args.artifact).read_text("utf-8"))
    proto = art["protocol"]
    ns = types.SimpleNamespace(cards=args.cards, card_ids="", heldout_max=40, min_heldout=5)
    live = {r["card"] for r in json.loads(Path(args.relevance).read_text("utf-8")).get("rows", [])
            if r["verdict"] == "live"}
    pool = [json.loads(l) for l in Path(args.pairs).read_text("utf-8").splitlines()
            if l.strip() and json.loads(l).get("source") == args.source_filter]
    corpus = [r["tgt_ref"] for r in pool][:proto["corpus"]]
    byid = {c["id"]: c for c in prepare_cards(ns, pool, live)}
    print(f"cards reconstructed={len(byid)} corpus={len(corpus)} artifact={args.artifact}")

    agree_tot = flip = scored = 0
    taus: list[float] = []
    per_card: list[dict] = []
    for row in art["rows"]:
        card = byid.get(row["card"])
        if card is None:
            continue
        gr_a, gr_b, dec_a, dec_b = [], [], [], []
        for p in row["programs"]:
            pat = p.get("pattern")
            if not pat:
                continue
            hc = per_text_hits(pat, corpus)
            hh = per_text_hits(pat, card["heldout"])
            hm = per_text_hits(pat, card["minimals"])
            if not hc or (card["heldout"] and not hh) or (card["minimals"] and not hm):
                continue
            halves = []
            for idx in (0, 1):
                csub = [t for i, t in enumerate(corpus) if i % 2 == idx]
                hsub = [t for i, t in enumerate(card["heldout"]) if i % 2 == idx]
                msub = [t for i, t in enumerate(card["minimals"]) if i % 2 == idx]
                ch = [h for i, h in enumerate(hc) if i % 2 == idx]
                hhh = [h for i, h in enumerate(hh) if i % 2 == idx] if hh else []
                mm = [h for i, h in enumerate(hm) if i % 2 == idx] if hm else []
                st = {"invalid": False,
                      "example_hit": hit_any_level(pat, card["targets"]) / len(card["targets"]),
                      "heldout_hit": (sum(hhh) / len(hhh)) if hhh else None,
                      "corpus_fire_rate": sum(ch) / max(1, len(ch)),
                      "minimal_fire_rate": (sum(mm) / len(mm)) if mm else 0.0}
                halves.append(st)
                (dec_a if idx == 0 else dec_b).append(decide(st, proto))
                (gr_a if idx == 0 else gr_b).append(graded(st, proto))
            scored += 1
        for x, y in zip(dec_a, dec_b):
            agree_tot += int(x == y)
            flip += int(x != y)
        tau, npairs = kendall_tau(gr_a, gr_b)
        if tau is not None:
            taus.append(tau)
        per_card.append({"card": row["card"], "programs": len(gr_a), "kendall_tau": tau,
                         "admit_a": sum(dec_a), "admit_b": sum(dec_b),
                         "agreement": sum(int(x == y) for x, y in zip(dec_a, dec_b))
                         / max(1, len(dec_a))})

    n_cards = len(per_card)
    out = {"artifact": args.artifact, "model": art.get("model"),
           "prompt_fingerprint": art.get("prompt_fingerprint"), "programs_scored": scored,
           "split_half_binary_agreement": round(agree_tot / max(1, agree_tot + flip), 6),
           "admit_flip_rate": round(flip / max(1, agree_tot + flip), 6),
           "within_card_kendall_tau_mean": round(sum(taus) / len(taus), 6) if taus else None,
           "within_card_kendall_tau_cards": len(taus),
           "cards_with_spreadable_graded": sum(1 for t in taus if abs(t) < 1.0),
           "cards_always_agree_on_admission": sum(1 for r in per_card if r["agreement"] == 1.0),
           "cards": per_card,
           "interpretation": "low agreement or tau means the graded reward is noise: a policy could "
                             "climb it without learning grammar, and the p62b spread number would "
                             "then be an artifact of reward variance rather than signal"}
    dest = Path(args.out or str(Path(args.artifact).with_name(Path(args.artifact).stem + "_consistency.json")))
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"split_half_binary_agreement={out['split_half_binary_agreement']:.3f} "
          f"admit_flip_rate={out['admit_flip_rate']:.3f} "
          f"within_card_kendall_tau_mean={out['within_card_kendall_tau_mean']} "
          f"(cards={out['within_card_kendall_tau_cards']}, "
          f"cards_always_agree={out['cards_always_agree_on_admission']}/{n_cards})")
    print(f"-> {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
