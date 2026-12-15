"""P6.2b - can a policy WRITE rule predicates with a non-degenerate reward?

The four closed routes to a grammar gradient all needed the translator to commit a rule-visible error
(0/707 structural errors; advantage coverage 6.2% [2.7-13.8], evidence section 15.1). This probe changes
the scored object: a rollout is a REGEX PROGRAM, and the reward is whether it makes its positives pass
and its negatives fail. Non-degeneracy then becomes a design property, not a hope about error rates.

FOUR AXES, because the first version of this oracle was gamed on the spot: gemma3 returned a 400+
character disjunction of its own example phrases - perfect on the examples, near-zero corpus firing,
and it would have been admitted by a positives+vacuity oracle. That is memorisation, not grammar. So:

  examples        the card's own example targets (IPA notes stripped): must ALL match
  held-out        corpus pairs that the card's OWN live pattern matches, which the card's examples do
                  not contain: must match a majority. This is the axis that kills example-copying, and
                  it is independent of the candidate program
  corpus          unrelated professional targets: firing rate <= --max-corpus-fire. The anti-vacuity
                  test the reliability table failed (a guard that cannot match earned weight 0.8857,
                  section 31.3)
  minimal         corruption of the held-out positives via the shared instance-breaking operator
                  (`verifier_discrimination.corrupt_all`, min_instances=1): must NOT match

Cards with no live pattern have no held-out positives and no minimal negatives; that is reported per
card and in the artifact, never silently passed.

Headline: `nonzero_spread_rate` with a Wilson interval - the share of cards whose k programs take at
least two distinct reward values, i.e. the share of GRPO groups that would carry a non-zero advantage.
Reported for the binary admission reward AND for a graded reward, plus decisive-pair counts, because
spread scales k(k-1)/2 (section 16.6 power law).

Nothing here trains. Nothing touches Strata.
"""
from __future__ import annotations

import argparse
import json
import re
import signal
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from grammetarl.validator import TranslationVerifier  # noqa: E402
from verifier_discrimination import corrupt_all  # noqa: E402

NOTE = re.compile(r"\s*\[[^\]]*\]\s*")
INCLUSION = {"must_include_regex", "must_include_any_regex", "source_conditional"}
VERIFIER = TranslationVerifier(require_applicability=False)
SYSTEM = ("You write machine-checkable grammar constraints for Luxembourgish (lb) translations. "
          "You answer with ONE JSON object and nothing else.")
REPAIR_TMPL = """Your previous pattern did not match the target sentences it was supposed to cover.

Rule: {statement}

Your pattern: {failed}

It must match ALL of these target sentences:
{examples}

Return ONE corrected JSON object, same format as before: {{"pattern": "...", "level": "token|sentence", "side": "target"}}. Keep it short and anchored at the level you choose."""

USER_TMPL = """Rule: the lb translation must contain the shape described here.
{statement}

Examples, English source -> Luxembourgish target:
{examples}

Write ONE Python regular expression that captures the SHAPE, not the example sentences.
Hard requirements:
- text is matched after NFKC normalisation and casefolding, so never use [A-Z]
- no lookbehind, no backreferences, no anchors inside a group
- AT MOST 60 characters. Do not enumerate the example phrases: a long alternation of example
  word forms is worthless, one shared morpheme or function word is what is wanted
- it must NOT match ordinary Luxembourgish that has nothing to do with this rule
Answer JSON only: {{"pattern": "...", "level": "token" or "sentence", "side": "target" or "source"}}
"""


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return (max(0.0, (c - h) / d), min(1.0, (c + h) / d))


# Static blow-up check. A wall-clock guard checked BETWEEN texts cannot save this loop: one
# catastrophically backtracking text never returns to Python, so it is never interrupted - which is how
# a "2h53m hang" happened even after the budget was added, and how a later run stalled at one card while
# the box had free CPU and RAM. The only reliable guard against a regex the engine cannot bound is to
# refuse it before matching. Refusal is reported as a failed rollout with its own reason, never scored.
# Individual detectors, kept simple and readable rather than one clever expression: a detector that is
# itself malformed (mine was) silently refuses nothing.
#
# CALIBRATION, and it is the load-bearing part. The first version also refused `.*x.*y` and bounded
# repetitions like `(\s+\S+){0,12}?`: 18.9% of stored programs and three patterns that the production
# card set actually uses. A guard that rejects real rules is the same error as the corpus band that
# rejected real grammar, so the rule here is that NOTHING in the card set may be refused, and only the
# class `re` provably cannot bound is rejected: an unbounded repetition of a group whose body can itself
# repeat unboundedly, with branches that can match a common prefix. `.*x.*y` is quadratic at worst on
# hundred-character sentences, which is not the failure being guarded against.
_DETERS = [
    ("nested unbounded quantifier", re.compile(r"\((?:\?[^()]*)?[^()]*[*+][^()]*\)\s*[*+]")),
    ("alternation repeated unboundedly", re.compile(r"\((?:\?[^()]*)?[^()]*\|[^()]*\)\s*[*+]")),
]


def unsafe_pattern(pattern: str) -> str | None:
    """Return a reason if this pattern could hang the engine, else None."""
    try:
        compiled = re.compile(pattern)
    except re.error as e:
        return f"invalid regex: {e}"
    # nested unbounded quantifiers are exponential for `re` and cannot be interrupted from Python
    for label, det in _DETERS:
        if det.search(pattern):
            return f"{label} (static blow-up risk)"
    # a pattern that rewrites to an unbounded repetition of any single char matches greedily over long
    # inputs; cheap to detect via the compiled pattern's own repr
    if compiled.pattern.count("*") + compiled.pattern.count("+") > 12:
        return "quantifier-dense pattern (static blow-up risk)"
    return None


def safe_hits(pattern: str, texts: list[str], level: str, budget_s: float = 3.0) -> int:
    """`n_hits` with a static blow-up refusal plus a wall-clock guard between texts.

    A model-supplied regex can backtrack catastrophically; one such pattern held this probe for 2h53m on
    a single card. Returns -1 invalid regex, -2 budget blown between texts, -3 refused before matching;
    all three are reported as failed rollouts, never silently scored as zero.
    """
    why = unsafe_pattern(pattern)
    if why:
        return -3
    n, t0 = 0, time.time()
    for t in texts:
        got, _how = VERIFIER._pattern_hits(pattern, VERIFIER.normalize_text(t), level)
        if got < 0:
            return -1
        if got:
            n += 1
        if time.time() - t0 > budget_s:
            return -2
    return n


def n_hits(pattern: str, texts: list[str], level: str) -> int:
    """Count texts matching `pattern`, via the PRODUCTION matcher so this probe cannot drift from what
    the reward would actually do."""
    return safe_hits(pattern, texts, level)


def hit_any_level(pattern: str, texts: list[str]) -> int:
    """Budget-guarded variant of `n_hits` at EITHER level (token fullmatch or sentence search), which is how a human reads an
    anchored token pattern like `^mäin$`. Scoring only at sentence level failed 27% of the programs
    that failed the examples axis, so a spread measured that way would be part instrument. The same
    convention is applied to positives, held-out positives and the corpus, so the band stays
    comparable across candidates."""
    a = safe_hits(pattern, texts, "token")
    b = safe_hits(pattern, texts, "sentence")
    if a < 0 or b < 0:
        return min(a, b)
    return max(a, b)


def card_patterns(card: dict) -> list[str]:
    out: list[str] = []
    for con in card.get("output_constraints") or []:
        if con.get("kind") not in INCLUSION:
            continue
        out += [v for v in (con.get("values") or []) if v]
        if con.get("value"):
            out.append(con["value"])
    return out


def chat(endpoint: str, model: str, user: str, temperature: float, max_tokens: int,
         timeout: int) -> str:
    body = json.dumps({"model": model, "messages": [{"role": "system", "content": SYSTEM},
                                                    {"role": "user", "content": user}],
                       "temperature": temperature, "max_tokens": max_tokens,
                       "stream": False}).encode()
    req = urllib.request.Request(endpoint.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    msg = d["choices"][0].get("message") or d["choices"][0]
    return (msg.get("content") or msg.get("reasoning_content") or "").strip()


def parse(text: str) -> dict | None:
    """First JSON object carrying a usable pattern. Brace matching respects strings and escapes, so
    a `}` inside a regex (e.g. `\\s{1,3}`) does not truncate the object."""
    t = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text.strip())
    starts = [i for i, ch in enumerate(t) if ch == "{"]
    for s in starts:
        depth, in_str, esc = 0, False, False
        for j in range(s, len(t)):
            ch = t[j]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        o = json.loads(t[s:j + 1])
                    except json.JSONDecodeError:
                        break
                    p = o.get("pattern")
                    if isinstance(p, str) and p.strip():
                        return {"pattern": p, "level": o.get("level") or "sentence",
                                "side": o.get("side") or "target"}
                    break
    return None


def prepare_cards(args, pool: list[dict], live: set[str]) -> list[dict]:
    """Build the oracle inputs per card: example positives, held-out positives, minimal negatives.

    Split out of main() so an offline re-scorer (scripts/p62b_reward_consistency.py) uses the SAME
    construction; two copies of this logic are the classic way for a re-measurement to drift.
    """
    cards: list[dict] = []
    for line in Path(args.cards).read_text("utf-8").splitlines():
        if not line.strip():
            continue
        c = json.loads(line)
        if args.card_ids and c["id"] not in args.card_ids.split(","):
            continue
        tg = [NOTE.sub(" ", e.get("target_sentence") or "").strip()
              for e in (c.get("examples") or [])]
        tg = [t for t in tg if t]
        src = [(e.get("source_sentence") or "").strip() for e in (c.get("examples") or [])]
        src = [s for s in src if s]
        pats = card_patterns(c)
        if not pats or len(tg) < 2 or c["id"] not in live:
            continue
        # held-out positives: corpus pairs the card's OWN pattern matches, excluding its examples.
        # Independent of any candidate, which is what makes example-copying fail.
        ex_norm = {VERIFIER.normalize_text(t) for t in tg}
        held: list[str] = []
        # Where positives come from decides whether the axis is circular.
        #   own-pattern  : corpus pairs the card's OWN target pattern matches. Cheaper and available for
        #                  every card, but the card is graded against a notion of "correct" that it
        #                  supplied itself - it cannot fail that axis for reasons that are about the rule.
        #   source-cue   : corpus pairs whose ENGLISH side exhibits the condition. The professional TARGET
        #                  is then a witness of a legitimate realisation, chosen without consulting any
        #                  target-side pattern. Non-circular, and only available to cards that carry an
        #                  independent source condition (13 of 81), which is the real coverage limit.
        if getattr(args, "positives_from", "own-pattern") == "source-cue":
            conds = [con["source_pattern"] for con in (c.get("output_constraints") or [])
                     if con.get("kind") in ("source_conditional", "pos_conditional")
                     and con.get("source_pattern") and not con.get("negate")]
            if not conds:
                continue
            for r in pool:
                sn = VERIFIER.normalize_text(r["src"])
                if any((VERIFIER._pattern_hits(cp, sn, "sentence")[0] or 0) > 0 for cp in conds):
                    held.append(r["tgt_ref"])
                if len(held) >= args.heldout_max:
                    break
        else:
            for r in pool:
                t = r["tgt_ref"]
                if VERIFIER.normalize_text(t) in ex_norm:
                    continue
                if any(n_hits(p, [t], "sentence") > 0 for p in pats):
                    held.append(t)
                if len(held) >= args.heldout_max:
                    break
        minimals: list[str] = []
        for t in held[:24]:
            corrupted, _ = corrupt_all(VERIFIER, t, pats, seed=0, min_instances=1)
            if corrupted and corrupted != t:
                minimals.append(corrupted)
        if getattr(args, "positives_from", "own-pattern") == "source-cue":
            if len(held) < args.min_heldout:
                continue
            # The source-derived witnesses REPLACE the book-example axis rather than adding to it, and the
            # held-out axis is disabled because it would score the same evidence twice. What is left is
            # one non-circular positive axis, the calibrated anti-vacuity band, and the minimal negatives
            # - three independent things, which is the honest minimum.
            cards.append({"id": c["id"], "statement": (c.get("statement") or "")[:400],
                          "targets": held, "sources": src, "heldout": [], "patterns": pats,
                          "minimals": minimals, "positive_axis": "source-cue",
                          "has_heldout": True})
            continue
        cards.append({"id": c["id"], "statement": (c.get("statement") or "")[:400],
                      "targets": tg, "sources": src, "heldout": held, "patterns": pats,
                      "minimals": minimals,
                      "has_heldout": len(held) >= args.min_heldout})
    return cards


def score_candidate(pattern: str, c: dict, corpus: list[str], args) -> dict:
    """Score one candidate program on all four axes. Shared by the first pass and every repair pass,
    so a repaired candidate is measured by exactly the same ruler as an unrepaired one.

    Returns the artifact fields plus `_axes` (raw counts) and `_examples_failed`, which is the signal
    the repair loop keys on: §33.3 found `examples` to be the binding failure (140/204 programs do not
    match the sentences printed in their own prompt), so a repair loop must attack that axis and be
    measured against it, not against the vacuity axes.
    """
    def sc(texts: list[str], level: str) -> int:
        return safe_hits(pattern, texts, level)

    if args.level_mode in {"sentence", "token"}:
        level = args.level_mode
        pos = sc(c["targets"], level)
        cf_hits = sc(corpus, level)
        cf_base = len(corpus)
        ho = sc(c["heldout"], level) if c["heldout"] else 0
        mi = sc(c["minimals"], level) if c["minimals"] else 0
    else:
        # The corpus axis at token level is the expensive one (a fullmatch per token over the whole
        # pool), so token level is measured on a fixed subsample and each level is normalised by its
        # own base; the rate is the max over levels. The sample size is recorded in the protocol
        # block, and the same procedure applies to every candidate, which keeps the band comparable.
        sub = corpus[:args.corpus_token_subsample]
        pos = max(sc(c["targets"], "token"), sc(c["targets"], "sentence"))
        ct, cs = sc(sub, "token"), sc(corpus, "sentence")
        cf_hits, cf_base = max(ct, cs), (len(sub) if ct >= cs else len(corpus))
        ho = max(sc(c["heldout"], "token"), sc(c["heldout"], "sentence")) if c["heldout"] else 0
        mi = max(sc(c["minimals"], "token"), sc(c["minimals"], "sentence")) if c["minimals"] else 0
    bad = [x for x in (pos, cf_hits, ho, mi) if x < 0]
    # A failed candidate still has to carry EVERY key the aggregation reads. A repaired candidate that
    # is an invalid regex crashed the k=16 run with KeyError: 'admitted' - the early-return dicts were
    # the only place where the program schema was not closed.
    if -2 in bad:
        return {"ok": False, "admitted": False, "reward_binary": 0.0, "reward_graded": 0.0,
                "pattern": pattern, "example_hit": None, "heldout_hit": None,
                "heldout_n": len(c["heldout"]), "pattern_len": len(pattern),
                "why": "regex budget exceeded (catastrophic backtracking)",
                "_axes": {}, "_examples_failed": False}
    if bad:
        return {"ok": False, "admitted": False, "reward_binary": 0.0, "reward_graded": 0.0,
                "pattern": pattern, "example_hit": None, "heldout_hit": None,
                "heldout_n": len(c["heldout"]), "pattern_len": len(pattern),
                "why": "invalid regex (production matcher)", "_axes": {}, "_examples_failed": False}
    cf = cf_hits / max(1, cf_base)
    mf = (mi / len(c["minimals"])) if c["minimals"] else 0.0
    ex_hit = pos / len(c["targets"])
    ho_hit = (ho / len(c["heldout"])) if c["heldout"] else None
    too_long = len(pattern) > args.max_pattern_len
    fails = []
    axis = c.get("positive_axis", "book-examples")
    need = args.min_source_coverage if axis == "source-cue" else args.min_example_hit
    if ex_hit < need:
        # In source-cue mode this line counts SOURCE-matched professional witnesses, not book examples -
        # the positive axis that survived section 36. The label changes so an artifact can never be
        # mistaken for the old, self-supplied axis.
        label = "positives" if axis == "source-cue" else "examples"
        fails.append(f"{label} {pos}/{len(c['targets'])}")
    if ho_hit is not None and ho_hit < args.min_heldout_hit:
        fails.append(f"held-out {ho}/{len(c['heldout'])}")
    if cf > args.max_corpus_fire:
        fails.append(f"corpus too high {cf:.3f}")
    elif cf < args.min_corpus_fire:
        fails.append(f"corpus too low {cf:.3f} (inert obligation)")
    if ho_hit is None and args.require_heldout and axis != "source-cue":
        fails.append("no held-out positives: admission unverifiable")
    if mf > args.max_minimal_fire:
        fails.append(f"minimal {mf:.3f}")
    if too_long:
        fails.append(f"length {len(pattern)}")
    admitted = not fails
    graded = round(min(ex_hit, 1.0) * (ho_hit if ho_hit is not None else ex_hit)
                   * (1.0 - min(1.0, cf / max(args.max_corpus_fire, 1e-9))) * (1.0 - mf), 6)
    return {"ok": True, "pattern": pattern, "example_hit": round(ex_hit, 6),
            "heldout_hit": (round(ho_hit, 6) if ho_hit is not None else None),
            "heldout_n": len(c["heldout"]), "corpus_fire_rate": round(cf, 6),
            "minimal_fire_rate": round(mf, 6), "pattern_len": len(pattern),
            "admitted": admitted, "reward_binary": 1.0 if admitted else 0.0,
            "reward_graded": graded, "why": "; ".join(fails),
            "_axes": {"pos": pos, "cf": round(cf, 6), "ho_hit": ho_hit, "mf": round(mf, 6)},
            "_examples_failed": any(f.startswith(("examples", "positives")) for f in fails)}


def prepare_paired(args, pool, live):
    """Use exactly the same negative witnesses and prompt for both arms."""
    from copy import copy

    source_args = copy(args)
    source_args.positives_from = "source-cue"
    source = {c["id"]: c for c in prepare_cards(source_args, pool, live)}
    cards = []
    for own in prepare_cards(args, pool, live):
        cue = source.get(own["id"])
        if cue is None or not own["has_heldout"] or not own["minimals"]:
            continue
        book = {VERIFIER.normalize_text(t) for t in own["targets"]}
        distinct_targets = {}
        for t in cue["targets"]:
            nt = VERIFIER.normalize_text(t)
            if nt not in book:
                distinct_targets.setdefault(nt, t)
        if len(distinct_targets) < args.min_heldout:
            continue
        own["source_arm"] = dict(cue, targets=list(distinct_targets.values()),
                                 minimals=own["minimals"])
        cards.append(own)
    return cards


def score_paired(pattern, card, corpus, args):
    """Cap a complete score, including one stuck stdlib re match (Linux CLI only)."""
    def expired(_sig, _frame):
        raise TimeoutError("paired candidate score timeout")

    previous = signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, 20)
        return score_candidate(pattern, card, corpus, args)
    except TimeoutError:
        return {"ok": False, "pattern": pattern, "admitted": False,
                "reward_binary": 0.0, "reward_graded": 0.0, "why": "paired scorer deadline",
                "_axes": {}, "_examples_failed": False}
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def main() -> int:
    import hashlib  # noqa: F401 - also imported near the fingerprint below; harmless
    from copy import copy
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="data/rules/mbg_cards_condv4_reward.jsonl")
    ap.add_argument("--relevance", default="artifacts/audit/relevance_audit_condv4.json")
    ap.add_argument("--pairs", default="data/external/pairs_en_lb.jsonl")
    ap.add_argument("--source-filter", default="techgov_lu_en")
    ap.add_argument("--corpus", type=int, default=2000, help="unrelated professional targets")
    ap.add_argument("--heldout-max", type=int, default=40)
    ap.add_argument("--positives-from", choices=("own-pattern", "source-cue"), default="own-pattern",
                    help="source-cue makes the positive axis non-circular but restricts the run to "
                         "cards carrying an independent source condition (13 of 81)")
    ap.add_argument("--min-heldout", type=int, default=5,
                    help="below this a card has no usable held-out axis and is reported as such")
    ap.add_argument("--min-example-hit", type=float, default=1.0)
    ap.add_argument("--min-heldout-hit", type=float, default=0.5)
    ap.add_argument("--min-source-coverage", type=float, default=0.5,
                    help="with --positives-from source-cue a candidate must match this share of the "
                         "SOURCE-matched professional witnesses; book examples are not consulted at all")
    ap.add_argument("--max-corpus-fire", type=float, default=0.20,
                    help="near-constant ceiling. The first default, 0.05, was WRONG: it rejects the three-axis-certified comparative rule, whose professional-text firing rate is 0.114 - which is what made the k=6 and k=16 closures an artifact of the instrument. 0.20 sits on a measured plateau (0.15/0.20/0.30 agree) above the certified rule at 0.114 and below the vacuous LB_d121073f582e at 0.812; see artifacts/audit/oracle_axis_calibration.json")
    ap.add_argument("--min-corpus-fire", type=float, default=0.002,
                    help="the corpus axis is a BAND, not an upper bound: a candidate that fires on "
                         "nothing is an inert obligation, the class removed from the reward set in "
                         "section 31. The first version of this probe admitted one (cf=0.000).")
    ap.add_argument("--require-heldout", action="store_true", default=True,
                    help="a card with no held-out positives cannot be ADMITTED, only reported as "
                         "unverifiable; without that axis, example-copying is not detectable")
    ap.add_argument("--max-minimal-fire", type=float, default=0.10)
    ap.add_argument("--max-pattern-len", type=int, default=120,
                    help="longer programs are rejected as example-enumeration, the mode observed in "
                         "the first smoke run")
    ap.add_argument("--level-mode", choices=("both", "sentence"), default="both",
                    help="`both` matches at token or sentence level (how a human reads an anchored "
                         "token pattern); `sentence` reproduces the first run, which failed 27% of "
                         "examples-axis programs for level reasons")
    ap.add_argument("--corpus-token-subsample", type=int, default=500,
                    help="texts scanned at token level for the corpus axis (the rest at sentence "
                         "level); recorded in the protocol block")
    ap.add_argument("--rollouts", type=int, default=6)
    ap.add_argument("--show-heldout", type=int, default=0,
                    help="print up to N held-out positives in the prompt (second named lever in "
                         "§33.4: the model is currently graded on 40 sentences it never sees). NOTE: "
                         "in that regime the held-out axis is no longer a generalization test")
    ap.add_argument("--repair", type=int, default=0,
                    help="follow-up calls per rollout when the EXAMPLES axis fails (0 = plain probe)")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--endpoint", default="http://127.0.0.1:11434/v1")
    ap.add_argument("--model", default="local-policy")
    ap.add_argument("--paired-positives", action="store_true",
                    help="reuse each target candidate, same negatives, score source-cue as a second arm")
    ap.add_argument("--list-eligible", action="store_true")
    ap.add_argument("--card-ids", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    audit = json.loads(Path(args.relevance).read_text("utf-8"))
    live = {r["card"] for r in audit.get("rows", []) if r["verdict"] == "live"}
    if args.paired_positives and (args.positives_from != "own-pattern" or args.repair or args.show_heldout):
        ap.error("paired mode requires own-pattern prompt, no repair and no held-out demonstrations")
    pool = [r for l in Path(args.pairs).read_text("utf-8").splitlines()
            if l.strip() and (r := json.loads(l)).get("source") == args.source_filter]
    if args.paired_positives:
        if args.source_filter != "techgov_lu_en" or len(pool) != 8972 or any(
            r.get("license") != "CC0-1.0" or not r.get("src") or not r.get("tgt_ref") for r in pool
        ) or len({r.get("id") for r in pool if r.get("id")}) != len(pool):
            ap.error("paired mode needs all 8,972 unique licensed techgov_lu_en pairs (CC0-1.0)")
    corpus = [r["tgt_ref"] for r in pool][:args.corpus]
    cards = (prepare_paired if args.paired_positives else prepare_cards)(args, pool, live)
    if args.list_eligible:
        if args.paired_positives:
            anchors = {c["id"]: c for line in Path(args.cards).read_text("utf-8").splitlines()
                       if line.strip() and (c := json.loads(line))["id"] in
                       {"LB_9789dfb15623", "LB_d121073f582e"}}
            for cid, expected_in_band in (("LB_9789dfb15623", True), ("LB_d121073f582e", False)):
                con, = anchors[cid]["output_constraints"]
                level = "token" if con["level"] == "token" else "sentence"
                hits = safe_hits(con["value"], corpus, level)
                rate = hits / len(corpus) if corpus else -1
                ok = (args.min_corpus_fire <= rate <= args.max_corpus_fire if expected_in_band
                      else rate > args.max_corpus_fire)
                if hits < 0 or not ok:
                    ap.error(f"current corpus firing-band anchor {cid} failed: {rate:.4f}")
                print(f"corpus-band anchor {cid}: {rate:.4f} ({level}, n={len(corpus)})", file=sys.stderr)
        if not cards:
            ap.error("no eligible cards")
        print(",".join(c["id"] for c in cards))
        return 0
    if args.paired_positives and not cards:
        ap.error("no eligible cards in requested shard")
    print(f"pool={args.source_filter} corpus={len(corpus)} live_cards_in_audit={len(live)}")

    print(f"eligible (live pattern + >=2 examples)={len(cards)}  "
          f"with >= {args.min_heldout} held-out positives="
          f"{sum(1 for c in cards if c['has_heldout'])}  "
          f"with minimal negatives={sum(1 for c in cards if c['minimals'])}")

    rows: list[dict] = []
    t0 = time.time()
    prompts: list[str] = []
    for i, c in enumerate(cards, 1):
        ex = "\n".join(f"  EN: {s}\n  LB: {t}" for s, t in list(zip(c["sources"], c["targets"]))[:4])
        if args.show_heldout:
            # Deliberate leakage of the held-out positives: the axis stops being a generalization test
            # in this regime and the protocol block says so. The corpus band and the minimal negatives
            # remain independent, so anti-vacuity is still measured.
            ex += "\n  (the rule must also cover these:)\n" + "\n".join(
                f"  LB: {t}" for t in c["heldout"][:args.show_heldout])
        user = USER_TMPL.format(statement=c["statement"], examples=ex)
        prompts.append(f"{c['id']}\x00{user}")
        progs = []
        for _k in range(args.rollouts):
            err = ""
            raw = ""
            calls = 1
            try:
                raw = chat(args.endpoint, args.model, user, args.temperature, args.max_tokens,
                           args.timeout)
                p = parse(raw)
                if p is None:
                    err = "no parsable JSON object"
                elif args.paired_positives and (p["side"] != "target" or p["level"] not in ("token", "sentence")):
                    p, err = None, "unsupported side or level"
            except Exception as e:  # noqa: BLE001
                if args.paired_positives:
                    raise RuntimeError(f"request failed for {c['id']} rollout {_k + 1}") from e
                p, err = None, f"transport/parse error {type(e).__name__}: {e}"
            if p is None:
                progs.append({"ok": False, "reward_binary": 0.0, "reward_graded": 0.0,
                              "why": err, "raw": raw[:300], "model_calls": calls,
                              "first_pass_example_hit": None, "first_pass_admitted": False})
                continue
            if args.paired_positives:
                scorer_args = copy(args)
                scorer_args.level_mode = p["level"]
                res = score_paired(p["pattern"], c, corpus, scorer_args)
                alt = score_paired(p["pattern"], c["source_arm"], corpus, scorer_args)
                res["source_score"] = {key: alt.get(key) for key in (
                    "ok", "admitted", "example_hit", "why", "corpus_fire_rate", "minimal_fire_rate")}
            else:
                res = score_candidate(p["pattern"], c, corpus, args)
            res["level"] = p["level"]
            res["side"] = p["side"]
            first = {"example_hit": res.get("example_hit"), "admitted": res.get("admitted", False),
                     "reward_binary": res["reward_binary"], "reward_graded": res["reward_graded"]}
            # Bounded, single-turn repair: the failed pattern and the examples it missed go back into
            # one follow-up prompt. It is NOT an agent loop, and the extra model calls are recorded so
            # the comparison is never presented as free.
            best = res
            repairs = 0
            while (args.repair and repairs < args.repair and res["_examples_failed"]
                   and not best["admitted"]):
                miss = [t for t in c["targets"]][:4]
                ruser = REPAIR_TMPL.format(statement=c["statement"], failed=best["pattern"],
                                           examples="\n".join(f"  LB: {t}" for t in miss))
                repairs += 1
                calls += 1
                try:
                    raw2 = chat(args.endpoint, args.model, ruser, args.temperature,
                                args.max_tokens, args.timeout)
                    p2 = parse(raw2)
                except Exception:  # noqa: BLE001
                    p2 = None
                if p2 is None:
                    continue
                res2 = score_candidate(p2["pattern"], c, corpus, args)
                res2["level"], res2["side"] = p2["level"], p2["side"]
                if (res2.get("admitted", False), res2.get("example_hit") or 0.0,
                        res2.get("reward_graded", 0.0)) > (best.get("admitted", False),
                                                           best.get("example_hit") or 0.0,
                                                           best.get("reward_graded", 0.0)):
                    best = res2
                if best["admitted"]:
                    break
            for k in ("_axes", "_examples_failed"):
                best.pop(k, None)
            best["model_calls"] = calls
            best["repairs"] = repairs
            best["first_pass_example_hit"] = first["example_hit"]
            best["first_pass_admitted"] = first["admitted"]
            best["first_pass_reward_binary"] = first["reward_binary"]
            best["first_pass_reward_graded"] = first["reward_graded"]
            progs.append(best)
        vb = [p["reward_binary"] for p in progs]
        vg = [p["reward_graded"] for p in progs]
        adm = sum(1 for v in vb if v > 0)
        rows.append({"card": c["id"], "prompt_sha1": hashlib.sha1(user.encode("utf-8")).hexdigest()[:12],
                     "heldout_n": len(c["heldout"]),
                     "has_heldout": c["has_heldout"], "minimals_n": len(c["minimals"]),
                     "programs": progs, "admitted": adm,
                     "spread_binary": len(set(vb)) > 1, "spread_graded": len(set(vg)) > 1,
                     "pairs_total": len(vb) * (len(vb) - 1) // 2,
                     "decisive_pairs": adm * (len(vb) - adm)})
        if args.paired_positives:
            rows[-1]["source_positives_n"] = len(c["source_arm"]["targets"])
        print(f"[{i:2d}/{len(cards)}] {c['id']:22s} held-out {len(c['heldout']):3d} "
              f"admitted {adm}/{len(vb)} "
              f"{[p.get('pattern', '<unparsable>')[:22] for p in progs]}")

    n = len(rows)
    progs_total = sum(len(r["programs"]) for r in rows)
    # Prompt fingerprint: two stacks are only comparable if the prompt set is byte-identical. This is
    # the lesson of scripts/stack_replication.py (gate G34 refuses to compare otherwise).
    import hashlib
    fingerprint = hashlib.sha1("\x01".join(prompts).encode("utf-8")).hexdigest()[:12]
    out: dict = {"model": args.model, "endpoint": args.endpoint, "rollouts": args.rollouts,
                 "temperature": args.temperature, "cards": n, "prompt_fingerprint": fingerprint,
                 "cards_with_heldout": sum(1 for r in rows if r["has_heldout"]),
                 "cards_with_minimals": sum(1 for r in rows if r["minimals_n"]),
                 "programs_total": progs_total,
                 "programs_admitted": sum(r["admitted"] for r in rows),
                 # Repair effect, measured inside ONE run: every program stores its first-pass verdict
                 # as well as its post-repair verdict, so the with/without comparison uses identical
                 # rollouts rather than two runs of a stochastic sampler.
                 "programs_admitted_first_pass": sum(
                     1 for r in rows for pg in r["programs"] if pg.get("first_pass_admitted")),
                 "model_calls_total": sum(pg.get("model_calls", 1) for r in rows
                                          for pg in r["programs"]),
                 "examples_axis_pass_rate_first_pass": round(
                     sum(1 for r in rows for pg in r["programs"]
                         if (pg.get("first_pass_example_hit") or 0) >= args.min_example_hit)
                     / max(1, progs_total), 6),
                 "examples_axis_pass_rate_after_repair": round(
                     sum(1 for r in rows for pg in r["programs"]
                         if (pg.get("example_hit") or 0) >= args.min_example_hit)
                     / max(1, progs_total), 6),
                 "programs_with_repair": sum(1 for r in rows for pg in r["programs"]
                                             if pg.get("repairs")),
                 "parsable_rate": round(sum(1 for r in rows for p in r["programs"] if p["ok"])
                                        / max(1, progs_total), 6),
                 "protocol": {"paired_positives": args.paired_positives,
                              "shared_negatives": "own-pattern perturbations" if args.paired_positives else None,
                              "repair_rounds": args.repair, "heldout_shown_in_prompt": args.show_heldout,
                              "positives_from": args.positives_from,
                              "min_source_coverage": args.min_source_coverage,
                              "heldout_axis_is_generalization": args.show_heldout == 0, "axes": (["source-positives", "corpus", "minimal"]
                              if args.positives_from == "source-cue" else
                              ["examples", "heldout", "corpus", "minimal"]),
                              "min_example_hit": args.min_example_hit,
                              "min_heldout_hit": args.min_heldout_hit,
                              "max_corpus_fire": args.max_corpus_fire,
                              "min_corpus_fire": args.min_corpus_fire,
                              "require_heldout": args.require_heldout,
                              "max_minimal_fire": args.max_minimal_fire,
                              "max_pattern_len": args.max_pattern_len,
                              "corpus": len(corpus), "corpus_token_subsample": args.corpus_token_subsample,
                              "level_scored_at": "candidate-declared" if args.paired_positives else args.level_mode,
                              "cards_in": args.cards, "relevance": args.relevance,
                              "pairs": args.pairs, "source_filter": args.source_filter},
                 "elapsed_s": round(time.time() - t0, 1), "rows": rows}
    for tag, key in (("binary", "spread_binary"), ("graded", "spread_graded")):
        k = sum(1 for r in rows if r[key])
        lo, hi = wilson(k, n)
        out[f"nonzero_spread_rate_{tag}"] = round(k / n, 6) if n else None
        out[f"nonzero_spread_rate_{tag}_ci95"] = [round(lo, 4), round(hi, 4)]
    out["all_admitted_cards"] = sum(1 for r in rows if r["admitted"] == len(r["programs"]))
    out["all_rejected_cards"] = sum(1 for r in rows if r["admitted"] == 0)
    # Stratify the headline: cards without held-out positives cannot be admitted at all under
    # --require-heldout, so pooling them would report the oracle's blind spot as model failure.
    for strat in ("with_heldout", "without_heldout"):
        sub = [r for r in rows if r["has_heldout"] == (strat == "with_heldout")]
        k = sum(1 for r in sub if r["spread_binary"])
        lo, hi = wilson(k, len(sub))
        out[f"nonzero_spread_rate_binary_{strat}"] = round(k / len(sub), 6) if sub else None
        out[f"nonzero_spread_rate_binary_{strat}_ci95"] = [round(lo, 4), round(hi, 4)]
        out[f"cards_{strat}"] = len(sub)
    out["decisive_pairs_total"] = sum(r["decisive_pairs"] for r in rows)
    out["pairs_total"] = sum(r["pairs_total"] for r in rows)
    out["failure_reason_tally"] = dict(Counter(
        p["why"].split(";")[0].split(" ")[0] for r in rows for p in r["programs"]
        if p["why"]).most_common(10))
    out["compare_to"] = ("translator objective advantage coverage 6.2% [2.7-13.8] "
                         "(evidence section 15.1). Go if well above it; record as the fifth closure "
                         "if it is not.")
    out["limitation"] = ("held-out positives are DERIVED from the card's own live pattern, so they "
                         "inherit its over-matching (w\u00e9i means both 'than' and 'how', section 28): "
                         "a candidate that copies the human pattern scores perfectly here. The probe "
                         "measures reward non-degeneracy and whether programs can beat the human "
                         "pattern on the same axes, not whether the human pattern is correct.")
    out["why_four_axes"] = ("positives+vacuity alone was gamed on the first smoke by a 400-char "
                            "alternation of the card's own example phrases; held-out positives, and "
                            "the length cap that mode makes unnecessary, are what close it. The "
                            "corpus axis is a band for the mirror reason: the first version admitted "
                            "a program with corpus firing 0.000, which is an inert obligation - the "
                            "class section 31 removed from the reward set")
    dest = Path(args.out or f"artifacts/p62b_spread_{re.sub(r'[^a-z0-9]', '_', args.model.lower())}.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for tag in ("binary", "graded"):
        lo, hi = out[f"nonzero_spread_rate_{tag}_ci95"]
        print(f"nonzero_spread_rate[{tag}] = {out[f'nonzero_spread_rate_{tag}']:.3f} "
              f"[{lo:.3f}-{hi:.3f}] over {n} cards x {args.rollouts}")
    print(f"parsable={out['parsable_rate']:.3f} admitted={out['programs_admitted']}/{progs_total} "
          f"all_admitted={out['all_admitted_cards']} all_rejected={out['all_rejected_cards']} "
          f"decisive_pairs={out['decisive_pairs_total']}/{out['pairs_total']} ({out['elapsed_s']}s)")
    print(f"failure reasons: {out['failure_reason_tally']}")
    print(f"-> {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
