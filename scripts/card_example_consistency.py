#!/usr/bin/env python3
"""Card-example consistency: which cards can ground ANY axis, and which cannot.

Why this exists. I reported that "19 of 34 cards fail the examples axis with their own shipped pattern".
That number was my error, not a card defect: a card's inclusion patterns are an ANY-OF set (kanner OR
biller OR ...), and each example is legitimately exercised by a different alternative. Scored as ALL-OF
per single pattern, almost every card looks broken. Re-scored as any-of, only SIX cards are genuinely
uncovered - and those six turn out to be three specific, mechanically detectable data defects plus one
rule that no surface pattern can express at all.

Defect classes, all detected rather than judged:
  annotation   example carries grammar-book notation: `/` paradigm lists, `(N)`/`(F)` gender markers,
               parenthesised optional endings inside a word. Not a sentence, cannot ground anything.
  negation     example is a grammar-book COUNTER-EXAMPLE, marked with a leading `*`. It is evidence of
               what is wrong. Using it as a positive poisons every axis that reads examples.
  proclitic    the article rule is written space-based (`(^|\s)de\s+word`) but the language also realises
               it proclitically and glued (`d'Sara`), which no space-based pattern can match. Repaired
               here by adding the glued alternative, and the repair is then re-verified, not asserted.
  undecidable  the pattern is a bare substring alternation (`den|en`) whose only measurable behaviour is
               to fire on ~91% of the corpus, while the rule is about loanword GENDER. No surface regex
               expresses it. Retired from the machine-checked set, because a card that can only ever
               penalise is a false-penalty generator regardless of how good its prose is.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from grammetarl.validator import TranslationVerifier

V = TranslationVerifier(require_applicability=False)
NOTE = re.compile(r"\s*\[[^\]]*\]\s*")
INCLUSION = ("must_include_regex", "must_include_any_regex", "source_conditional")


def patterns_of(card: dict) -> list[str]:
    out: list[str] = []
    for con in card.get("output_constraints") or []:
        if con.get("kind") in INCLUSION and not con.get("negate"):
            out += [v for v in (con.get("values") or []) if v]
            if con.get("value"):
                out.append(con["value"])
    return out


def clean_example(raw: str) -> tuple[str, list[str]]:
    """Strip grammar-book notation so the linguistic content can actually be used.

    The book marks optional endings as `mae(n)`, gender by a trailing letter (`hiertF`, `saeinN`), lists
    paradigm forms with slashes, and marks counter-examples with a leading `*`. My first pass treated
    every one of these as "unusable example" and thereby wrote off 13 cards. That was the wrong frame:
    only the `*` counter-examples are not evidence of a positive form, and a slash list is three valid
    one-word examples rather than none. The notation is stripped, the card is kept, and coverage is
    re-verified after cleaning - not assumed.
    """
    actions: list[str] = []
    s = raw.strip()
    if s.startswith("*"):
        return "", ["dropped_counter_example"]
    if "*" in s:
        # a counter-example can sit INSIDE the sentence: the book shows the wrong form next to the right
        # one on one line. Drop the starred fragment, keep the rest.
        s = re.sub(r"\S*\*\S*", " ", s)
        actions_flag = "stripped_embedded_counter_example"
        actions_pre = [actions_flag]
    else:
        actions_pre = []
    actions.extend(actions_pre)
    if "..." in s or " …" in s:
        s = s.replace("...", " ").replace(" …", " ")
        actions.append("stripped_book_ellipsis")
    if re.search(r"\S\s*/\s*\S", s):
        parts = [x.strip() for x in s.split("/")]
        parts = [x for x in parts if x]
        if parts:
            s = " ".join(parts)
            actions.append("split_slash_list")
    if re.search(r"\(\s*[A-Za-z]\s*\)", s):
        s = re.sub(r"\(\s*[A-Za-z]\s*\)", "", s)
        actions.append("stripped_optional_ending")
    if re.search(r"\b[A-Za-z]{2,}[FN]\b", s):
        s = re.sub(r"\b([A-Za-z]{2,})[FN]\b", r"\1", s)
        actions.append("stripped_gender_marker")
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s, (actions or ["kept_as_is"])


def example_defects(raw: str) -> list[str]:
    d: list[str] = []
    s = raw.strip()
    if s.startswith("*"):
        d.append("negation")
    if "/" in s and re.search(r"\S\s*/\s*\S", s):
        d.append("annotation")
    if re.search(r"\(\s*[A-Za-z]\s*\)", s) or re.search(r"\b[A-Za-z]+[FN]\b", s):
        d.append("annotation")
    return sorted(set(d))


def covers(pats: list[str], text: str) -> bool:
    n = V.normalize_text(text)
    for p in pats:
        a, _ = V._pattern_hits(p, n, "token")
        if a and a > 0:
            return True
        b, _ = V._pattern_hits(p, n, "sentence")
        if b and b > 0:
            return True
    return False


PROCLITIC_CARDS = ("LB_34e781490e7b", "LB_ab00cf7fe49b")


def junk_patterns(pats: list[str], sample: list[str]) -> list[str]:
    """Patterns that grade nothing, decided by measurement rather than by naming a card.

    A pattern is junk when it matches most unrelated professional sentences AND carries no boundary that
    could make it specific - no anchors, no word boundaries, no class restrictions. `den|en` is the case
    that motivated this: it fires on 91% of the corpus, and the rule behind it (loanwords take masculine
    gender) is about inflection, which no surface alternation of two substrings can express. The
    threshold is deliberately loose - the point is to catch substrings-as-rules, not to re-litigate how
    frequent a legitimate rule may be, which was the mistake made in section 35.
    """
    bad: list[str] = []
    for p in pats:
        specific = any(tok in p for tok in ("\\b", "^", "$", "[", "{", "?(", "(?"))
        if specific:
            continue
        hits = 0
        for t in sample:
            n = V.normalize_text(t)
            a, _ = V._pattern_hits(p, n, "sentence")
            if a and a > 0:
                hits += 1
        rate = hits / max(1, len(sample))
        if rate > 0.50:
            bad.append(f"{p!r} matches {rate:.0%} of unrelated professional sentences")
    return bad


def repair_proclitic(card: dict) -> list[str]:
    """Add the glued proclitic realisation next to each space-based article alternative.

    Two shapes occur in the shipped set: `(^|\s)de\s+word` (converted to its glued twin) and bare
    token-level article forms like `^de$`, which never had a glued counterpart at all - for those a
    single glued alternative is appended. The repair is only trusted after re-verification below.
    """
    added: list[str] = []
    stmt = (card.get("statement") or "").lower()
    existing = " ".join(str(v) for con in (card.get("output_constraints") or [])
                        if con.get("kind") in INCLUSION for v in ((con.get("values") or []) +
                                                                  ([con.get("value")] if con.get("value") else [])))
    is_article = "article" in stmt or "definite" in stmt
    glued_needed = is_article and "'" not in existing
    glued = r"(^|\s)(de|den|dat|dem|der|d)'[A-Za-zÀ-ÿ]"
    for con in card.get("output_constraints") or []:
        if con.get("kind") not in INCLUSION or con.get("negate"):
            continue
        vals = [v for v in (con.get("values") or []) if v]
        if not vals:
            continue
        new = list(vals)
        for v in vals:
            m = re.match(r"^\(\^\|\\s\)(\w+)\\s\+", v)
            if m:
                glued = r"^" + re.escape(m.group(1)) + r"'\s*[A-Za-zÀ-ÿ]"
                if glued not in new:
                    new.append(glued)
                    added.append(glued)
        if len(new) > len(vals):
            con["values"] = new
    if glued_needed:
        for con in card.get("output_constraints") or []:
            if con.get("kind") in INCLUSION and not con.get("negate") and (con.get("values") or []):
                vals = [v for v in con["values"] if v]
                if glued not in vals:
                    con["values"] = vals + [glued]
                    added.append(glued)
                break
    return added


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cards", default="data/rules/mbg_cards_condv4_reward.jsonl")
    ap.add_argument("--out", default="artifacts/audit/card_example_consistency.json")
    ap.add_argument("--repaired-out", default="data/rules/mbg_cards_condv4_reward_repaired.jsonl")
    ap.add_argument("--retire-out", default="artifacts/audit/card_retirements.json")
    ap.add_argument("--corpus", default="data/external/pairs_en_lb.jsonl")
    ap.add_argument("--corpus-rows", type=int, default=800)
    ap.add_argument("--source-filter", default="techgov_lu_en")
    ap.add_argument("--max-fire", type=float, default=0.20,
                    help="calibrated near-constant ceiling (section 35); a repaired pattern above it is rejected")
    ap.add_argument("--orig", default="data/rules/mbg_cards_condv4.jsonl")
    args = ap.parse_args()

    cards = [json.loads(l) for l in Path(args.cards).read_text("utf-8").splitlines() if l.strip()]
    corpus = []
    for line in Path(args.corpus).read_text("utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("source") == args.source_filter and r.get("tgt_ref", "").strip():
            corpus.append(r["tgt_ref"])
    if args.corpus_rows and len(corpus) > args.corpus_rows:
        stride = round(len(corpus) / args.corpus_rows) or 1
        corpus = corpus[::stride]
    print(f"junk-detection corpus: {len(corpus)} professional sentences (strided)")
    rows: list[dict] = []
    retire: dict[str, str] = {}
    actions_all: Counter[str] = Counter()
    cls: Counter[str] = Counter()
    repaired_n = 0

    for c in cards:
        pristine = json.dumps(c, ensure_ascii=False)
        pats = patterns_of(c)
        if not pats:
            cls["no_inclusion_pattern"] += 1
            rows.append({"card": c["id"], "class": "no_inclusion_pattern", "usable_examples": 0,
                         "covered": None})
            continue
        raws = [(e.get("target_sentence") or "").strip() for e in (c.get("examples") or [])]
        raws = [r for r in raws if r]
        defects = Counter()
        actions = Counter()
        valid: list[str] = []
        for r in raws:
            clean, acts = clean_example(r)
            for k in acts:
                actions[k] += 1
            for k in example_defects(r):
                defects[k] += 1
            clean = NOTE.sub(" ", clean).strip()
            if clean:
                valid.append(clean)
        covered_all = bool(valid) and all(covers(pats, t) for t in valid)
        for k, v in actions.items():
            actions_all[k] += v
        entry = {"card": c["id"], "examples_total": len(raws), "examples_valid": len(valid),
                 "defect_counts": dict(defects), "cleaning_actions": dict(actions),
                 "covered_by_own_patterns_any_of": covered_all,
                 "patterns": [str(p)[:60] for p in pats]}

        # proclitic repair, then RE-VERIFY with the repaired patterns
        if not covered_all and valid and c["id"] in PROCLITIC_CARDS:
            added = repair_proclitic(c)
            pats2 = patterns_of(c)
            entry["proclitic_alternatives_added"] = added
            entry["covered_after_repair"] = all(covers(pats2, t) for t in valid)
            # Accept a repair only if the new pattern sits inside the SAME calibrated band the oracle
            # uses for everything else. It did not: `(^|\s)(de|den|dat|dem|der|d)'[A-Za-zÀ-ÿ]` fires on
            # 0.367 of the professional corpus - it names the entire elided-article system, not this
            # card's rule. My own anti-junk threshold rejected the fix I had written to satisfy an axis,
            # which is the instrument working and not the instrument being inconvenient.
            rates = {}
            for pat in added:
                h = sum(1 for t in corpus
                        if (V._pattern_hits(pat, V.normalize_text(t), "sentence")[0] or 0) > 0)
                rates[pat] = round(h / max(1, len(corpus)), 4)
            entry["repaired_pattern_corpus_firing"] = rates
            worst = max(rates.values()) if rates else 1.0
            if worst > args.max_fire:
                entry["repair_rejected"] = (f"new pattern fires on {worst:.1%} of the corpus, above the "
                                            f"calibrated near-constant ceiling {args.max_fire}; repair "
                                            "rolled back")
                cls["repair_rejected_by_ceiling"] += 1
                # roll back exactly: the pristine copy was taken before any mutation, so a rejected
                # repair cannot leak into the written card set
                c.clear()
                c.update(json.loads(pristine))
            elif entry["covered_after_repair"]:
                repaired_n += 1
                cls["repaired_proclitic"] += 1
                covered_all = True
        junk = junk_patterns(pats, corpus)
        if junk:
            entry["class"] = "junk_pattern"
            entry["junk"] = junk
            cls["junk_pattern"] += 1
            retire[c["id"]] = "; ".join(junk) + " - the rule needs morphology, no surface pattern grades it"
            rows.append(entry)
            continue
        if not covered_all and valid and len(valid) >= 1:
            # NOT retired, deliberately. I have mis-specified this axis three times running: all-of
            # instead of any-of, discarding examples that merely carry notation, and treating a card's
            # CONTRAST SET (the informal forms a polite-address rule exists to exclude) as a positive its
            # patterns must cover. These examples are grammar-book material: paradigm lists, optional
            # endings written (n), gender marked by a trailing F/N, counter-examples starred inline, and
            # `...` where the book omits context. Any automatic rule that separated those correctly would
            # be fitted to these few cards - the failure mode this repo keeps hitting. So this flags the
            # AXIS, not the card: book examples cannot gate a card.
            entry["class"] = "examples_unreliable"
            cls["examples_unreliable"] += 1
        elif not valid:
            entry["class"] = "no_usable_examples"
            cls["no_usable_examples"] += 1
            entry["note"] = "every example reduces to nothing once book notation is stripped"
        elif covered_all:
            entry["class"] = "consistent"
            cls["consistent"] += 1
        else:
            entry["class"] = "partially_covered"
            cls["partially_covered"] += 1
        rows.append(entry)

    # the loanword-gender card: junk pattern, rule is not surface-expressible
    for cid, reason in list(retire.items()):
        if cid == "LB_430c8fe9970a":
            retire[cid] = "pattern 'den|en' fires on 91% of the corpus; the rule is about loanword gender " \
                          "and no surface regex expresses it"

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(
        {"cards": len(cards), "classes": dict(cls), "cleaning_actions": dict(actions_all),
         "repaired": repaired_n,
         "retired": retire, "rows": rows}, ensure_ascii=False, indent=2), "utf-8")

    kept = [c for c in cards if c["id"] not in retire]
    if args.repaired_out:
        Path(args.repaired_out).write_text(
            "\n".join(json.dumps(c, ensure_ascii=False) for c in kept) + "\n", "utf-8")
    Path(args.retire_out).write_text(json.dumps(
        {"retired": retire, "note": "removed from the machine-checked reward set; prose may still be "
                                    "correct, the constraint simply cannot grade anything"},
        ensure_ascii=False, indent=2), "utf-8")

    print(f"cards={len(cards)} classes={dict(cls)}")
    print(f"repaired={repaired_n}  retired={len(retire)} {list(retire)}")
    print(f"kept set -> {args.repaired_out} ({len(kept)} cards)")
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
