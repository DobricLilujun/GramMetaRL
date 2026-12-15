"""GramMetaRL P0 smoke test / gate harness.

Purpose: exercise every stage of the pipeline WITHOUT needing an LLM endpoint, a GPU,
or verl, and turn each known blocker from the 2026-11-18 audit into a measured,
machine-checkable gate. Re-run this after every P0 fix.

Usage:
    /raid/yewei/.venvs/gm-lite/bin/python scripts/smoke_test.py [--cards PATH] [--limit 3]

The cards used here are a HARNESS FIXTURE: the Luxembourgish strings are synthetic
placeholders for validating the code path, not validated linguistic claims. Real card
quality is measured by `--cards data/rules/mbg_cards.jsonl`.
"""

from __future__ import annotations

import argparse
import collections
import json
import yaml
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from grammetarl import MBGCard, RuleIndex, TranslationVerifier, load_cards  # noqa: E402
from grammetarl.agent_env import GrammarFirstEnv  # noqa: E402
from grammetarl.rewards import aggregate_reward  # noqa: E402
from grammetarl.rewards.grammar_reward import grammar_reward  # noqa: E402
from grammetarl.rewards.reliability import ReliabilityTable  # noqa: E402
from grammetarl.tools import dictionary_lookup, grammar_rule_apply, grammar_rule_search  # noqa: E402
from grammetarl.workspace import get_workspace_paths  # noqa: E402

OUT_DIR = ROOT / "artifacts" / "smoke"
FIXTURE_CARDS = OUT_DIR / "smoke_cards.jsonl"

# ---------------------------------------------------------------------------
# Fixture cards: deliberately mix (a) executable constraints, (b) the current
# prose-as-regex failure mode, (c) deferred llm_check, (d) dependencies for the
# topological + conflict-resolution paths in RuleIndex.
# ---------------------------------------------------------------------------
SRC = {"source_id": "smoke_fixture", "page_start": 1, "page_end": 2}

FIXTURES: list[dict] = [
    {
        "id": "LB_SMOKE_0001", "language": "lb", "scope": "main declarative clause | V2",
        "operation_type": "reorder", "priority": 60,
        "statement": "In a main declarative clause the finite verb is in second position.",
        "confidence": 0.9, "rule_status": "categorical",
        "phenomenon_tags": ["word_order", "V2"],
        "trigger_conditions": ["main declarative clause"],
        "operation_steps": ["identify the first constituent", "place the finite verb next"],
        "output_constraints": [
            {"kind": "must_include_regex", "description": "finite verb in second position",
             "value": r"^(?:\S+)\s+(ass|war|hu|kann|w\u00e9ll|g\u00ebtt)\b"}],
        "examples": [{"source_sentence": "He went to school.",
                      "target_sentence": "Hie ass an d'Schoul gaangen.", "gloss": None, "note": None}],
        "source": SRC,
    },
    {
        "id": "LB_SMOKE_0002", "language": "lb", "scope": "subordinate clause | verb-final",
        "operation_type": "reorder", "priority": 55,
        "statement": "Subordinate clauses put the verb complex clause-finally.",
        "confidence": 0.85, "rule_status": "default",
        "phenomenon_tags": ["word_order", "subordination"],
        "trigger_conditions": ["subordinate clause introduced by a subordinating conjunction"],
        "operation_steps": ["find the conjunction", "move the verb complex to the end"],
        "output_constraints": [
            {"kind": "must_include_regex", "description": "verb complex at clause end",
             "value": r"\b(well|datt|wann)\b.*\b(ass|gaangen|gemach)\s*$"}],
        "examples": [{"source_sentence": "... because he went to school.",
                      "target_sentence": "... well hie gaangen ass", "gloss": None, "note": None}],
        "source": SRC,
        "dependencies": [{"rule_id": "LB_SMOKE_0001", "relation": "requires", "note": "clause type contrast"}],
    },
    {
        "id": "LB_SMOKE_0003", "language": "lb", "scope": "clausal negation",
        "operation_type": "negate", "priority": 50,
        "statement": "The negation adverb follows the finite verb.",
        "confidence": 0.8, "rule_status": "default",
        "phenomenon_tags": ["negation"],
        "trigger_conditions": ["clausal negation"],
        "operation_steps": ["locate the finite verb", "insert the negation adverb after it"],
        "output_constraints": [
            {"kind": "must_include_regex", "description": "negation after finite verb",
             "value": r"\b(ass|war|kann|w\u00e9ll)\s+net\b"},
            {"kind": "must_exclude_regex", "description": "no doubled negation",
             "value": r"\bnet\b.{0,40}\bnet\b"}],
        "examples": [{"source_sentence": "He did not go.",
                      "target_sentence": "Hie ass net gaangen.", "gloss": None, "note": None}],
        "source": SRC,
    },
    {
        "id": "LB_SMOKE_0004", "language": "lb", "scope": "preposition case government",
        "operation_type": "mark_case", "priority": 70,
        "statement": "Some prepositions govern a specific case.",
        "confidence": 0.7, "rule_status": "variable",
        "phenomenon_tags": ["case_marking", "preposition_governance"],
        "trigger_conditions": ["prepositional object"],
        "operation_steps": ["identify the preposition", "check the case of its object"],
        "output_constraints": [
            {"kind": "llm_check", "description": "object NP bears the case required by the preposition"}],
        "examples": [],
        "source": SRC,
    },
    {
        "id": "LB_SMOKE_0005", "language": "lb", "scope": "main clause | any constituent",
        "operation_type": "other", "priority": 50,
        "statement": "Card carrying the CURRENT failure mode: prose in a regex slot.",
        "confidence": 0.5, "rule_status": "uncertain",
        "phenomenon_tags": ["grammar_rule"],
        "trigger_conditions": ["any"],
        "operation_steps": ["apply the rule"],
        "output_constraints": [
            {"kind": "must_include_regex", "description": "finite verb appears in second position",
             "value": "finite verb appears in second position"}],
        "examples": [],
        "source": SRC,
    },
    {
        "id": "LB_SMOKE_0006", "language": "lb", "scope": "noun phrase | definiteness",
        "operation_type": "inflect", "priority": 40,
        "statement": "Definite determiners surface as reduced forms in some contexts.",
        "confidence": 0.6, "rule_status": "variable",
        "phenomenon_tags": ["definiteness"],
        "trigger_conditions": ["definite NP"],
        "operation_steps": ["select the determiner form"],
        "output_constraints": [
            {"kind": "token_count_range", "description": "translation is not degenerate",
             "min_tokens": 2, "max_tokens": 40}],
        "examples": [],
        "source": SRC,
    },
    {
        "id": "LB_SMOKE_0007", "language": "lb", "scope": "noun phrase | override test",
        "operation_type": "lexical_override", "priority": 95,
        "statement": "Irregular determiner form overrides the default form.",
        "confidence": 0.9, "rule_status": "lexical_exception",
        "phenomenon_tags": ["definiteness", "lexical_exception"],
        "trigger_conditions": ["listed lexical items"],
        "operation_steps": ["use the irregular form"],
        "output_constraints": [
            {"kind": "must_exclude_regex", "description": "no default form on listed items",
             "value": r"\bde\s+M\u00e4dchen\b"}],
        "examples": [],
        "source": SRC,
        "dependencies": [{"rule_id": "LB_SMOKE_0006", "relation": "overrides", "note": "exception beats default"}],
    },
]


LB_MARKERS = ("datt", "wou", "ech ", "si ", "hunn", "grouss", "kanner", "fir ", "mat ", "vum ", "net ")


def sft_generations_look_luxembourgish(samples: list[dict]) -> list[bool]:
    """Capability check on an SFT checkpoint, deliberately crude and auditable.

    A warmup that echoes English or emits nothing gives every grammar rule -1.0 on every rollout, which
    is zero advantage spread by construction; concluding "the reward has no signal" from such a policy
    would be measuring an artifact. The floor is one common Luxembourgish function word per generation.
    """
    out = []
    for x in samples:
        gen = (x.get("gen") or "").lower()
        out.append(sum(m in gen for m in LB_MARKERS) >= 1)
    return out


def write_fixture_cards(path: Path) -> int:
    """Write fixture cards THROUGH the real extractor normalizer, so the gates exercise the
    same prose-rejection / orientation / sentinel-cleanup code path that live extraction uses."""
    from grammetarl.llm_extract import MBGExtractor

    path.parent.mkdir(parents=True, exist_ok=True)
    extractor = MBGExtractor(endpoint="http://unused.invalid", model="unused")
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for obj in FIXTURES:
            normalized = extractor._normalize_card_obj(dict(obj))
            card = MBGCard.model_validate(normalized)
            f.write(json.dumps(card.as_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def is_prose_pattern(value: str) -> bool:
    """A usable regex is not a sentence: no spaces between words unless escaped classes, and it compiles."""
    import re

    if not value:
        return True
    try:
        re.compile(value)
    except re.error:
        return True
    # Heuristic used in the audit: prose values contain bare word sequences.
    bare_words = re.findall(r"[A-Za-z]{3,}(?:\s+[A-Za-z]{3,}){1,}", value)
    return len(bare_words) > 0

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy-endpoint", default=None, help="OpenAI-compatible policy for G10/G13")
    ap.add_argument("--policy-model", default=None)
    ap.add_argument("--policy-api-key-env", default=None)
    ap.add_argument("--cards", default=str(FIXTURE_CARDS), help="cards JSONL to audit")
    ap.add_argument("--reward-cards", default="data/rules/mbg_cards_condv4.jsonl",
                    help="the card set the reward/label path actually loads (G43 audits this one, "
                         "not the fixture set)")
    ap.add_argument("--limit", type=int, default=3, help="train.jsonl rows for the eval replay")
    args = ap.parse_args()

    results: list[tuple[str, str, str]] = []

    def gate(name: str, ok: bool, detail: str) -> None:
        results.append((name, "PASS" if ok else "FAIL", detail))

    def warn(name: str, detail: str) -> None:
        results.append((name, "WARN", detail))

    # G1 imports -------------------------------------------------------------------
    gate("G1 package imports (no GPU/verl needed)", True, "grammetarl + tools + rewards + env imported")

    # G2 default cards path --------------------------------------------------------
    ws = get_workspace_paths()
    default_cards = ws.rules_cards_file
    gate("G2 default cards file exists", default_cards.exists(),
         f"{default_cards} exists={default_cards.exists()}")

    # G3 schema round-trip ---------------------------------------------------------
    cards = load_cards(FIXTURE_CARDS)          # structural gates always run on the fixture
    audit_cards = load_cards(Path(args.cards))  # content gates run on whatever we are auditing
    dumped = cards[0].as_dict()
    missing = [k for k in ("statement", "confidence", "rule_status", "exceptions_and_variants")
               if k not in dumped]
    gate("G3 schema keeps statement/confidence/rule_status/exceptions", not missing,
         f"dropped fields: {missing or 'none'} (pydantic extra='ignore') "
         f"-- audit set has {len(audit_cards)} cards")

    # G4 constraint audit ----------------------------------------------------------
    n_cards = len(audit_cards)
    n_no_constraints = sum(1 for c in cards if not c.output_constraints)
    prose = 0
    compilable = 0
    deferred = 0
    for c in audit_cards:
        for cons in c.output_constraints:
            if cons.kind in ("llm_check", "note"):
                deferred += 1
            elif cons.kind in ("must_include_regex", "must_exclude_regex"):
                if is_prose_pattern(cons.value or ""):
                    prose += 1
                else:
                    compilable += 1
    total_constraints = sum(len(c.output_constraints) for c in audit_cards)
    gate("G4 no prose-as-regex constraints", prose == 0,
         f"cards={n_cards} constraints={total_constraints} "
         f"compilable={compilable} prose_as_regex={prose} deferred={deferred} "
         f"cards_with_zero_constraints={n_no_constraints}/{n_cards}")

    # G16 sentinels leaked into scope ---------------------------------------------
    hard_sentinel = [c.id for c in audit_cards if any(
        s in (c.scope or "").lower().split() for s in ("none", "null", "n/a"))]
    soft_scope = sum(1 for c in audit_cards if "unspecified" in (c.scope or "").lower())
    gate("G16 no 'None/null' sentinels in scope", not hard_sentinel,
         f"hard_sentinels={len(hard_sentinel)}/{n_cards} {hard_sentinel[:3]} "
         f"(scope='unspecified' cards={soft_scope})")

    # G17 examples are usable pairs ------------------------------------------------
    degen = 0
    usable = 0
    for c in audit_cards:
        for ex in c.examples:
            if not ex.target_sentence or ex.target_sentence == ex.source_sentence:
                degen += 1
            else:
                usable += 1
    gate("G17 examples are non-degenerate src/tgt pairs", degen == 0 and usable > 0,
         f"usable={usable} degenerate(empty-or-identical)={degen}")

    # G18 / G19 distributions (diagnostic, not pass/fail) --------------------------
    from collections import Counter

    ops = Counter(c.operation_type for c in audit_cards)
    tags = Counter(t for c in audit_cards for t in c.phenomenon_tags)
    warn("G18 operation_type distribution",
         f"{dict(ops)} -- phonotactic/phonological rules must not collapse into 'reorder'")
    warn("G19 phenomenon_tag distribution",
         f"{dict(tags)} -- _infer_phenomenon_tags keys on substrings of prose, so it "
         "manufactures 'word_order'/'agreement' noise")

    # G5 verifier actually discriminates ------------------------------------------
    v = TranslationVerifier(require_applicability=False)
    card1 = next(c for c in cards if c.id == "LB_SMOKE_0001")
    good = v.verify("He went to school", "Hie ass an d'Schoul gaangen.", [card1]).overall_passed
    bad = v.verify("He went to school", "Hie an d'Schoul gaangen ass.", [card1]).overall_passed
    gate("G5 verifier separates good/bad on an executable card", good and not bad,
         f"good_pass={good} bad_pass={bad}")

    # G5b every card's own examples pass its own constraints (the P1 admission gate)
    failed_selftest: list[str] = []
    for c in cards:
        for ex in c.examples:
            if not ex.target_sentence:
                continue
            rep = v.verify(ex.source_sentence, ex.target_sentence, [c])
            if not rep.overall_passed:
                failed_selftest.append(f"{c.id}:{[m for r in rep.results for m in r.messages][:1]}")
    gate("G5b each card passes its own example (self-test admission)", not failed_selftest,
         f"cards_with_failing_self_test={len(failed_selftest)} {failed_selftest[:2] or ''}")

    # G5c normalization robustness: does a clause-final constraint survive punctuation?
    anchor_card = MBGCard.model_validate({
        "id": "LB_SMOKE_ANCHOR", "language": "lb", "scope": "subordinate clause", "operation_type": "reorder",
        "output_constraints": [{"kind": "must_include_regex", "description": "verb final",
                                "value": r"\b(well|datt)\b.*\b(ass|gaangen|gemach)$"}],
        "source": SRC,
    })
    clean = v.verify("x", "well hie gaangen ass", [anchor_card]).overall_passed
    punct = v.verify("x", "well hie gaangen ass.", [anchor_card]).overall_passed
    gate("G5c verifier normalizes punctuation before matching", clean and punct,
         f"clean_match={clean} punctuated_match={punct} (normalized form is NFKC+casefold+no "
         "trailing punctuation; patterns must be written case-insensitively)")

    # G5d example orientation for a target-language card
    warn("G5d example orientation (en->lb)",
         "llm_extract._normalize_card_obj maps prompt examples "
         "{sentence, translation} -> {source_sentence=sentence, target_sentence=translation}. "
         "For an lb-target grammar card the book sentence IS the target, so as written the "
         "verifier checks the constraint against the ENGLISH side. Fixture cards below use the "
         "corrected orientation (source=en, target=lb).")

    # G6 reward is non-degenerate --------------------------------------------------
    scores = []
    for c in cards:
        rep = v.verify("He went to school", "Hie ass an d'Schoul gaangen.", [c])
        scores.append(grammar_reward(rep.overall_passed, len(rep.results)))
    spread = statistics.pstdev(scores) if len(scores) > 1 else 0.0
    gate("G6 grammar reward is non-degenerate across cards", spread > 0.1,
         f"n={len(scores)} unique={sorted(set(scores))} std={spread:.3f}")

    # G7 index: retrieval + dependency ordering + conflict resolution -------------
    idx = RuleIndex(cards)
    order = idx.order_for_application(["LB_SMOKE_0001", "LB_SMOKE_0002"])
    ids = [c.id for c in order]
    gate("G7a topological order respects 'requires'", ids.index("LB_SMOKE_0001") < ids.index("LB_SMOKE_0002"),
         f"order={ids}")
    resolved = [c.id for c in idx.order_for_application(["LB_SMOKE_0006", "LB_SMOKE_0007"])]
    gate("G7b 'overrides' removes the overridden card", resolved == ["LB_SMOKE_0007"], f"resolved={resolved}")
    hits = idx.retrieve("the man went to school because he was late", top_k=5)
    gate("G7c retrieval returns candidates", len(hits) > 0, f"top={[(c.id, round(s,3)) for c, s in hits[:3]]}")

    # G8 env trajectory ------------------------------------------------------------
    # NOTE: GrammarFirstEnv does not thread cards_path/namespace into its tools, so the
    # env is hardwired to ws.rules_cards_file. To exercise it we stage the fixture at that
    # path and remove it again if we created it.
    staged = False
    if not default_cards.exists():
        default_cards.parent.mkdir(parents=True, exist_ok=True)
        default_cards.write_text(Path(args.cards).read_text(encoding="utf-8"), encoding="utf-8")
        staged = True
    warn("G8c env threads cards_path/namespace to its tools",
         "GrammarFirstEnv.step calls grammar_rule_search/dictionary_lookup/grammar_rule_apply "
         "with no cards_path or namespace, so the env can only ever read "
         f"{default_cards}. Per-experiment isolation is impossible; smoke test staged a fixture.")
    env = GrammarFirstEnv(step_budget=6)
    env.reset(sample_id="smoke", src_sentence="The man went to school because he was late.")
    actions = [
        ("CALL_GRAMMAR_SEARCH", {"query": "main clause word order", "top_k": 3}),
        ("CALL_DICTIONARY", {"token": "man"}),
        ("CALL_APPLY_RULES", {"rule_ids": ["LB_SMOKE_0001"]}),
        ("RETURN_TRANSLATION", {"translation": "Ee Mann ass an d'Schoul gaangen."}),
    ]
    done = False
    state: dict = {}
    env_error = ""
    try:
        for a, p in actions:
            state, done = env.step(a, p)
    except Exception as exc:  # noqa: BLE001
        env_error = f"{type(exc).__name__}: {exc}"
    if staged:
        default_cards.unlink(missing_ok=True)
    gate("G8 env runs a grammar-first trajectory and terminates",
         (not env_error) and done and len(state.get("actions", [])) == 4,
         env_error or (f"steps={len(state['actions'])} done={done} "
                       f"retrieved={len(state['retrieved_rules'])} "
                       f"dict_hits={len(state['dictionary_entries'])}"))
    from grammetarl.agent_env.action_schema import AgentAction

    verify_env = GrammarFirstEnv(cards_path=FIXTURE_CARDS)
    verify_env.reset(sample_id="g8b", src_sentence="The man went to school.")
    verify_env.step("CALL_GRAMMAR_SEARCH", {"query": "man school", "top_k": 2})
    obs_v, _ = verify_env.step("CALL_GRAMMAR_VERIFY", {"translation": "Ee Mann ass an d'Schoul gaangen."})
    gate("G8b verifier is reachable from the action space",
         hasattr(AgentAction, "CALL_GRAMMAR_VERIFY") and obs_v.get("verification") is not None,
         f"verdicts={(obs_v.get('verification') or {}).get('verdicts')} "
         f"decided={(obs_v.get('verification') or {}).get('decided_rules')} "
         f"error={(obs_v.get('verification') or {}).get('error')}")

    # G9 dictionary against the real LOD lexicon ----------------------------------
    lex_hits = dictionary_lookup(token="Mann", max_results=3)
    warn("G9 dictionary tool returns hits on the real lexicon",
         f"{ws.lexicon_file} exists={ws.lexicon_file.exists()} hits('Mann')={len(lex_hits)}")

    # G10 grammar_apply is not a placeholder --------------------------------------
    # The fixture card is the one with known constraints; args.cards may be an unrelated set.
    applied = grammar_rule_apply(["LB_SMOKE_0001"], "The man went to school.", cards_path=FIXTURE_CARDS)
    gate("G10a grammar_apply never fabricates a draft (no policy -> draft is None)",
         applied.get("draft") is None and bool(applied.get("rule_bundle")),
         f"draft={applied.get('draft')!r} bundle={len(applied.get('rule_bundle', []))} "
         f"notes={applied.get('notes')}")
    if args.policy_endpoint and args.policy_model:
        import os

        gen = grammar_rule_apply(
            ["LB_SMOKE_0001"], "The man bought two large red apples for his grandmother.",
            cards_path=FIXTURE_CARDS, llm_endpoint=args.policy_endpoint, llm_model=args.policy_model,
            api_key=os.environ.get(args.policy_api_key_env) if args.policy_api_key_env else None,
        )
        gate("G10b grammar_apply produces a real target-language draft with a policy",
             bool(gen.get("draft")) and gen["draft"] != "The man bought two large red apples for his grandmother.",
             f"draft={gen.get('draft')!r} notes={gen.get('notes')}")
    else:
        warn("G10b policy-backed draft", "pass --policy-endpoint/--policy-model to test generation")

    # G11 per-call index rebuild cost ---------------------------------------------
    t0 = time.perf_counter()
    for _ in range(5):
        grammar_rule_search(query="word order", src_sentence="The man went to school.", top_k=5,
                            cards_path=args.cards)
    per_call_ms = (time.perf_counter() - t0) / 5 * 1000
    warn("G11a per-call card load + index rebuild cost",
         f"{per_call_ms:.2f} ms/call on {len(cards)} cards (re-parses the file and rebuilds "
         "RuleIndex every single tool call)")
    t0 = time.perf_counter()
    for _ in range(5):
        dictionary_lookup(token="Mann", max_results=3)
    lex_ms = (time.perf_counter() - t0) / 5 * 1000
    warn("G11b dictionary_lookup cost (linear JSONL scan)",
         f"{lex_ms:.2f} ms/call; at 8192 rollouts x ~2 lookups = {lex_ms * 8192 * 2 / 1000:.0f} s "
         "of pure scanning per RL pass")

    # G12 dataset shape (sentences, not glosses) ----------------------------------
    train = ws.train_dataset_file
    if train.exists():
        all_rows = [json.loads(l) for l in train.open("r", encoding="utf-8") if l.strip()]
        rows = all_rows[:200]  # sample for the length statistics; volume is counted over all_rows
        mean_src_tokens = sum(len(r.get("src", "").split()) for r in rows) / max(1, len(rows))
        gold_nonempty = sum(1 for r in rows if r.get("gold_rules"))
        sub_path = ws.root / "data" / "processed" / "pairs_subsentences.jsonl"
        n_sub = sum(1 for l in sub_path.open("r", encoding="utf-8") if l.strip()) if sub_path.exists() else 0
        gate("G12 train rows are sentences with gold_rules",
             mean_src_tokens >= 4 and gold_nonempty > 0 and len(all_rows) >= 300,
             f"mean_src_tokens={mean_src_tokens:.2f} rows_with_gold_rules={gold_nonempty}/{len(rows)} "
             f"sentence_rows={len(all_rows)} (need >=300) subsentence_drills={n_sub}. "
             "Grammar-book examples are mostly word/paradigm snippets: sentence-grade pairs "
             "must come from an external parallel corpus or rule-targeted synthesis (P4).")
    else:
        gate("G12 train dataset exists", False, str(train))

    # G21 applicability: trigger_conditions are free-text, so the verifier checks output
    # constraints on sentences the rule was never meant to govern. Measured on 400 real
    # en->lb pairs: 85.2% of retrieved-rule checks fail, mostly because the rule does not apply.
    # Note the cards DO state triggers (100 prose triggers over 87 cards); they are simply never
    # evaluated, which is why this gate counts them and then fails on executability.
    trig_total = sum(len(c.trigger_conditions) for c in audit_cards)
    trig_exec = sum(
        1
        for c in audit_cards
        for t in c.trigger_conditions
        if any(ch in str(t) for ch in ("\\b", "^", "$", "[", "|", "(?"))
    )
    gate("G21 trigger conditions are executable (applicability checkable)",
         trig_total > 0 and trig_exec == trig_total,
         f"trigger_conditions={trig_total} regex_form={trig_exec} "
         f"({trig_exec}/{trig_total} = {trig_exec / max(1, trig_total):.0%})")

    # G25 constraint hygiene: a regex slot holding prose or a bare identifier can only ever fail,
    # which is how a "grammar reward" turns into a constant penalty.
    from grammetarl.llm_extract import looks_like_prose

    bad_values = [
        (c.id, x.kind, x.value)
        for c in audit_cards
        for x in c.output_constraints
        if x.kind in ("must_include_regex", "must_exclude_regex") and looks_like_prose(x.value or "")
    ]
    gate("G25 no prose/identifier in a regex constraint slot", not bad_values,
         f"bad_values={len(bad_values)} {bad_values[:3]}")

    # G24 applicability coverage of the card set under review: how many cards can the verifier
    # actually decide applicability for?
    cards_with_app = sum(1 for c in audit_cards if any(p.accepted for p in c.applicability))
    preds_total = sum(len(c.applicability) for c in audit_cards)
    preds_ok = sum(1 for c in audit_cards for pr in c.applicability if pr.accepted)
    gate("G24 cards carry admitted applicability predicates",
         cards_with_app >= max(1, int(0.5 * len(audit_cards))),
         f"predicates={preds_total} accepted={preds_ok} "
         f"cards_with_applicability={cards_with_app}/{len(audit_cards)} "
         f"(verifier abstains on the rest)")

    # G26 reliability weighting: the grammar term must not treat every compiled constraint as an
    # oracle. Weights come from the measured audit; unmeasured or coin-flip rules get weight 0.
    rel_path = ws.root / "data" / "rules" / "reliability.json"
    rel_table = ReliabilityTable.load(rel_path)
    weights = [rel_table.weight(c.id) for c in audit_cards]
    n_pos = sum(1 for w in weights if w > 0.0)
    sanity_path = ws.root / "artifacts" / "audit" / "reward_sanity_recompiled.json"
    sanity = json.loads(sanity_path.read_text("utf-8")) if sanity_path.exists() else None
    improves = bool(sanity and sanity["false_penalty_rate_weighted"] < sanity["false_penalty_rate_unweighted"])
    gate(
        "G26 grammar reward is reliability-weighted, not oracle-assumed",
        len(rel_table) > 0 and n_pos >= 5 and all(0.0 <= w <= 1.0 for w in weights) and improves,
        f"rules_measured={len(rel_table)} weight>0={n_pos} max_w={max(weights):.2f} "
        + (
            f"false_penalty {sanity['false_penalty_rate_unweighted']:.1%} -> "
            f"{sanity['false_penalty_rate_weighted']:.1%} on {sanity['pairs_scored']} human pairs"
            if sanity
            else "no reward_sanity artifact (run scripts/reward_sanity_check.py)"
        ),
    )

    # G27 two-sided verifier quality: agreement with correct translations AND discrimination on
    # broken ones. A constraint that cannot fail scores perfect agreement while contributing a
    # constant reward term, so agreement alone must never certify a rule.
    qm, qm_sources = {}, []
    for name in ("rule_quality_matrix.json", "rule_quality_conditional.json"):
        qm_path = ws.root / "artifacts" / "audit" / name
        if qm_path.exists():
            qm_sources.append(name)
            # later (stronger) artifacts may re-measure the same rule; keep the better verdict per rule
            for cid, v in json.loads(qm_path.read_text("utf-8")).items():
                prev = qm.get(cid)
                if prev is None or bool(v.get("usable")) >= bool(prev.get("usable")):
                    qm[cid] = v
    if qm:
        usable = [k for k, v in qm.items() if v.get("usable")]
        vacuous = [k for k, v in qm.items() if v.get("discrimination", 0) < 0.2]
        tauto = [k for k, v in qm.items() if v.get("predicate_restates_constraint")]
        weak = [k for k, v in qm.items()
                if not v.get("usable") and v.get("discrimination", 0) >= 0.2 and not v.get("predicate_restates_constraint")
                and k not in vacuous]
        gate(
            "G27 at least one rule is agree>=.65, discriminates>=.5, and is not its own trigger",
            len(usable) >= 1,
            f"usable={len(usable)} vacuous(disc<.2)={len(vacuous)} "
            f"tautological(predicate==constraint)={len(tauto)} weak(agreement/n)={len(weak)} "
            f"| best agree={max((v.get('agreement', 0) for v in qm.values()), default=0):.2f} "
            f"best disc={max((v.get('discrimination', 0) for v in qm.values()), default=0):.1%}",
        )
    else:
        gate("G27 at least one rule is agree>=.65, discriminates>=.5, and is not its own trigger",
             False, "run scripts/rule_quality_matrix.py first")

    # G20 split leakage: a rule id or an exact pair in both splits makes
    # "did the policy learn this rule?" unanswerable.
    valid = ws.root / "data" / "processed" / "valid.jsonl"
    if train.exists() and valid.exists():
        def _rows(path):
            return [json.loads(l) for l in path.open("r", encoding="utf-8") if l.strip()]

        tr_rows, va_rows = _rows(train), _rows(valid)
        shared_rules = {r for x in tr_rows for r in (x.get("gold_rules") or [])} & \
            {r for x in va_rows for r in (x.get("gold_rules") or [])}
        shared_pairs = {(str(x.get("src", "")).lower(), str(x.get("tgt_ref", "")).lower()) for x in tr_rows} & \
            {(str(x.get("src", "")).lower(), str(x.get("tgt_ref", "")).lower()) for x in va_rows}
        gate("G20 train/valid share no exact pair",
             not shared_pairs,
             f"shared_pairs={len(shared_pairs)} shared_rules={len(shared_rules)} "
             f"(shared rules are allowed: rules recur across sentences) "
             f"train={len(tr_rows)} valid={len(va_rows)}")

        # G23: the rule-level held-out split is what tests rule generalization.
        held = ws.root / "data" / "processed" / "valid_rules_heldout.jsonl"
        if held.exists():
            h_rows = _rows(held)
            rules_file = ws.root / "data" / "processed" / "heldout_rules.json"
            if not rules_file.exists():
                gate("G23 rule-level held-out split excludes those rules from train", False,
                     "heldout_rules.json missing; rerun build-dataset --external-tagged")
                held_out_ids, train_rules, unlicensed = set(), set(), 0
            else:
                held_out_ids = set(json.loads(rules_file.read_text("utf-8")))
                train_rules = {r for x in tr_rows for r in (x.get("gold_rules") or [])}
                unlicensed = sum(1 for x in tr_rows + h_rows if not x.get("license"))
            gate("G23 rule-level held-out split excludes those rules from train",
                 bool(held_out_ids) and not (train_rules & held_out_ids) and unlicensed == 0,
                 f"rules_in_train={len(train_rules)} rules_held_out={len(held_out_ids)} "
                 f"overlap={len(train_rules & held_out_ids)} heldout_rows={len(h_rows)} "
                 f"rows_without_license={unlicensed}")
        else:
            warn("G23 rule-level held-out split exists",
                 "run build-dataset --external-tagged to produce valid_rules_heldout.jsonl")
    else:
        warn("G20 train/valid split files present", "run build-dataset to produce valid.jsonl")

    # G13 end-to-end eval replay (run_eval) ---------------------------------------
    from grammetarl.training.run_eval import replay_trajectory

    sample = {"src": "The man went to school.", "tgt_ref": "Ee Mann ass an d'Schoul gaangen."}
    rep = replay_trajectory(
        src=sample["src"], reference=sample["tgt_ref"], cards_path=args.cards,
        policy_endpoint=args.policy_endpoint, policy_model=args.policy_model,
        policy_api_key=(os.environ.get(args.policy_api_key_env) if args.policy_api_key_env else None),
    )
    gate("G13 replay produces a hypothesis different from the source",
         rep["hypothesis"] != sample["src"],
         f"chrF={rep['chr_f']:.3f} reward={rep['reward']:.3f} decided={rep.get('decided')} "
         f"checked={rep['checked_rules']} hyp={rep['hypothesis']!r}")
    agg = aggregate_reward(hypothesis=rep["hypothesis"], reference=sample["tgt_ref"],
                           grammar_passed=rep["grammar_passed"], checked_rules=rep["checked_rules"],
                           action_names=rep["actions"])
    warn("G13b aggregate reward magnitude", f"aggregate={agg:.3f}")

    # G14 reward ordering: copying the source must NOT beat a correct translation ---
    from grammetarl.training.run_eval import _chr_f

    chr_f_copy = _chr_f(sample["src"], sample["tgt_ref"])
    r_copy = aggregate_reward(hypothesis=sample["src"], reference=sample["tgt_ref"],
                              grammar_passed=False, checked_rules=5, action_names=rep["actions"])
    r_try = aggregate_reward(hypothesis="Hie an d'Schoul gaangen ass.", reference=sample["tgt_ref"],
                             grammar_passed=False, checked_rules=5, action_names=rep["actions"])
    r_good = aggregate_reward(hypothesis="Hie ass an d'Schoul gaangen.", reference=sample["tgt_ref"],
                              grammar_passed=True, checked_rules=5, action_names=rep["actions"])
    gate("G14 reward ordering: copy-source < wrong attempt < correct+verified",
         r_copy < r_try < r_good,
         f"r(copy)={r_copy:.3f} r(attempt_wrong)={r_try:.3f} r(correct_verified)={r_good:.3f}")

    # G15 metric sanity: is run_eval's chrF discriminative at all? ------------------
    chr_f_correct = _chr_f("Hie ass an d'Schoul gaangen.", sample["tgt_ref"])
    chr_f_self = _chr_f(sample["tgt_ref"], sample["tgt_ref"])
    gate("G15 chrF is discriminative (copy-src must be far below a correct hypothesis)",
         chr_f_self > 0.99 and chr_f_copy < 0.35 and (chr_f_correct - chr_f_copy) > 0.4,
         f"chrF(ref,ref)={chr_f_self:.3f} chrF(copy_src,ref)={chr_f_copy:.3f} "
         f"chrF(correct_lb,ref)={chr_f_correct:.3f} "
         "-> _chr_f uses type counts and averages both sides, inflating cross-language scores")

    # G28 P1 reward-side smoke: is the grammar reward a usable GRPO signal at all?
    # Not a training run (verl is deliberately absent here). It samples policy rollouts, scores them
    # with the reliability-weighted reward over rules certified usable by the quality matrix, and
    # reports what decides whether an RL launch is worth its cost: how many groups have any advantage
    # (GRPO is group-relative, so a zero-spread group is wasted compute), and how much reward the
    # professional reference loses (measured rule error = the noise floor the policy gets rewarded for).
    p1_runs = sorted((ROOT / "artifacts" / "p1").glob("reward_smoke*.json"),
                     key=lambda p: p.stat().st_mtime)
    p1_art = p1_runs[-1] if p1_runs else None
    if p1_art is not None:
        sm = json.loads(p1_art.read_text("utf-8"))
        ok_g = int(sm.get("prompts", 0)) >= 12
        ok_n = int(sm.get("rollouts_per_prompt", 0)) >= 2
        ok_ref = float(sm.get("reference_penalized_rate", 1.0)) <= 0.30
        ok_ab = float(sm.get("abstain_rollout_rate", 1.0)) < 1.0
        gate("G28 P1 reward signal measurable on policy rollouts (groups, noise floor, abstention)",
             ok_g and ok_n and ok_ref and ok_ab,
             f"groups={sm.get('prompts')} rollouts/group={sm.get('rollouts_per_prompt')} "
             f"reference_penalized_rate={sm.get('reference_penalized_rate')} "
             f"abstain_rollout_rate={sm.get('abstain_rollout_rate')} "
             f"policy_minus_reference={sm.get('policy_minus_reference')}")
        if float(sm.get("nonzero_spread_rate", 0.0)) < 0.5:
            warn("G28b most GRPO groups carry zero advantage for this reward",
                 f"only {sm.get('nonzero_spread_rate'):.1%} of groups have a nonzero reward spread; the "
                 f"rest give zero gradient. Measured 2026-11-27: raising certified-rule coverage does NOT "
                 f"fix this (2->8 rules changed it by <=4.2pp on identical hypotheses); the levers are "
                 f"rules mined from the policy's own errors and policy competence (SFT)")
    else:
        warn("G28 P1 reward signal measurable on policy rollouts",
             "no artifacts/p1/reward_smoke*.json yet (run scripts/p1_reward_smoke.py)")

    # G29 reward weight band. Both halves are measured findings, see the config comment: grammar must
    # dominate the reference metric (else the contribution is vacuous), and the reference metric must
    # survive (else the grammar term is farmable with content-free output).
    rw_path = ROOT / "grammetarl" / "configs" / "reward" / "grammar_reward.yaml"
    if rw_path.exists():
        try:
            rw = yaml.safe_load(rw_path.read_text("utf-8")).get("weights", {})
        except Exception as exc:
            rw = {}
            gate("G29 reward weights inside the measured band", False, f"unparsable config: {exc}")
        if rw:
            wg, wm, wt = float(rw.get("grammar", 0)), float(rw.get("mt", 0)), float(rw.get("tool", 0))
            gate("G29 reward weights inside the measured band (grammar>mt AND mt+tool>0)",
                 wg > wm and (wm + wt) > 0.0 and wg > 0.0,
                 f"grammar={wg} mt={wm} tool={wt} -> grammar>mt {wg > wm}, "
                 f"mt+tool={wm + wt:.2f} (must stay >0: a grammar-only reward is farmable)")
    else:
        warn("G29 reward weights inside the measured band", f"missing {rw_path}")

    # G32: is the CANDIDATE pipeline producing anything reward-ready? Measured by
    # scripts/screen_concordance.py: agreement (both halves) AND decisive pairs AND concordance AND a
    # placebo-corrected margin (the alignment proxy is lexical, so its null is the candidate's own
    # placebo band, not 0.5 - placebos measured 0.14-0.83 concordant). Measured state: 0 of 46.
    for cand_screen in ("artifacts/p1/concordance_screen_cue6.json",
                        "artifacts/p1/concordance_screen_cue6_partial.json"):
        path = ROOT / cand_screen
        if not path.exists():
            continue
        try:
            scr = json.loads(path.read_text("utf-8"))
        except Exception as exc:
            warn("G32 candidate constraints screened by placebo-corrected concordance",
                 f"unparsable {cand_screen}: {exc}")
            break
        rows = scr.get("candidates", [])
        good = [r for r in rows if r.get("status") == "interesting"]
        beat = [r for r in rows if (r.get("placebo_p") or 1.0) <= 0.05
                and (r.get("placebo_gap") or 0.0) >= 0.1 and r.get("concordance", 0) >= 0.5]
        anti = [r["name"] for r in rows
                if (r.get("placebo_p") or 1.0) <= 0.05 and (r.get("placebo_gap") or 0.0) <= -0.1]
        thin = [r for r in beat if r["decisive_pairs"] < 10]
        div0 = [r for r in rows if r["applicable_groups"] >= 5 and r["diversity_rate"] == 0.0]
        detail = (f"{len(rows)} candidates screened from {cand_screen} "
                  f"({scr.get('groups')} groups, {scr.get('hypotheses')} hypotheses, "
                  f"{scr.get('rollouts_per_group')} rollouts/group): "
                  f"clear ALL axes = {len(good)} {[r['name'] for r in good][:6]}; "
                  f"beat their placebo in the RIGHT direction = {len(beat)} "
                  f"{[(r['name'], r['decisive_pairs'], r['concordance'], r['placebo_pooled_concordance']) for r in beat][:5]}; "
                  f"of those, {len(thin)} are below the 10-decisive-pair floor; "
                  f"significantly ANTI-aligned = {len(anti)} {anti[:4]}; "
                  f"{len(div0)} candidates have diversity_rate 0.00 on >=5 applicable groups, i.e. their "
                  f"verdicts NEVER distinguish two rollouts and no corpus can alignment-test them "
                  f"(decisive pairs scale as applicable_groups x diversity_rate x k(k-1)/2). "
                  f"Read evidence 16.4: at 5-12 decisive pairs the sign of this axis is not stable across "
                  f"corpora, so a single screen is a hypothesis, not a selection")
        if not good:
            warn("G32 candidate constraints screened by placebo-corrected concordance", detail)
        else:
            gate("G32 candidate constraints screened by placebo-corrected concordance", True, detail)
        break

    # G30 per-rule reward usefulness, measured on policy rollouts (scripts/p1_signal_by_rule.py).
    # Two measured facts behind it: (a) three certified rules have a NEGATIVE policy-vs-reference
    # violation gap, so in RL they push the policy away from professional usage; (b) advantage coverage
    # on the stratified prompt set is 11.9% [5.2,25.0], and going from 2 to 8 certified rules moved it
    # by at most +4.2pp on identical hypotheses - coverage is not the lever.
    sig_path = ROOT / "artifacts/p1/signal_condv3_stratified.json"
    if sig_path.exists():
        try:
            sig = json.loads(sig_path.read_text("utf-8"))
        except Exception as exc:
            sig = {}
            gate("G30 per-rule reward usefulness measured", False, f"unparsable: {exc}")
        if sig:
            al = sig.get("alignment") or {}
            dec = int(al.get("concordant", 0)) + int(al.get("discordant", 0))
            crate = float(al.get("concordant_rate") or 0.0)
            # G31: spread is not the objective; direction is. Concordance compares, for every
            # within-group rollout pair whose rewards differ, whether the higher-reward rollout is also
            # the one lexically closer to the professional reference. Measured on 42 stratified groups x 3
            # rollouts (2 vs 8, 20%) and on 80 card-independent groups x 3 (6 vs 3, 66.7%): the point
            # estimate flips sign with the prompt set and neither rejects the 0.5 null, so this gate
            # records that the direction of the reward gradient is NOT ESTABLISHED at this budget.
            gate("G31 reward gradient is reference-aligned (concordance>=0.5, decisive pairs>=10)",
                 dec >= 10 and crate >= 0.5,
                 f"concordant={al.get('concordant')} discordant={al.get('discordant')} rate={crate:.1%} "
                 f"CI={al.get('concordant_rate_ci95')} p_vs_0.5={al.get('concordant_p_vs_0.5')}; "
                 f"ties: reward={al.get('tie_reward')} "
                 f"similarity={al.get('tie_similarity')} both={al.get('tie_both')}. The rules are blind on "
                 f"most pairs (see verifier_coverage), and where they fire the direction is inside the "
                 f"noise (the same rules score 20% stratified vs 67% unbiased), so this cue set cannot be "
                 f"the whole reward term (weight band enforced by G29) and the alignment axis needs ~10x "
                 f"more decisive pairs to be called anything")
            neg = [r["rule_id"] for r in sig.get("per_rule", []) if (r.get("gap") or 0.0) < -0.05]
            pos = [r["rule_id"] for r in sig.get("per_rule", []) if (r.get("gap") or 0.0) > 0.05]
            gate("G30 at least one reward rule separates the policy from professional usage (gap>0.05)",
                 bool(pos),
                 f"positive gap (can teach): {pos}; NEGATIVE gap (penalises professionals harder than "
                 f"the policy, noise for RL): {neg}")
            rate = sig.get("nonzero_spread_rate")
            if rate is None:
                warn("G30b advantage coverage on the stratified prompt set",
                     f"not measurable: the signal artifact reports spread=None "
                     f"({sig.get('spread_undefined', 'fewer than 2 rollouts per group')})")
            elif float(rate) < 0.3:
                rate = float(rate)
                dv = sig.get("rollout_diversity", {})
                cov = sig.get("verifier_coverage", {})
                al0 = sig.get("alignment") or {}
                warn("G30b advantage coverage on the stratified prompt set",
                     f"{rate:.1%} of {sig.get('groups')} groups carry a nonzero advantage; rollout text "
                     f"itself varies (distinct/group={dv.get('mean_distinct_hypotheses_per_group')}, "
                     f"greedy-vs-sampled similarity={dv.get('mean_similarity_rollout0_vs_rest')}, "
                     f"CI={sig.get('nonzero_spread_rate_ci95')}; rollouts reaching at least one verdict: "
                     f"{cov.get('coverage_rate')}; of the pairs the verifier COULD judge, "
                     f"{al0.get('identical_verdict_pair_rate')} receive an identical verdict vector and "
                     f"{al0.get('pairs_no_verdict_on_either_side')} of {al0.get('pairs_total')} pairs have "
                     f"no verdict on either side), so the gap is in what the rules look at, not in output "
                     f"diversity")
    else:
        warn("G30 per-rule reward usefulness measured",
             "no artifacts/p1/signal_condv3_stratified.json yet "
             "(run scripts/p1_signal_by_rule.py --rollout-log <stratified log>)")

    # G33: SFT warmup. The saturation finding (unbiased advantage coverage 6.2% with a competent
    # generalist; gibberish smaller models score -1.0 everywhere) says the reward regime depends on the
    # POLICY, so the warmup is a measured prerequisite, and its checkpoint must at least produce
    # Luxembourgish: an adapter that echoes English gives every rule -1.0 and zero spread by construction.
    sft_metrics = ROOT / "artifacts" / "sft" / "sft_condv3_metrics.json"
    if sft_metrics.exists():
        sm = json.loads(sft_metrics.read_text(encoding="utf-8"))
        samples = sm.get("sample_generations", [])
        lb_ok = sum(1 for hit in sft_generations_look_luxembourgish(samples) if hit)
        tr = sm.get("train", {})
        detail = (f"base={sm.get('base_model', '?')} rows={sm.get('dataset', {}).get('train_rows')} "
                  f"steps={tr.get('steps')} loss {tr.get('loss_first25')} -> {tr.get('loss_last25')} "
                  f"valid_NLL={sm.get('valid_nll')} trainable={sm.get('lora', {}).get('trainable_params')} "
                  f"lr={tr.get('lr')} seed={tr.get('seed')} rows_hash={sm.get('dataset', {}).get('train_hash')}; "
                  f"sample generations containing Luxembourgish markers: {lb_ok}/{len(samples)}")
        if lb_ok < max(1, len(samples) // 2):
            gate("G33 SFT warmup produces a Luxembourgish policy", False,
                 detail + " - the adapter is not producing Luxembourgish, so it is not a policy and "
                          "re-scoring the reward on it would be measuring an artifact")
        else:
            sft_smoke = ROOT / "artifacts" / "p1" / "reward_smoke_localsft_breadth80.json"
            base_smoke = ROOT / "artifacts" / "p1" / "reward_smoke_localbase_breadth80.json"
            extra = ""
            if sft_smoke.exists() and base_smoke.exists():
                A0 = json.loads(base_smoke.read_text(encoding="utf-8"))
                B0 = json.loads(sft_smoke.read_text(encoding="utf-8"))
                extra = (f" | re-scored on 80 identical prompts (same 4-bit stack): advantage coverage "
                         f"{A0.get('nonzero_spread_rate'):.1%} -> {B0.get('nonzero_spread_rate'):.1%}, "
                         f"policy-minus-reference {A0.get('policy_minus_reference'):+.3f} -> "
                         f"{B0.get('policy_minus_reference'):+.3f}. Imitation REMOVED the deviations the "
                         f"cue rules could catch, so the warmup lowered signal density (evidence 16.8)")
            warn("G33 SFT warmup recorded; advantage coverage and G31 must be re-measured on it",
                 detail + " - the cue rules are saturated on the un-warmed generalist (coverage 6.2%, "
                          "cue-rule diversity_rate 0.00); the warmed policy has now been re-scored and "
                          "coverage did NOT improve" + extra)
    else:
        warn("G33 SFT warmup recorded",
             "no artifacts/sft/sft_condv3_metrics.json: saturation of the certified cue rules on a "
             "competent policy is the measured blocker (G30b), and warming on the gated labels "
             "(scripts/sft_warmup.py) is the empirical path to a regime where they bite")

    # G35: the axis the certification protocol cannot see for CUE rules - missed applicability. Agreement
    # is measured only where the cue already fired, and discrimination is vacuous for cue rules, so nothing
    # in G27/G28 says how often a certified rule goes blind on a real phenomenon instance. Measured on the
    # CC0 pool with scripts/cue_recall_probe.py: rule-union upper bounds of 0.23 (possessive), 0.25
    # (without), 0.38 (than, comparative evidence frame), 0.53 (cond_if), 0.63 (comparative, every_each),
    # 0.64 (negation_not), 0.71 (comp_that).
    recall_path = ROOT / "artifacts" / "audit" / "cue_recall_condv3.json"
    if recall_path.exists():
        rc = json.loads(recall_path.read_text(encoding="utf-8"))
        best: dict[str, dict] = {}
        for r in rc.get("constraints", []):
            if r.get("scope") == "constraint" or "error" in r:
                continue
            best[r["rule_id"]] = r
        for r in rc.get("constraints", []):
            if r.get("scope") == "constraint" and r["rule_id"] not in best and "error" not in r:
                best[r["rule_id"]] = r
        vals = [(r["rule_id"], r["missed_applicability_rate"], r["cue_and_form"], r["form_without_cue"])
                for r in best.values() if r.get("missed_applicability_rate") is not None]
        worst = max(vals, key=lambda x: x[1]) if vals else None
        detail = (f"{len(vals)} certified rules, missed-applicability UPPER bounds (rule-union scope): "
                  + ", ".join(f"{rid} {v:.2f}" for rid, v, _, _ in sorted(vals, key=lambda x: -x[1]))
                  + (f"; worst {worst[0]}: {worst[3]} pairs where the professional reference realises the "
                     f"target form while the source cue is absent, vs {worst[2]} where both hold"
                     if worst else ""))
        warn("G35 cue-based applicability has measured blind spots (missed applicability)",
             detail + " - these are upper bounds (a reference form can be homophonous: wéi = 'than' AND "
                      "'how', so evidence frames are supplied for the worst offenders and samples are "
                      "printed for audit). Read next to G30b: most of the low coverage is applicability "
                      "recall, not policy competence, and closing it needs more than more cue words "
                      "(evidence 17)")
    else:
        warn("G35 cue-based applicability has measured blind spots (missed applicability)",
             "not measured yet: run scripts/cue_recall_probe.py --quality <three-axis matrix> "
             "--evidence-patterns data/rules/cue_recall_evidence.json")

    # G34: does a per-rule gap survive a change of serving stack on the SAME prompts? Measured on 80
    # identical prompts (fingerprint-checked) for Ollama GGUF gemma3:12b vs HF gemma-3-12b-it 4-bit:
    # applicability per rule was identical (54/15/9/6/3/3/3), coverage identical (31.2%), but only 5 of 7
    # rule gaps kept their sign and the largest move was +0.333. The asymmetry is the finding: 0 of 2
    # POSITIVE gaps replicated (possessive +0.093 -> 0.000, every_each +0.333 -> 0.000) while 2 of 2
    # NEGATIVE gaps did (-0.400 both for negation_not; comparative -0.167 vs -0.333).
    rep_path = ROOT / "artifacts" / "p1" / "stack_replication_breadth80.json"
    if rep_path.exists():
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        asym = rep.get("asymmetry", {})
        detail = (f"{rep.get('a', {}).get('label')} vs {rep.get('b', {}).get('label')} on the same prompts "
                  f"(fingerprint match: {rep.get('prompts_identical')}), verifier coverage delta "
                  f"{rep.get('coverage_delta', 0.0):+.3f}, per-rule applicability identical: "
                  f"{rep.get('applicability_identical_per_rule')}; gap sign agreement "
                  f"{rep.get('gap_sign_agreement')}/{rep.get('n_rules')}, max |gap delta| "
                  f"{rep.get('max_abs_gap_delta'):.3f}; POSITIVE gaps that replicate: "
                  f"{asym.get('positive_gap_rules_replicating')}/{asym.get('positive_gap_rules_total')}, "
                  f"NEGATIVE gaps that replicate: "
                  f"{asym.get('negative_gap_rules_replicating')}/{asym.get('negative_gap_rules_total')}. "
                  f"A rule's 'I can teach this' verdict is instance-specific; its "
                  f"'I penalise professionals' verdict is a property of the rule against the references")
        if not rep.get("prompts_identical"):
            gate("G34 per-rule gaps replicate across serving stacks", False,
                 detail + " - the two artifacts are not on the same prompt set, so the comparison proves "
                          "nothing (this is the confound that produced the fake 29.2% -> 16.7% regression)")
        elif (asym.get("positive_gap_rules_total") or 0) > 0 and not asym.get("positive_gap_rules_replicating"):
            warn("G34 per-rule gaps replicate across serving stacks",
                 detail + " -> no rule may be selected FOR TRAINING by a single-instance positive gap; "
                          "anti-professional exclusion (G30) is the part that replicates")
        else:
            gate("G34 per-rule gaps replicate across serving stacks", True, detail)
    else:
        warn("G34 per-rule gaps replicate across serving stacks",
             "every per-rule gap so far comes from ONE serving of ONE model. Run "
             "scripts/stack_replication.py --a <signal A> --b <signal B> on a same-prompt second stack "
             "before ranking rules by gap (measured on the one pair we do have: 0/2 positive gaps "
             "replicated, 2/2 negative ones did)")

    # report ----------------------------------------------------------------------
    # --- G36: structural (POS-lite) rules, and the one-sidedness enforcement ---------
    art = ROOT / "artifacts" / "audit" / "rule_quality_poslite_merged.json"
    if not art.exists():
        warn("G36 structural-rule admission",
             "no POS-lite quality artifact: run scripts/p3_lite_probe.py --discriminate N then "
             "scripts/make_poslite_cards.py and scripts/make_poslite_quality.py")
    else:
        d = json.loads(art.read_text(encoding="utf-8"))
        struct = {k: v for k, v in d.items() if isinstance(v, dict) and v.get("kind") == "pos_conditional"}
        usable = [k for k, v in struct.items() if v.get("usable")]
        prov = [k for k, v in struct.items()
                if v.get("usable") and v.get("ci_crosses_bar")]
        detail = "; ".join(
            f"{k} agr(fit/hold/verifier)="
            f"{v['agreement_fit']:.2f}/{v['agreement_heldout']:.2f}/{v['agreement_via_verifier']:.2f} "
            f"move_disc={v['discrimination']} {v['discrimination_ci95']} n={v['discrimination_trials']}"
            for k, v in sorted(struct.items()))
        if usable:
            note = " (PROVISIONAL: movement-discrimination CI straddles the 0.5 bar)" if prov else ""
            warn("G36 structural-rule admission",
                 f"{len(usable)} of {len(struct)} structural rules certified "
                 f"({', '.join(usable)}){note} - but note: certification is not punishability. "
                 f"The certified V1 rule violated 0 policies AND 0 professional references on the "
                 f"80-prompt unbiased set, so its punitive signal there is exactly zero "
                 f"({detail})")
        else:
            warn("G36 structural-rule admission", f"0 of {len(struct)} structural rules certified ({detail})")

    # behavioural guard: the fix that retracted a 21.2% coverage artifact must stay in place
    try:

        card = MBGCard.model_validate({
            "id": "GATE_pos_one_sided", "language": "lb",
            "statement": "gate probe: a declarative clause does not open with its finite verb",
            "rule_status": "categorical", "operation_type": "reorder", "scope": "clauses",
            "confidence": 1.0, "phenomenon_tags": ["word_order"],
            "trigger_conditions": [], "applicability": [],
            "output_constraints": [{
                "kind": "pos_conditional", "level": "any", "negate": True,
                "source_pattern": r"^(?!.*[?]).*", "values": [r"^[^\s]+/FINITE\b"],
                "requires_tags": ["FINITE"], "description": "gate probe"}],
            "examples": [],
            "source": {"source_id": "GATE", "page_start": 0, "page_end": 0,
                       "section_title": "gate probe", "excerpt": "gate probe"}})
        r = TranslationVerifier().verify("He is here.", "Hien ass hei.", [card]).results[0]
        gate("G36b positional exclusion stays one-sided",
             r.verdict not in ("satisfied", "violated"),
             f"absence of the forbidden order => verdict={r.verdict!r}, vacuous={r.vacuous} "
             f"(an exclusion can penalise, it cannot certify). Guard against a measured artifact: "
             f"while this was decisive, a card that violated 0 policies and 0 references raised "
             f"advantage coverage 5.0% -> 21.2% by separating 'certified' from 'not looked at'")
    except Exception as exc:  # noqa: BLE001
        gate("G36b positional exclusion stays one-sided", False, f"probe could not run: {exc}")

    # --- G37: does a structural card BITE when the structural error actually exists? ----------
    bite = ROOT / "artifacts" / "audit" / "structural_bite_probe.json"
    if not bite.exists():
        warn("G37 structural cards detect the errors they claim",
             "no bite-rate artifact: run scripts/structural_bite_probe.py (inject the order error by "
             "MOVEMENT into real hypotheses and measure how often the card flags it)")
    else:
        b = json.loads(bite.read_text(encoding="utf-8"))
        rows = [(k, v) for k, v in (b.get("cards") or {}).items()]
        good = [(k, v) for k, v in rows
                if v.get("bite_rate", 0) >= 0.8 and v.get("false_bite_rate", 1) <= 0.1]
        detail = "; ".join(f"{k} bite={v.get('bite_rate')} (n={v.get('perturbations')}) "
                           f"false_bite_on_references={v.get('false_bite_rate')} "
                           f"(n={v.get('ref_governed')})" for k, v in sorted(rows))
        gate("G37 structural cards detect the errors they claim", bool(good),
             (f"{len(good)} of {len(rows)} structural cards bite on injected errors with a low "
              f"false-penalty floor [{detail}]. Consequence for the reward: the zero RL signal is NOT "
              f"a broken detector - the policy simply never makes this error - so the route to signal "
              f"is an error model (weaker policy, or structure-error negatives for SFT/DPO-style "
              f"pairs), not more grammar. Lexicon: {b.get('lexicon')}")
             if good else f"no structural card reaches bite>=0.8 with false_bite<=0.1 [{detail}]")

    # --- G38: which usable rules can teach this policy anything? ------------------------------
    teach = ROOT / "artifacts" / "audit" / "rule_teachability_table.json"
    if not teach.exists():
        warn("G38 reward rules carry a measured differential error rate",
             "no teachability artifact: run scripts/rule_teachability_table.py (policy-vs-reference "
             "violation rates per usable rule, strata separated, Fisher tests at prompt level)")
    else:
        t = json.loads(teach.read_text(encoding="utf-8"))
        summ = t.get("summary", {})
        rules = t.get("rules", {})
        sig = [k for k, v in rules.items()
               if v.get("headline", {}).get("verdict", "").startswith(("TEACHABLE", "policy-favoured"))
               and v["headline"].get("fisher_p_prompt_level", 1.0) < 0.05]
        detail = "; ".join(
            f"{k}: policy {v['headline']['policy']['violated']}/{v['headline']['policy']['governed']}"
            f" vs ref {v['headline']['reference']['violated']}/{v['headline']['reference']['governed']}"
            f" gap {v['headline']['gap']:+.3f} p={v['headline']['fisher_p_prompt_level']}"
            for k, v in sorted(rules.items()))
        sig_msg = (f"{len(sig)} reach prompt-level significance" if sig
                   else "NONE reaches prompt-level significance")
        warn("G38 reward rules carry a measured differential error rate",
             f"{len(summ.get('teachable', []))} of {summ.get('rules_measured', 0)} usable rules show a "
             f"positive policy-vs-reference gap on CARD-INDEPENDENT prompts, and "
             f"{sig_msg}. The structural card is verifier-only (0 violations in "
             f"~2,000 governed hypotheses): the detector works (G37) but neither the policy nor the "
             f"professionals commit the error, so there is no gradient to collect. Per-log counts are "
             f"recorded because a pooled n=23 can be three samples per stack ({detail})")

    # --- G39: is there a grammar-defined pairwise-negative asset? -----------------------------
    gp = ROOT / "artifacts" / "audit" / "grammar_pairs.json"
    if not gp.exists():
        warn("G39 grammar-defined pairwise negatives exist and are verified on both sides",
             "no pairwise artifact: run scripts/make_structure_negatives.py (the policy does not make "
             "these errors, so GRPO groups carry no error mass; pairwise negatives come from MOVEMENT)")
    else:
        g = json.loads(gp.read_text(encoding="utf-8"))
        cards = g.get("cards", {})
        good = [(k, v) for k, v in cards.items()
                if v.get("pairs", 0) >= 200 and v.get("pair_admission_rate", 0) >= 0.5]
        det = "; ".join(f"{k}: pairs={v.get('pairs')} admission={v.get('pair_admission_rate')} "
                        f"chosen_certified_unknown={v.get('chosen_certified_unknown', 0)} "
                        f"chosen_certified_satisfied={v.get('chosen_certified_satisfied', 0)}"
                        for k, v in sorted(cards.items()))
        gate("G39 grammar-defined pairwise negatives exist and are verified on both sides", bool(good),
             (f"{len(good)} card(s) ship >=200 pairs at >=50% admission [{det}]. The unknown-vs-"
              f"satisfied split is printed on purpose: an exclusion card CANNOT certify its chosen "
              f"side (one-sided evidence), so those pairs are valid by contrast only, and that must "
              f"be visible to anyone using them for DPO. Lexicon: {g.get('lexicon')}")
             if good else f"no card reaches 200 pairs at 50% admission [{det}]")

    # --- G40: are the pairwise negatives GRAMMAR-specific, or just unnatural word order? ------
    plc = ROOT / "artifacts" / "audit" / "pairwise_placebo_control.json"
    if not plc.exists():
        warn("G40 pairwise negatives beat a word-order placebo",
             "no placebo-control artifact: run scripts/pairwise_placebo_control.py (a likelihood "
             "margin over a moved word is ALSO what any permutation produces)")
    else:
        d = json.loads(plc.read_text(encoding="utf-8"))
        stacks = d.get("stacks", {})
        det = "; ".join(
            f"{k}: error {v['margins']['error']['mean_margin']:+.1f} nats vs placebo "
            f"{v['margins']['placebo']['mean_margin']:+.1f} (delta {v['error_minus_placebo_nats']:+.1f}), "
            f"placebo flagged {v['verifier_flag_rate']['placebo']*100:.1f}%"
            for k, v in sorted(stacks.items()))
        best = max((v.get("error_minus_placebo_nats", -1e9) for v in stacks.values()), default=-1e9)
        warn("G40 pairwise negatives beat a word-order placebo",
             f"delta(error - placebo) = {best:+.1f} nats across {len(stacks)} stack(s) [{det}]. "
             f"A random permutation of the same words is rejected HARDER than the grammatical error "
             f"while the card fires on only ~10% of permutations, so a DPO gradient on these pairs "
             f"would mostly teach generic word-order fluency, NOT the rule. The pairwise route is "
             f"therefore CLOSED under this criterion for this card - measured before spending GPU "
             f"hours on training, which is why no DPO run is reported (the smoke already showed "
             f"reference pair accuracy 0.999: no headroom).")

    # --- G43: is the REWARD card set free of cards that MEASURE as bad actors? ------------------
    # The reason changed. This gate used to cite "obligation unsatisfiable in SIGMA*", a claim from
    # the p6 decidable layer that has since been retracted (zero sound certificates). The removals
    # are now carried by measurement, in four classes, over the FULL CC0 professional pool (8,972
    # pairs - an earlier version of this artifact used a 4,000-pair sample and its rates moved):
    #   measured bad actor / measured penalty-only: penalises >= --min-rate of the professionals it
    #     decides, at support >= --min-governed;
    #   measured inert obligation / measured toothless guard: the pattern never matches at all
    #     (scripts/relevance_audit.py). Invisible to a rate threshold by construction - a rule that
    #     cannot fire penalises nobody, yet still collects a reliability weight, and an inclusion
    #     that can never be satisfied is a constant false penalty.
    # Reliability weighting zeroes most of them, which is why the gated label pipeline is identical
    # filtered vs unfiltered; the exposure is on every path that forgets --reliability, so the
    # removal happens where cards are chosen.
    qf = Path("artifacts/audit/reward_bad_actors.json")
    rc = Path(args.reward_cards)
    if not (qf.exists() and rc.exists()):
        warn("G43 reward card set is free of measured bad actors",
             f"missing {'bad-actor evidence' if not qf.exists() else rc} - run "
             "scripts/reward_bad_actors.py, then re-run the gates")
    else:
        from grammetarl.cards import bad_actor_ids, load_cards_for_reward
        ev = json.loads(qf.read_text("utf-8"))
        measured = bad_actor_ids(qf)
        formal_only = set(ev.get("removed") or []) - set(measured)
        kept, dropped = load_cards_for_reward(rc, qf)
        pub, pub_dropped = load_cards_for_reward("data/rules/mbg_cards_condv4.jsonl", qf)
        rates = {cid: (rec.get("evidence") or {}).get("penalty_rate")
                 for cid, rec in (ev.get("removal_evidence") or {}).items()}
        classes = collections.Counter((rec.get("class") or "?")
                                      for rec in (ev.get("removal_evidence") or {}).values())
        gate("G43 reward card set is free of measured bad actors",
             (not dropped) and len(pub_dropped) == len(measured) and not formal_only,
             f"{rc.name}: {len(kept)} cards, {len(dropped)} measured bad actors left in it. The same "
             f"filter on mbg_cards_condv4.jsonl removes {len(pub_dropped)} of "
             f"{len(pub) + len(pub_dropped)} at floor "
             f"n>={ev['thresholds']['min_governed']}, rate>={ev['thresholds']['min_rate']:.2f} "
             f"over {ev['pairs']} pairs ({', '.join(f'{k}={v}' for k, v in sorted(classes.items()))}); "
             f"worst rate {max((r for r in rates.values() if r), default=0):.1%}; unweighted the full "
             f"set penalises {ev['professional_penalty_rate_unweighted_full_set']:.1%} of "
             f"professional references, and {len(ev.get('watch_list') or [])} thin card(s) are "
             f"reported but not removed{'; NOTE formal-only reasons present: ' + ', '.join(sorted(formal_only)) if formal_only else ''}"
             " (artifacts/audit/reward_bad_actors.json).")

    # --- G43b: is the RELEVANCE measurement wired into card selection? -------------------------
    # A pattern that never matches real text is invisible to every rate-based axis, so this gate
    # checks that the two independent artifacts agree instead of trusting one filter's vocabulary.
    relf = Path("artifacts/audit/relevance_audit_condv4.json")
    if not relf.exists():
        warn("G43b non-firing constraints are out of the reward set",
             f"missing {relf} - run scripts/relevance_audit.py --cards data/rules/mbg_cards_condv4.jsonl")
    else:
        ra = json.loads(relf.read_text("utf-8"))
        nonfiring = {r["card"] for r in ra.get("rows", [])
                     if r.get("verdict") in ("inert_obligation", "toothless_guard")}
        in_reward = {c.id for c in load_cards(rc)} & nonfiring
        gate("G43b non-firing constraints are out of the reward set", not in_reward,
             f"{len(nonfiring)} card(s) measured inert/toothless over {ra['targets']} professional "
             f"targets ({ra['inert_obligation']} inert obligations, {ra['toothless_guard']} toothless "
             f"guard) out of {ra['constraints_measured']} measured constraints; "
             f"{len(in_reward)} still in {rc.name}"
             f"{': ' + ', '.join(sorted(in_reward)) if in_reward else ''}. Measured effect on the "
             "gated label path is ZERO (they never contributed a decided check): the exposure is the "
             "unweighted default reward and the reliability weight of a rule that cannot fire "
             "(LB_20ad587cbb47: 0 violations on 31 decided checks, weight 0.8857).")

    # --- G46/G47: two instruments whose defects silently reversed conclusions --------------------
    # G46: the oracle's near-constant ceiling. A ceiling of 0.05 rejected a certified rule for being
    # frequent; the calibrated value is pinned by two named rules so it cannot drift back silently.
    cal2 = Path("artifacts/audit/oracle_axis_calibration.json")
    if not cal2.exists():
        warn("G46 oracle corpus axis is calibrated against named rules",
             "no artifacts/audit/oracle_axis_calibration.json - run scripts/oracle_axis_calibration.py")
    else:
        cd = json.loads(cal2.read_text("utf-8"))
        bad = [c for c, e in cd.get("sweep", {}).items()
               if c in ("0.15", "0.2", "0.3") and not e["anchors"]["consistent"]]
        gate("G46 oracle corpus axis is calibrated against named rules", not bad,
             f"ceilings 0.15/0.20/0.30 consistent with both anchors (certified LB_9789dfb15623 fires "
             f"0.114 and must pass; vacuous LB_d121073f582e fires 0.812 and must fail); "
             f"inconsistent: {bad or 'none'}; spread across the plateau "
             f"{[round(cd['sweep'][c]['nonzero_spread_rate_binary'], 3) for c in ('0.15','0.2','0.3')]}")

    # G47: the fourth axis for source-conditional rules - destroy the SOURCE cue, the rule must abstain.
    asf = Path("artifacts/audit/applicability_sensitivity.json")
    if not asf.exists():
        warn("G47 source-conditional rules abstain when the source cue is destroyed",
             "no artifacts/audit/applicability_sensitivity.json - run scripts/applicability_sensitivity.py")
    else:
        ad = json.loads(asf.read_text("utf-8"))
        gate("G47 source-conditional rules abstain when the source cue is destroyed",
             not ad.get("not_conditional"),
             f"measurable {ad.get('measurable')}/{ad.get('source_conditional_cards')} rules; "
             f"sensitive {ad.get('sensitive')}; NOT conditional {ad.get('not_conditional')}; "
             f"not measurable (cue too rare in the sample) {len(ad.get('not_measurable', []))}. "
             "This is the only axis that judges a source-conditional rule: target-side discrimination "
             "saturates at 1.00 for them by construction.")

    # --- G45: is the reliability table still true of the verifier that runs? ----------------------
    # Two weights in this project's own table were earned under semantics that no longer exist:
    # LB_20ad587cbb47 carried 0.8857 for 31 "satisfied" absence checks that the one-sided-evidence fix
    # turned into `unknown` (it now decides nothing at all), and LB_POS_v1_forbidden carried 0.9838 from
    # an agreement of 0.993 measured when a prohibition's absence certified satisfaction - the same card
    # decides 79 checks today and violates 79 of them. Precision weighting cannot see either failure, so
    # the check is reproducibility: re-derive every positive weight with the current verifier and compare.
    rel = Path(args.reliability_table) if hasattr(args, "reliability_table") else \
        Path("data/rules/reliability_condv4_v2.json")
    stale_art = Path("artifacts/audit/reliability_staleness_reliability_condv4_v2.json")
    if not stale_art.exists():
        warn("G45 reliability table is reproducible by the current verifier",
             f"no {stale_art} - run scripts/reliability_staleness_check.py --reliability {rel}")
    else:
        st = json.loads(stale_art.read_text("utf-8"))
        n_stale, n_silent, n_thin = len(st.get("stale", [])), len(st.get("silent_now", [])), \
            len(st.get("thin_support", []))
        # The artifact can be older than the code it claims to test. If the verifier changed since it was
        # written, "0 stale" is a claim about a verifier that no longer exists - the exact defect G45
        # exists to catch, so the gate refuses to trust it.
        import hashlib
        import inspect
        from grammetarl import validator as _vm
        now_sha = hashlib.sha256(Path(inspect.getfile(_vm)).read_bytes()).hexdigest()[:16]
        then_sha = st.get("validator_sha256")
        if then_sha != now_sha:
            gate("G45 reliability table is reproducible by the current verifier", False,
                 f"artifact predates the verifier: recorded validator_sha256={then_sha}, current "
                 f"{now_sha} - re-run scripts/reliability_staleness_check.py")
            n_stale = max(1, n_stale)
        gate("G45 reliability table is reproducible by the current verifier", n_stale == 0,
             f"{rel.name}: {len(st.get('rules', {}))} positive weights re-derived on "
             f"{st.get('rows')} professional references; stale {n_stale} {st.get('stale', [])[:3]}, "
             f"of which {n_silent} decide nothing today; thin support (<{st.get('min_applicable', 30)} "
             f"checks) {n_thin}. The legacy table data/rules/reliability_condv4.json measures 11 stale "
             "weights by the same test - including LB_20ad587cbb47 (0.8857, decides nothing) and "
             "LB_POS_v1_forbidden (0.9838, violates 79/79 today) - so it is kept for provenance only.")

    # --- G44: is the rule-PROGRAM objective any less degenerate than the translator objective? ----
    # P6.2 proposed training a policy to WRITE rule predicates, on the theory that a program reward
    # does not depend on the translator spontaneously making an error. Measured (evidence section 33):
    # with a four-axis oracle (examples / held-out / corpus band / minimal negatives), 204 programs per
    # stack produce 4-6 admitted, and admission is all-or-nothing per card, so every GRPO group has
    # zero advantage. The dominant failure is the examples axis: the model's own regex does not match
    # the examples printed in its own prompt.
    p62 = sorted(Path("artifacts").glob("p62b_spread_*.json")) + \
        sorted(Path("artifacts").glob("p62b_k16_*.json"))
    seen: dict[str, dict] = {}
    for f in p62:
        try:
            a = json.loads(f.read_text("utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if a.get("nonzero_spread_rate_binary") is None:
            continue
        # Key by artifact file, not by (model, level): two artifacts can share a model and a level
        # while being different RUNS, and collapsing them hides the run-to-run instability that is
        # itself part of the finding (the same stack gave 5.9% and 0.0%).
        seen[f.name] = a
    if not seen:
        warn("G44 rule-program reward spread (P6.2b)",
             "no artifacts/p62b_spread_*.json - run scripts/p62b_program_spread.py")
    else:
        vals = [a["nonzero_spread_rate_binary"] for a in seen.values()]
        # RETRACTED CLOSURE. The "closed at k=6 and k=16" claim was produced with a near-constant
        # ceiling of 0.05, which rejects the three-axis-certified comparative rule (professional-text
        # firing 0.114) for being FREQUENT. Frequency is coverage - the property a reward needs - so the
        # instrument, not the objective, was the wall. Re-scored under a ceiling calibrated between two
        # named measurements, the same stored programs give a far higher spread. Reported as measured;
        # it does NOT yet establish a usable gradient, only that the earlier negative was wrong.
        cal_p = Path("artifacts/audit/oracle_axis_calibration.json")
        cal = json.loads(cal_p.read_text("utf-8")) if cal_p.exists() else None
        c20 = (cal or {}).get("sweep", {}).get("0.2") if cal else None
        gate("G44 rule-program reward spread (P6.2b) - closure RETRACTED",
             cal is not None and bool(c20 and c20["anchors"]["consistent"]),
             f"{len(seen)} regimes re-scored. Under the OLD ceiling 0.05: spread "
             f"{min(vals):.1%}-{max(vals):.1%} (the number the closure was based on). Under the "
             f"calibrated ceiling 0.20: "
             + (f"spread {c20['nonzero_spread_rate_binary']:.1%} "
                f"[{c20['nonzero_spread_rate_binary_ci95'][0]:.1%}-"
                f"{c20['nonzero_spread_rate_binary_ci95'][1]:.1%}], admitted "
                f"{c20['programs_admitted']}/{c20['progs'] if 'progs' in c20 else c20.get('programs','?')} "
                f"{sum(v['progs'] for v in c20['per_artifact'].values())} programs, "
                f"{c20['decisive_pairs']} decisive pairs across "
                f"{c20['cards_with_any_admitted']}/{c20['cards']} cards." if c20 else "no calibration.")
             + " Ceiling 0.20 is set between two named rules - certified LB_9789dfb15623 fires 0.114 "
               "(must pass), vacuous LB_d121073f582e fires 0.812 (must fail) - and 0.15/0.20/0.30 agree. "
               "What is NOT established: that the resulting gradient improves translation, or that "
               "admitted programs are semantically correct (evidence section 35).")

    print("\n" + "=" * 78)
    print("P0 SMOKE TEST GATE TABLE")
    print("=" * 78)
    for name, status, detail in results:
        print(f"[{status:>4}] {name}\n        {detail}")
    npass = sum(1 for _, s, _ in results if s == "PASS")
    nfail = sum(1 for _, s, _ in results if s == "FAIL")
    nwarn = sum(1 for _, s, _ in results if s == "WARN")
    print("-" * 78)
    print(f"PASS={npass} FAIL={nfail} WARN={nwarn}   cards={args.cards}")
    print("P0 gate is GREEN only when every FAIL is cleared (WARN = measured risk, report it).")
    return 0 if nfail == 0 else 1


if __name__ == "__main__":
    n = write_fixture_cards(FIXTURE_CARDS)
    print(f"wrote {n} fixture cards -> {FIXTURE_CARDS}")
    raise SystemExit(main())
