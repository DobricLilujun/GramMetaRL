"""Unit tests for the P0 extraction/verification fixes.

Run: /raid/yewei/.venvs/gm-lite/bin/python -m pytest tests -q
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from grammetarl import MBGCard, TranslationVerifier
from grammetarl.schema import RuleConstraint, RuleExample
from grammetarl.rewards.grammar_reward import grammar_reward_verdicts
from grammetarl.llm_extract import MBGExtractor, looks_like_prose
from grammetarl.training.run_eval import _chr_f

EXTRACTOR = MBGExtractor(endpoint="http://unused.invalid", model="unused")

SOURCE = {"source_id": "t", "page_start": 1, "page_end": 1}


def _normalize(obj: dict) -> dict:
    return EXTRACTOR._normalize_card_obj(dict(obj))


def _card(obj: dict) -> MBGCard:
    return MBGCard.model_validate(_normalize(obj))


def test_rich_prompt_fields_survive():
    card = _card({
        "id": "LB_T_1", "language": "lb", "scope": "main clause", "operation_type": "reorder",
        "statement": "The finite verb is in second position.",
        "rule_status": "categorical", "confidence": 0.9,
        "exceptions_and_variants": [{"type": "exception", "description": "verb-final in subordinate clauses"}],
        "source": SOURCE,
    })
    assert card.statement.startswith("The finite verb")
    assert card.rule_status == "categorical"
    assert card.confidence == 0.9
    assert card.exceptions_and_variants[0].description.startswith("verb-final")
    assert "second position" in card.as_index_text()


def test_scope_never_leaks_none_sentinel():
    card = _card({
        "id": "LB_T_2", "language": "lb", "operation_type": "agree",
        "scope": {"syntactic_domain": "noun phrase", "constituent_target": None,
                  "linear_domain": "null", "semantic_pragmatic_scope": None},
        "source": SOURCE,
    })
    assert card.scope == "noun phrase"
    assert "None" not in card.scope and "null" not in card.scope.lower()


def test_prose_in_regex_slot_is_downgraded_not_emitted():
    card = _card({
        "id": "LB_T_3", "language": "lb", "scope": "clause", "operation_type": "reorder",
        "output_constraints": [
            {"kind": "must_include_regex", "description": "finite verb appears in second position",
             "value": "finite verb appears in second position"},
            {"kind": "required_order", "description": "verb before subject in V1", "value": None},
            {"kind": "forbidden_form", "description": "no double negation",
             "value": r"\bnet\b.{0,40}\bnet\b"},
        ],
        "source": SOURCE,
    })
    kinds = [c.kind for c in card.output_constraints]
    assert kinds == ["llm_check", "llm_check", "must_exclude_regex"]
    assert looks_like_prose("finite verb appears in second position") is True
    assert looks_like_prose(r"\bnet\b.{0,40}\bnet\b") is False


def test_example_orientation_book_sentence_is_the_target():
    card = _card({
        "id": "LB_T_4", "language": "lb", "scope": "clause", "operation_type": "negate",
        "examples": [{"sentence": "Hie ass net gaangen.", "translation": "He did not go.",
                      "gloss": None, "grammaticality": "grammatical"}],
        "source": SOURCE,
    })
    ex = card.examples[0]
    assert ex.target_sentence == "Hie ass net gaangen."
    assert ex.source_sentence == "He did not go."


def test_example_without_translation_is_not_duplicated():
    card = _card({
        "id": "LB_T_5", "language": "lb", "scope": "word", "operation_type": "phonotactics",
        "examples": [{"sentence": "Strof [ʃtʀoːf]"}],
        "source": SOURCE,
    })
    ex = card.examples[0]
    assert ex.target_sentence == "Strof [ʃtʀoːf]"
    assert ex.source_sentence == ""
    assert card.operation_type == "phonotactics"


def test_example_copied_into_both_slots_is_not_a_pair():
    """Observed in real extraction: the model put the book sentence in sentence AND translation."""
    card = _card({
        "id": "LB_T_9", "language": "lb", "scope": "word", "operation_type": "phonotactics",
        "examples": [{"sentence": "Interieur [ˈɛ̃ːntɛʀjœːʀ]", "translation": "Interieur [ˈɛ̃ːntɛʀjœːʀ]"}],
        "source": SOURCE,
    })
    ex = card.examples[0]
    assert ex.target_sentence == "Interieur [ˈɛ̃ːntɛʀjœːʀ]"
    assert ex.source_sentence == ""  # not collapsed to fallback/reorder


def test_verifier_normalizes_punctuation_and_case():
    card = _card({
        "id": "LB_T_6", "language": "lb", "scope": "subordinate clause", "operation_type": "reorder",
        "output_constraints": [{"kind": "must_include_regex", "description": "verb final",
                                "value": r"\b(well|datt)\b.*\b(ass|gaangen)$"}],
        "source": SOURCE,
    })
    report = TranslationVerifier().verify(
        "He went because he was late.", "well hie gaangen ass.", [card])
    assert report.results[0].passed is True
    assert report.overall_passed is True


def _app_card(pattern, side="target", level="phrase"):
    """Card whose applicability predicate is admitted (fires on its own example target)."""
    return _card({
        "id": "LB_T_7", "language": "lb", "scope": "dative NP", "operation_type": "clitic",
        "trigger_conditions": ["a dative preposition is followed by the feminine article der"],
        "applicability": [{
            "source_text": "a dative preposition is followed by the feminine article der",
            "kind": "regex", "side": side, "pattern": pattern, "level": level, "accepted": True,
        }],
        "output_constraints": [{"kind": "must_exclude_regex", "description": "no zur+der",
                                "value": "zur der"}],
        "examples": [{"sentence": "On the gallery", "translation": "Op der Aeltere-Galerie"}],
        "source": SOURCE,
    })


def test_inapplicable_rule_cannot_change_the_reward():
    """The invariant that makes the grammar term usable in RL.

    Retrieval puts at least one executable card in front of the policy for ~98% of sentences and
    most of those rules do not govern the sentence. If an inapplicable rule contributes a term the
    reward is mostly noise (measured: 85.2% check failures on 48k real pairs).
    """
    from grammetarl.rewards.grammar_reward import grammar_reward_verdicts

    card = _app_card("op der")
    v = TranslationVerifier()
    applies = v.verify("On the gallery", "Op der Galerie ass.", [card])
    does_not = v.verify("He went to school", "Hie ass an d'Schoul gaangen.", [card])
    # Exclusions are ONE-SIDED evidence: they can penalize, but a clean sentence is not
    # certification. A never-firing exclusion contributes no verdict at all.
    assert applies.results[0].verdict == "unknown", applies.results[0].message
    assert does_not.results[0].verdict == "not_applicable"
    assert does_not.decided == 0
    base = grammar_reward_verdicts(applies.verdicts())
    with_noise = grammar_reward_verdicts(applies.verdicts() + does_not.verdicts())
    assert base == with_noise
    assert grammar_reward_verdicts(applies.verdicts()) == 0.0
    assert grammar_reward_verdicts(does_not.verdicts()) == 0.0


def test_exclusion_can_penalize_when_it_fires():
    """The other half of one-sided evidence: when the forbidden shape IS present, it must bite."""
    card = _app_card("op der")
    # needs both: the applicability trigger ("op der") and the forbidden shape ("zur der")
    rep = TranslationVerifier().verify("On the gallery", "Op der Galerie ass zur der Lamp.", [card])
    assert rep.results[0].verdict == "violated", rep.results[0].messages
    assert grammar_reward_verdicts(rep.verdicts()) < 0.0


def test_not_applicable_skips_constraint_evaluation():
    card = _app_card("op der")
    rep = TranslationVerifier().verify("He left.", "Hie ass fort.", [card])
    msgs = " ".join(rep.results[0].messages)
    assert "must_not_include_regex" not in msgs  # never evaluated for an inapplicable rule
    assert rep.results[0].verdict == "not_applicable"


def test_unknown_applicability_is_not_a_verdict():
    """Cards without admitted predicates abstain instead of guessing."""
    card = _card({
        "id": "LB_T_8", "language": "lb", "scope": "word", "operation_type": "inflect",
        "output_constraints": [{"kind": "must_include_regex", "description": "x",
                                "value": "bauen"}],
        "examples": [{"sentence": "I build", "translation": "ech bauen"}],
        "source": SOURCE,
    })
    rep = TranslationVerifier().verify("I build.", "ech bauen.", [card])
    assert rep.results[0].verdict == "unknown"
    assert rep.decided == 0


def test_chrf_is_bounded_and_discriminative():
    ref = "Hie ass an d'Schoul gaangen."
    assert abs(_chr_f(ref, ref) - 1.0) < 1e-9
    assert _chr_f("He went to school.", ref) < 0.5
    assert _chr_f("Hie ass an d'Schoul gaangen", ref) > _chr_f("He went to school.", ref)


def test_chat_text_sends_token_budget_and_falls_back_to_reasoning(monkeypatch):
    """Thinking servers (e.g. a local strata/llama.cpp Qwen build) return content=null while
    reasoning, and burn the whole context window when no max_tokens is sent."""
    import json

    from grammetarl import llm_http

    sent: list[dict] = []

    class FakeResp:
        def __init__(self, payload: dict) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._payload

    def fake_post(url, headers=None, data=None, timeout=None):  # noqa: ANN001, ARG001
        sent.append(json.loads(data))
        return FakeResp({
            "choices": [{"message": {"role": "assistant", "content": None,
                                      "reasoning_content": "[{\"id\": \"X\"}]"},
                         "finish_reason": "stop"}],
            "usage": {"completion_tokens": 3},
        })

    monkeypatch.setattr(llm_http.requests, "post", fake_post)
    text, meta = llm_http.chat_text("http://x/v1", "m", [{"role": "user", "content": "hi"}],
                                    max_tokens=4096, reasoning_effort="minimal")
    assert sent[0]["max_tokens"] == 4096
    assert sent[0]["reasoning_effort"] == "minimal"
    assert text.startswith("[{")
    assert meta["finish_reason"] == "stop"
    assert meta["usage"]["completion_tokens"] == 3


def test_chat_text_raises_an_actionable_error_when_both_fields_are_null(monkeypatch):
    from grammetarl import llm_http

    class FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"choices": [{"message": {"role": "assistant", "content": None},
                                 "finish_reason": "length"}],
                    "usage": {"completion_tokens": 512}}

    monkeypatch.setattr(llm_http.requests, "post",
                        lambda url, headers=None, data=None, timeout=None: FakeResp())
    try:
        llm_http.chat_text("http://x/v1", "m", [{"role": "user", "content": "hi"}], max_tokens=32)
        raise AssertionError("expected RuntimeError")
    except RuntimeError as exc:
        assert "max_tokens=32" in str(exc)


def test_extract_json_salvages_complete_cards_from_a_truncated_array():
    """A cut-off tail must not discard the cards that did complete."""
    extractor = MBGExtractor(endpoint="http://unused.invalid", model="unused")
    truncated = (
        '[{"id": "LB_A", "scope": "clause"}, '
        '{"id": "LB_B", "scope": "noun phrase"}, '
        '{"id": "LB_C", "scope": "unter'
    )
    parsed = extractor._extract_json(truncated)
    assert [p["id"] for p in parsed] == ["LB_A", "LB_B"]


def test_extract_json_handles_fenced_output():
    extractor = MBGExtractor(endpoint="http://unused.invalid", model="unused")
    parsed = extractor._extract_json('Here you go:\n```json\n[{"id": "LB_A"}]\n```')
    assert [p["id"] for p in parsed] == ["LB_A"]


def test_deferred_kinds_never_produce_a_reward_term():
    """"nominative = accusative" cannot be a containment check. It must abstain, not guess."""
    from grammetarl.schema import MBGCard, RuleConstraint, RuleExample

    card = MBGCard(
        id="LB_equiv",
        namespace="default",
        language="lb",
        scope="syntax",
        operation_type="inflect",
        source={"source_id": "test", "page_start": 1, "page_end": 1},
        statement="Nominative and accusative forms are identical for adjectives.",
        phenomenon_tags=["case"],
        trigger_conditions=[],
        output_constraints=[
            RuleConstraint(kind="equivalence", description="nom = acc", values=["nom", "acc"]),
            RuleConstraint(kind="optionality", description="particle may be omitted", values=["huesch"]),
        ],
        examples=[RuleExample(source_language="en", source_sentence="the big house",
                              target_language="lb", target_sentence="déi grouss Haus")],
    )
    report = TranslationVerifier(require_applicability=False).verify(
        "the big house", "déi grouss Haus", [card]
    )
    assert all(r.verdict == "unknown" for r in report.results), [r.verdict for r in report.results]
    assert report.decided == 0
    assert grammar_reward_verdicts(report.verdicts()) == 0.0


def test_disjunction_constraint_is_decidable():
    """A wrong allomorph set becomes a real disjunction over attested forms, and can pass."""
    from grammetarl.schema import MBGCard, RuleConstraint, RuleExample

    card = MBGCard(
        id="LB_disj",
        namespace="default",
        language="lb",
        scope="syntax",
        operation_type="inflect",
        source={"source_id": "test", "page_start": 1, "page_end": 1},
        statement="The neuter demonstrative appears as datt or dat.",
        phenomenon_tags=["demonstrative"],
        trigger_conditions=[],
        output_constraints=[
            RuleConstraint(kind="must_include_any_regex", description="datt or dat",
                           values=[r"\bdatt\b", r"\bdat\b"], level="token")
        ],
        examples=[RuleExample(source_language="en", source_sentence="that house",
                              target_language="lb", target_sentence="datt Haus")],
    )
    v = TranslationVerifier(require_applicability=False)
    ok = v.verify("that house", "dat Haus", [card])
    bad = v.verify("that house", "se Haus", [card])
    assert ok.results[0].verdict == "satisfied", ok.results[0].message
    assert bad.results[0].verdict == "violated", bad.results[0].message
    assert grammar_reward_verdicts(ok.verdicts()) > 0.0
    assert grammar_reward_verdicts(bad.verdicts()) < 0.0


def test_uniform_weights_reproduce_the_unweighted_reward():
    """The weighted form must be a strict generalization, not a different metric."""
    from grammetarl.rewards.grammar_reward import grammar_reward_verdicts, grammar_reward_weighted

    vs = ["satisfied", "violated", "unknown", "satisfied", "not_applicable"]
    assert grammar_reward_weighted(vs, [1.0] * len(vs)) == grammar_reward_verdicts(vs)
    assert grammar_reward_weighted(vs, [0.3] * len(vs)) == pytest.approx(grammar_reward_verdicts(vs))
    try:
        grammar_reward_weighted(vs, [1.0])
        raise AssertionError("misaligned weights must raise")
    except ValueError:
        pass


def test_unreliable_rules_cannot_move_the_reward():
    """An unmeasured or coin-flip rule has weight 0: it can neither help nor hurt.

    This is the soft version of the triage decision: instead of deleting a rule that contradicts
    professional human translations half the time, the reward stops believing it.
    """
    from grammetarl.rewards.grammar_reward import grammar_reward_weighted
    from grammetarl.rewards.reliability import ReliabilityTable

    table = ReliabilityTable(
        {
            "GOOD": {"applicable": 29, "satisfied": 29, "violated": 0},     # measured, reliable
            "COINFLIP": {"applicable": 40, "satisfied": 20, "violated": 20},  # no signal
            # UNMEASURED absent on purpose
        }
    )
    assert table.weight("GOOD") > 0.5
    assert table.weight("COINFLIP") == 0.0
    assert table.weight("UNMEASURED") == 0.0

    clean = grammar_reward_weighted(["satisfied", "satisfied"], table.weights(["GOOD", "COINFLIP"]))
    with_noise = grammar_reward_weighted(
        ["satisfied", "satisfied", "violated", "violated"],
        table.weights(["GOOD", "COINFLIP", "COINFLIP", "UNMEASURED"]),
    )
    assert clean == with_noise == 1.0


def test_reliability_shrinks_with_little_evidence():
    """2/2 observations must not certify a rule; the weight has to be earned."""
    from grammetarl.rewards.reliability import ReliabilityTable

    table = ReliabilityTable(
        {"SMALL": {"applicable": 2, "satisfied": 2}, "BIG": {"applicable": 60, "satisfied": 60}}
    )
    assert table.weight("SMALL") < 0.5
    assert table.weight("BIG") > 0.85


def _conditional_card() -> MBGCard:
    return MBGCard(
        id="LB_cond",
        namespace="default",
        language="lb",
        scope="adjective phrase",
        operation_type="inflect",
        statement="English comparatives require the analytic comparative with mees.",
        phenomenon_tags=["comparison"],
        trigger_conditions=["Forming the comparative degree"],
        source={"source_id": "test", "page_start": 1, "page_end": 1},
        output_constraints=[RuleConstraint(
            kind="source_conditional",
            description="en comparative => mees + adjective",
            source_pattern=r"\bmore [a-z]+\b",
            values=[r"\bméi\s+[a-z]+\b"],
            level="phrase",
        )],
        examples=[RuleExample(source_language="en", source_sentence="more expensive",
                              target_language="lb", target_sentence="méi deier")],
    )


def test_source_conditional_abstains_when_the_source_lacks_the_condition():
    """No source trigger => the rule does not govern the pair => no verdict, no reward term."""
    card = _conditional_card()
    rep = TranslationVerifier(require_applicability=False).verify(
        "the price is high", "d'Präis ass héich", [card]
    )
    assert rep.results[0].verdict == "unknown", rep.results[0].messages
    assert rep.decided == 0
    assert grammar_reward_verdicts(rep.verdicts()) == 0.0


def test_source_conditional_decides_both_ways_when_the_source_has_the_condition():
    card = _conditional_card()
    v = TranslationVerifier(require_applicability=False)
    ok = v.verify("more expensive", "méi deier", [card])
    bad = v.verify("more expensive", "deier", [card])
    assert ok.results[0].verdict == "satisfied", ok.results[0].messages
    assert bad.results[0].verdict == "violated", bad.results[0].messages
    assert grammar_reward_verdicts(ok.verdicts()) > 0.0
    assert grammar_reward_verdicts(bad.verdicts()) < 0.0


def test_source_conditional_is_not_a_target_only_check():
    """The condition lives on the source, so the check cannot equal its own applicability test."""
    card = _conditional_card()
    src_pat = card.output_constraints[0].source_pattern
    tgt_pats = card.output_constraints[0].values
    assert src_pat not in tgt_pats
    rep = TranslationVerifier(require_applicability=False).verify(
        "expensive", "méi deier", [card]  # target has the form, source has no comparative
    )
    assert rep.results[0].verdict == "unknown"


def test_negated_source_conditional_prohibits_a_position():
    card = MBGCard(
        id="LB_neg", namespace="default", language="lb", scope="sentence",
        operation_type="reorder",
        statement="een may not open the sentence.",
        phenomenon_tags=["word order"], trigger_conditions=["Sentence begins with One"],
        source={"source_id": "test", "page_start": 1, "page_end": 1},
        output_constraints=[RuleConstraint(
            kind="source_conditional", negate=True,
            description="English-initial One => target must not start with een",
            source_pattern=r"^\s*(one|someone)\b", values=[r"^\s*een\b"], level="phrase",
        )],
        examples=[],
    )
    v = TranslationVerifier(require_applicability=False)
    bad = v.verify("One cannot park here.", "Een kann hei net parken", [card])
    ok = v.verify("One cannot park here.", "Dat ee kann hei net parken", [card])
    assert bad.results[0].verdict == "violated", bad.results[0].messages
    assert ok.results[0].verdict == "satisfied", ok.results[0].messages
    # pipeline mode (applicability required): source condition absent => the rule does not govern
    vp = TranslationVerifier(require_applicability=True)
    off = vp.verify("Many people cannot park here.", "Vill Leit kënnen hei net parken", [card])
    assert off.decided == 0 and off.results[0].verdict == "not_applicable", off.results[0].messages
    # even when the caller skips applicability, an ungoverned constraint contributes no decision
    assert v.verify("Many people cannot park here.", "Vill Leit kënnen hei net parken",
                    [card]).decided == 0


def test_multi_instance_rule_needs_every_instance_broken():
    """405 of 1,968 possessive pairs carry 2+ possessors: breaking one legitimately leaves the check
    satisfied, so single-token corruption under-measures discrimination for per-occurrence rules."""
    from scripts.verifier_discrimination import corrupt_all, corrupt_token, inject_forbidden

    v = TranslationVerifier()
    pats = [r"\bmäi\w*\b", r"\bhir\w*\b"]
    one = "mäi Buch"
    two = "mäi Buch an hir Schoul"
    assert corrupt_all(v, one, pats, 1)[0] is None          # 1 instance: not this function's job
    bad_two, how = corrupt_all(v, two, pats, 1)
    assert bad_two is not None, how
    for pat in pats:
        assert not re.search(pat, bad_two, re.I), bad_two
    assert corrupt_token(v, two, pats, 1)[0] is not None    # single-token still available for 1-off rules


def test_positional_prohibition_is_discriminated_by_injection():
    from scripts.verifier_discrimination import inject_forbidden

    v = TranslationVerifier()
    out, how = inject_forbidden(v, "Dat ass hei net erlaabt", [r"^\s*een\b"], 0)
    assert out is not None and out.lower().startswith("een"), (out, how)
    mid, _ = inject_forbidden(v, "Dat ass hei net erlaabt", [r"\been\b"], 3)
    assert mid is not None and "een" in mid.split()


def test_source_conditional_cards_need_no_target_predicate():
    """A source-derived condition decides applicability, so no target-side predicate is required."""
    from grammetarl.validator import has_source_conditional

    assert not has_source_conditional(_conditional_card_plain())
    assert has_source_conditional(_conditional_card())
    # a source_conditional with no condition cannot decide anything -> not source-derived
    bare = _conditional_card()
    bare.output_constraints[0].source_pattern = None
    assert not has_source_conditional(bare)


def _conditional_card_plain() -> MBGCard:
    c = _conditional_card()
    c.output_constraints = [RuleConstraint(
        kind="must_include_any_regex", description="comparative suffix",
        values=[r"\b\w+er\b"], level="token")]
    return c


def test_main_verify_subcommand_emits_json():
    """`main.py verify` printed `report.__dict__`, but VerificationReport/RuleCheckResult are
    @dataclass(slots=True) and have no __dict__, so the subcommand died with AttributeError.
    Guard the CLI path end-to-end, not just asdict()."""
    import json
    import subprocess
    import sys

    repo = Path(__file__).resolve().parents[1]
    cards = repo / "data" / "rules" / "mbg_cards_condonly.jsonl"
    proc = subprocess.run(
        [sys.executable, "main.py", "verify",
         "--cards", str(cards),
         "--sentence", "Our children are taller than their parents.",
         "--translation", "Eis Kanner si méi grouss wéi hir Elteren.",
         "--rule-ids", "LB_9789dfb15623,LB_946a24dd25d6"],
        cwd=repo, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr[-500:]
    report = json.loads(proc.stdout[proc.stdout.index("{"):])
    assert report["decided"] == 2 and report["overall_passed"] is True
    assert [r["verdict"] for r in report["results"]] == ["satisfied", "satisfied"]
    # the report must stay weight-alignable: rule_ids and verdicts in the same order
    assert [r["rule_id"] for r in report["results"]] == ["LB_9789dfb15623", "LB_946a24dd25d6"]


# --------------------------------------------------------------------------- measured signal protocol

def test_wilson_interval_brackets_the_rate_and_shrinks_with_n():
    """The smoke prints a rate; at 24 groups the point estimate alone was over-read as a
    29% -> 17% regression. The interval has to be part of the artifact."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from p1_reward_smoke import _wilson

    lo7, hi7 = _wilson(7, 24)
    assert lo7 <= 7 / 24 <= hi7
    assert hi7 - lo7 > 0.15          # n=24 is a wide interval; that is the point of reporting it
    lo70, hi70 = _wilson(70, 240)    # same rate, 10x the groups
    assert hi70 - lo70 < (hi7 - lo7) / 2
    assert _wilson(0, 0) == [0.0, 0.0]


def test_rule_quality_reader_accepts_rule_keyed_artifact(tmp_path):
    """scripts/rule_quality_matrix.py writes a dict keyed by rule id; a reader that assumes a
    {'rules': [...]} shape silently selects zero rules, which looks like a passing empty smoke."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from p1_signal_by_rule import usable_ids

    keyed = tmp_path / "keyed.json"
    keyed.write_text(__import__("json").dumps({
        "LB_A": {"usable": True, "agreement": 0.9},
        "LB_B": {"usable": False, "agreement": 0.3},
    }), encoding="utf-8")
    assert usable_ids(keyed) == {"LB_A"}

    legacy = tmp_path / "legacy.json"
    legacy.write_text(__import__("json").dumps(
        {"rules": [{"rule_id": "LB_C", "usable": True}, {"rule_id": "LB_D", "usable": False}]}),
        encoding="utf-8")
    assert usable_ids(legacy) == {"LB_C"}


def _load_p1_signal_module():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "p1_signal_by_rule.py"
    spec = importlib.util.spec_from_file_location("p1_signal_by_rule", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_similarity_proxy_is_bounded_and_discriminative():
    """Gradient alignment compares rollouts by lexical overlap with the professional reference.

    If that proxy were degenerate (always 0, or blind to an accent/apostrophe difference), the whole
    concordance measurement - and gate G31 - would be meaningless.
    """
    mod = _load_p1_signal_module()
    near = mod._token_f1("d Fabréck ass grouss", "d Fabréck ass ganz grouss")
    far = mod._token_f1("ganz anescht Wuert hei", "de Fabréck grouss")
    assert 0.5 < near <= 1.0
    assert far == 0.0
    assert mod._token_f1("", "de Fabréck") == 0.0


def test_stratified_signal_artifacts_record_the_exclusion_tradeoff():
    """The measured reason spread is not the objective: dropping the three anti-professional rules
    lowers coverage on identical hypotheses, and both runs must carry the alignment block."""
    root = Path(__file__).resolve().parents[1]
    all8 = root / "artifacts/p1/signal_condv3_stratified.json"
    pos5 = root / "artifacts/p1/signal_condv3_strat_pos5.json"
    if not (all8.exists() and pos5.exists()):
        pytest.skip("stratified signal artifacts not built in this checkout")
    import json

    a, b = json.loads(all8.read_text()), json.loads(pos5.read_text())
    assert len(a["rules_scored"]) > len(b["rules_scored"])
    assert a["groups"] == b["groups"]
    # subset of rules cannot manufacture spread on the same hypotheses
    assert b["groups_nonzero_spread"] <= a["groups_nonzero_spread"]
    for d in (a, b):
        al = d["alignment"]
        dec = al["concordant"] + al["discordant"]
        lo, hi = al["concordant_rate_ci95"]
        assert lo <= al["concordant_rate"] <= hi
        if dec:
            assert abs(al["concordant_rate"] - al["concordant"] / dec) < 1e-3


# --------------------------------------------------------------------- spread/alignment validity

def test_spread_is_reported_as_undefined_not_zero_below_two_rollouts():
    """A group of one rollout has spread 0 BY CONSTRUCTION. A 140-prompt corpus built for error mining
    (--rollouts 1) was briefly quoted as "advantage coverage 0.0% on unbiased prompts", which was
    arithmetic dressed as a measurement. The smoke must null the metric instead of printing 0.0."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from p1_reward_smoke import _spread_undefined

    assert "by construction" in _spread_undefined(1)
    assert _spread_undefined(2) == "" and _spread_undefined(3) == ""


def test_signal_script_refuses_a_one_rollout_log(tmp_path):
    """Same trap on the offline re-scoring side: p1_signal_by_rule must hard-stop rather than print
    spread 0%, alignment 0 decisive pairs and a confident-looking table."""
    import json
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    log = tmp_path / "one.jsonl"
    rows = [{"prompt_id": f"p{i}", "rollout": 0, "src": "Our son is taller.",
             "hyp": "Eise Jong ass méi grouss.", "tgt_ref": "Eise Jong ass méi grouss wéi säi Papp.",
             "verdicts": ["satisfied"], "rule_ids": ["LB_946a24dd25d6"], "r_grammar": 1.0}
            for i in range(3)]
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "scripts/p1_signal_by_rule.py", "--rollout-log", str(log),
         "--rule-ids", "LB_946a24dd25d6", "--out", str(tmp_path / "sig.json")],
        cwd=root, capture_output=True, text=True)
    assert proc.returncode != 0
    assert "one hypothesis per prompt" in (proc.stdout + proc.stderr)
    assert not (tmp_path / "sig.json").exists()


def test_binomial_null_flags_an_unmeasurable_alignment():
    """2 concordant vs 8 discordant at n=10 is p=0.11 against the 0.5 null: NOT proof that the reward
    points the wrong way. Every concordance number must travel with this p-value."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from screen_concordance import _binom_two_sided_p

    assert abs(_binom_two_sided_p(5, 10) - 1.0) < 1e-9          # exactly the null
    assert 0.05 < _binom_two_sided_p(2, 10) < 0.20              # the measured stratified case
    assert _binom_two_sided_p(0, 10) < 0.01                     # extreme is significant
    assert _binom_two_sided_p(0, 0) == 1.0                      # no evidence at all


def test_concordance_scorer_direction_for_required_and_exclusion_constraints():
    """The direction rule (satisfied = preferred) is inverted for `negate: true` candidates, and both
    bugs in this session were exactly here. Pin both constraint kinds with a synthetic group."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from screen_concordance import score_candidate

    def group(hyps, sims):
        return {"src": "if our son is taller", "ref": "wann eise Jong méi grouss ass",
                "hyp_norms": hyps, "sims": sims}

    groups = [group(["wann eise Jong méi grouss ass", "eise Jong ass méi grouss"], [1.0, 0.6])]
    pool = [("if our son is taller", "wann eise Jong méi grouss ass")]

    required = {"name": "cond_if", "source_pattern": r"\bif\b", "negate": False,
                "values": [r"\bwann\b"]}
    r = score_candidate(required, pool, groups, fit_boundary=1)
    assert r["concordant"] == 1 and r["discordant"] == 0 and r["heldout_agreement"] is None
    assert r["fit_agreement"] == 1.0

    # exclusion: the forbidden word appears in the rollout CLOSER to the reference, so preferring its
    # absence ranks the pair AGAINST the reference -> discordant.
    forbidden = {"name": "pg_been_all", "source_pattern": r"\bif\b", "negate": True,
                 "values": [r"\balle\b"]}
    groups2 = [group(["wann eise Jong ass alle", "wann eise Jong grouss ass"], [1.0, 0.6])]
    e = score_candidate(forbidden, pool, groups2, fit_boundary=1)
    assert e["discordant"] == 1 and e["concordant"] == 0
    assert e["concordance_p_vs_0.5"] > 0.05      # one pair is never evidence
    # same rule, forbidden word in the FARTHER rollout -> concordant
    groups3 = [group(["wann eise Jong ass", "wann eise Jong ass alle"], [1.0, 0.4])]
    e2 = score_candidate(forbidden, pool, groups3, fit_boundary=1)
    assert e2["concordant"] == 1 and e2["discordant"] == 0


def test_relevance_audit_names_the_rules_that_cannot_fire():
    """Relevance is a measured axis, not a comment: some rewarded constraints match nothing at all.

    Agreement, the false-penalty rate and discrimination are all computed over checks that FIRED, and
    the formal layer proves non-emptiness over a corpus-derived alphabet - none of them asks whether a
    pattern ever matches real text. Pinned here because the consequence is asymmetric: an inclusion
    that never matches is a constant that guarantees a false penalty wherever it governs, while an
    exclusion that never matches is 100% precise by construction and therefore gets the HIGHEST
    reliability weight in its group (LB_20ad587cbb47: 31 governed, 0 violated, weight 0.8857).
    """
    repo = Path(__file__).resolve().parents[1]
    a = json.loads((repo / "artifacts" / "audit" / "relevance_audit_condv4.json").read_text("utf-8"))
    assert a["targets"] == 8972 == a["sources"]
    assert a["constraints_measured"] == 122
    # not_measured/no_pattern rows are neither live nor dead: an earlier tally folded them into
    # `live` and over-reported coverage by 33 constraints.
    assert a["measurable"] == 89 and a["live"] == 84
    assert a["inert_obligation"] == 4 and a["toothless_guard"] == 1
    assert a["not_measured"] == 33, "kinds this ruler cannot measure must be rows, not gaps"

    # The coverage hole this audit used to have: `source_conditional` stores its target patterns in
    # `values` with `value = null`, so reading only `value` skipped the six corpus-mined rules - the
    # rules that carry half the labelled dataset - and a skipped constraint reads like a clean one.
    mined = {r["card"] for r in a["rows"] if r["card"].startswith("LB_MIN")}
    assert mined == {f"LB_MIN0{i}_" + n for i, n in enumerate(
        ("comp_that", "cond_if", "every_each", "negation_not", "than", "without"), 1)}, sorted(mined)
    guards = {r["card"] for r in a["rows"] if r["kind"] == "source_guard" and r["verdict"] == "live"}
    assert mined <= guards, sorted(mined - guards)
    assert len(guards) == 14 and a["dead_source_guard"] == 0, \
        "a source cue that never appears in a professional source makes its rule inapplicable"

    inert = {r["card"] for r in a["rows"] if r["verdict"] == "inert_obligation"}
    assert {"LB_8925c39346bf", "LB_e934783fef93"} <= inert, "a dead obligation returned to the set"

    rel = json.loads((repo / "data" / "rules" / "reliability_condv4.json").read_text("utf-8"))
    rules = rel.get("rules") or rel
    tooth = {r["card"] for r in a["rows"] if r["verdict"] == "toothless_guard"}
    assert tooth == {"LB_20ad587cbb47"}
    assert rules["LB_20ad587cbb47"]["weight"] == 0.8857, \
        "the toothless guard's weight moved; re-check whether the Goodhart in section 31.3 still holds"

    # The wiring: relevance is a card-SELECTION decision, not only a report. The ruler keeps its
    # weight (the reliability table is unchanged), but the card may not reach the reward path.
    from grammetarl.cards import load_cards
    reward = {c.id for c in load_cards(repo / "data" / "rules" / "mbg_cards_condv4_reward.jsonl")}
    assert not (reward & (inert | tooth)), sorted(reward & (inert | tooth))


def test_every_script_in_scripts_parses():
    """A careless edit once merged two statements in scripts/smoke_test.py into one line, which is a
    SyntaxError only visible when the file is actually imported. Gate the whole directory instead."""
    import ast

    scripts = (Path(__file__).resolve().parents[1] / "scripts")
    for path in sorted(scripts.glob("*.py")):
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as exc:  # pragma: no cover - the point is to fail loudly
            raise AssertionError(f"{path}: {exc}") from exc


# --------------------------------------------------------------------------- SFT warmup machinery

def test_sft_loss_mask_covers_only_the_assistant_turn():
    """The warmup must train on the reference translation only. If prompt tokens carry labels the
    adapter learns to copy the English source, and every later 'the policy improved' claim is bogus."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from sft_warmup import encode_pair

    class Tok:
        name_or_path = "stub"

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
            s = "".join("<|" + m["role"] + "|>" + m["content"] for m in msgs)
            return s + ("<|assistant|>" if add_generation_prompt else "")

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [ord(c) % 977 + 1 for c in text]}

        def decode(self, ids, skip_special_tokens=False):
            return "".join(chr(i - 1) if i else "" for i in ids)

    src, tgt = "Our son is taller.", "Eise Jong ass méi grouss."
    ids, labels = encode_pair(Tok(), src, tgt)
    assert len(ids) == len(labels)
    prompt_len = len(Tok()(Tok().apply_chat_template(
        [{"role": "system", "content": __import__("sft_warmup").SYSTEM},
         {"role": "user", "content": src}], tokenize=False, add_generation_prompt=True),
        add_special_tokens=False)["input_ids"])
    assert labels[:prompt_len] == [-100] * prompt_len, "the prompt must be masked out"
    assert all(l != -100 for l in labels[prompt_len:]), "the assistant turn must be supervised"
    assert ids[prompt_len:] == labels[prompt_len:]


def test_sft_capability_check_rejects_an_english_echoing_adapter():
    """G33 must not certify a warmup that echoes English: that policy scores -1.0 on every rule and
    yields zero advantage spread by construction."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from smoke_test import sft_generations_look_luxembourgish

    english = [{"gen": "Our neighbours' children are real pigs!"} for _ in range(4)]
    assert sft_generations_look_luxembourgish(english) == [False] * 4
    lb = [{"gen": "Eis Noperen hir Kanner si richteg Schwäin!"},
          {"gen": "D'Kanner vum Noper si richteg grouss."},
          {"gen": "Ech weess net, wou e ass."},
          {"gen": ""}]
    hits = sft_generations_look_luxembourgish(lb)
    assert hits[:3] == [True, True, True] and hits[3] is False


def test_grammetarl_imports_without_a_pdf_library():
    """`import grammetarl` pulled in pipeline -> fitz, so the SFT/RL environments (and any verl venv)
    had to install PyMuPDF just to reach the verifier. Blocking fitz must not break the non-PDF API."""
    import json
    import subprocess
    import sys
    import tempfile

    root = Path(__file__).resolve().parents[1]
    code = (
        "import sys; sys.modules['fitz'] = None\n"
        "import grammetarl\n"
        "from grammetarl import TranslationVerifier, load_cards\n"
        "cards = load_cards(sys.argv[1])\n"
        "v = TranslationVerifier()\n"
        "decided = sum(1 for c in cards if c.output_constraints)\n"
        "print(len(cards), decided, v is not None)\n"
    )
    with tempfile.TemporaryDirectory() as td:
        cards = root / "data" / "rules" / "mbg_cards_condv3.jsonl"
        proc = subprocess.run([sys.executable, "-c", code, str(cards)], cwd=root,
                              capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr[-800:]
        assert proc.stdout.split()[0] == "93", proc.stdout


# --------------------------------------------------------------------------- cross-stack replication

def _fake_signal(path, fingerprint, gaps):
    import json

    rows = [{"rule_id": rid, "policy_decided": n, "ref_decided": n,
             "policy_violated_rate": 0.0, "ref_violated_rate": 0.0, "gap": g,
             "creates_group_spread": 0, "align_concordant": 0, "align_discordant": 0,
             "align_tie_similarity": 0} for rid, n, g in gaps]
    json.dump({"groups": 10, "prompt_fingerprint": fingerprint, "per_rule": rows,
               "verifier_coverage": {"coverage_rate": 0.3}, "nonzero_spread_rate": 0.1,
               "alignment": {"concordant": 1, "discordant": 1}},
              open(path, "w"))


def test_stack_replication_refuses_different_prompt_sets(tmp_path):
    """Comparing per-rule numbers across different prompt sets is exactly the confound that produced the
    fake 29.2% -> 17% 'regression', so the script must stop rather than print a comparison."""
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    _fake_signal(a, "sha1:aaaa:10", [("R1", 5, 0.2), ("R2", 4, -0.4)])
    _fake_signal(b, "sha1:bbbb:10", [("R1", 5, 0.0), ("R2", 4, -0.4)])
    proc = subprocess.run([sys.executable, "scripts/stack_replication.py", "--a", str(a), "--b", str(b),
                           "--out", str(tmp_path / "rep.json")], cwd=root, capture_output=True, text=True)
    assert proc.returncode != 0
    assert "NOT comparable" in (proc.stdout + proc.stderr)
    assert not (tmp_path / "rep.json").exists()


def test_stack_replication_reports_the_positive_negative_asymmetry(tmp_path):
    """The one reliable per-rule verdict is the ANTI-PROFESSIONAL one. The artifact must say which kind
    of gap replicated, or a reader will treat 'gap moved' as symmetric noise."""
    import json
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    _fake_signal(a, "sha1:cccc:10", [("POS", 5, 0.2), ("NEG", 4, -0.4), ("ZERO", 3, 0.0)])
    _fake_signal(b, "sha1:cccc:10", [("POS", 5, 0.0), ("NEG", 4, -0.4), ("ZERO", 3, 0.0)])
    proc = subprocess.run([sys.executable, "scripts/stack_replication.py", "--a", str(a), "--b", str(b),
                           "--out", str(tmp_path / "rep.json")], cwd=root, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-600:]
    rep = json.load(open(tmp_path / "rep.json"))
    assert rep["prompts_identical"] is True
    assert rep["asymmetry"] == {"positive_gap_rules_replicating": 0, "positive_gap_rules_total": 1,
                                "negative_gap_rules_replicating": 1, "negative_gap_rules_total": 1}
    # zero-vs-zero counts as agreement, not disagreement
    assert [r["gap_sign_agrees"] for r in rep["per_rule"] if r["rule_id"] == "ZERO"] == [True]


def test_prompt_fingerprint_ignores_group_order():
    """The fingerprint proves prompt identity across corpora; it must not depend on iteration order."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from p1_signal_by_rule import _prompt_fingerprint

    g1 = {"p1": [{"src": "a", "tgt_ref": "A"}], "p2": [{"src": "b", "tgt_ref": "B"}]}
    g2 = {"p2": [{"src": "b", "tgt_ref": "B"}], "p1": [{"src": "a", "tgt_ref": "A"}]}
    assert _prompt_fingerprint(g1) == _prompt_fingerprint(g2)
    g3 = {"p1": [{"src": "a", "tgt_ref": "A"}], "p2": [{"src": "c", "tgt_ref": "B"}]}
    assert _prompt_fingerprint(g1) != _prompt_fingerprint(g3)


def test_recorded_sft_warmup_and_stack_replication_artifacts_are_consistent():
    """Tracked evidence the README quotes: the SFT run must show a real loss drop on the tracked label
    file, and the recorded stack replication must be on a verified-identical prompt set."""
    import json

    root = Path(__file__).resolve().parents[1]
    sm = json.loads((root / "artifacts/sft/sft_condv3_metrics.json").read_text(encoding="utf-8"))
    tr = sm["train"]
    assert tr["loss_last25"] < tr["loss_first25"], "the warmup did not reduce loss"
    train_rows = sum(1 for l in (root / "data/processed/gated_condv3/train.jsonl").open(encoding="utf-8")
                     if l.strip())
    assert sm["dataset"]["train_rows"] == train_rows, "metrics reference a different label file"
    assert sm["valid_nll"] < tr["loss_first25"]

    rep = json.loads((root / "artifacts/p1/stack_replication_breadth80.json").read_text(encoding="utf-8"))
    assert rep["prompts_identical"] is True
    assert rep["applicability_identical_per_rule"] is True
    assert rep["max_abs_gap_delta"] > 0.3, "the recorded move that makes the point must stay recorded"


# --------------------------------------------------------------------------- cue recall (missed applicability)

def test_cue_recall_counts_are_a_decomposition_not_a_rate(tmp_path):
    """The probe must keep the four cells (cue+form / cue-only / form-only / neither) in the artifact:
    `missed_applicability_rate` is an UPPER bound that only means anything next to the raw counts."""
    import json
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from cue_recall_probe import probe

    from grammetarl.cards import load_cards
    from grammetarl.validator import TranslationVerifier

    cards = load_cards(Path(__file__).resolve().parents[1] / "data/rules/mbg_cards_mined.jsonl")
    ids = {"LB_MIN05_than"}
    pool = tmp_path / "pairs.jsonl"
    rows = [
        {"src": "Tom is taller than Anna.", "tgt_ref": "Tom ass méi grouss wéi Anna.", "source": "x"},
        {"src": "How far does AI reach?", "tgt_ref": "Wéi wäit gräift d'KI?", "source": "x"},
        {"src": "She is older.", "tgt_ref": "Si ass eeler.", "source": "x"},
        {"src": "The cat sleeps.", "tgt_ref": "D'Kaz schléift.", "source": "x"},
    ]
    pool.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out = probe(cards, ids, pool, "x", TranslationVerifier(), 2, {})
    r = [x for x in out["constraints"] if x.get("scope") == "constraint"]
    assert len(r) == 1, r
    row = r[0]
    # bare forms: 'than' cue fires once; wéi appears twice, once without the cue
    assert row["cue_and_form"] == 1 and row["form_without_cue"] == 1
    assert row["cue_without_form"] == 0 and row["neither"] == 2
    assert abs(row["missed_applicability_rate"] - 0.5) < 1e-9

    # with a comparative evidence frame, 'wéi wäit' (how far) stops counting as phenomenon evidence
    out2 = probe(cards, ids, pool, "x", TranslationVerifier(), 2,
                 {"LB_MIN05_than": r"\bméi\b[^.?!]{0,40}\bwéi\b"})
    row2 = [x for x in out2["constraints"] if x.get("scope") == "constraint"][0]
    assert row2["form_without_cue"] == 0, row2
    assert row2["missed_applicability_rate"] == 0.0
    # and the cue side now looks worse: cue fired, frame not realized is visible only because the
    # decomposition is kept
    assert row2["cue_without_form"] == 0 and row2["cue_and_form"] == 1


def test_multi_constraint_card_is_measured_at_rule_union_scope(tmp_path):
    """LB_946a24dd25d6 has one constraint per possessor ('my/his/her/its', 'our', 'their'). A reference
    `eis` under English 'our' is covered by a sibling constraint, so rule-level blindness must be computed
    over the UNION of the card's cues, otherwise the possessive rule looks 80% blind when it is 23%."""
    import json
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from cue_recall_probe import probe

    from grammetarl.cards import load_cards
    from grammetarl.validator import TranslationVerifier

    root = Path(__file__).resolve().parents[1]
    cards = load_cards(root / "data/rules/mbg_cards_condv3.jsonl")
    pool = tmp_path / "pairs.jsonl"
    pool.write_text(json.dumps({"src": "Our data is public.", "tgt_ref": "Eis Date si ëffentlech.",
                                "source": "x"}) + "\n", encoding="utf-8")
    out = probe(cards, {"LB_946a24dd25d6"}, pool, "x", TranslationVerifier(), 0, {})
    per = [x for x in out["constraints"] if x.get("scope") == "constraint"]
    union = [x for x in out["constraints"] if x.get("scope") == "rule_union"]
    assert len(per) >= 2 and len(union) == 1
    # the 'their' constraint alone sees nothing here (form_without_cue), the union does (cue_and_form)
    assert any(x["cue_and_form"] == 0 and x["form_without_cue"] == 1 for x in per)
    assert union[0]["cue_and_form"] == 1 and union[0]["form_without_cue"] == 0


def test_signal_artifact_records_identical_verdict_pairs(tmp_path):
    """The single number that decides whether any rule set can drive GRPO: how often two DIFFERENT
    hypotheses receive the same verdict vector. Measured 95.8-98.3% on 80-prompt corpora, and the SFT
    warmup moved it the WRONG way - so it must live in the artifact, not in a chat message."""
    import json
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    cards = root / "data" / "rules" / "mbg_cards_condv3.jsonl"
    rows = []
    for i, (h1, h2) in enumerate([("Eis Kanner si méi grouss wéi éier.",
                                   "Eis Kanner si grousser wéi éier."),
                                  ("Eise Jong ass méi grouss wéi säi Papp.",
                                   "Eise Jong ass grousser wéi säi Papp.")]):
        for k, h in enumerate((h1, h2)):
            rows.append({"prompt_id": f"p{i}", "rollout": k,
                         "src": "Our children are taller than before.",
                         "hyp": h, "tgt_ref": "Eis Kanner si méi grouss wéi éier.",
                         "verdicts": ["satisfied"], "rule_ids": ["LB_946a24dd25d6"], "r_grammar": 1.0})
    log = tmp_path / "log.jsonl"
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out = tmp_path / "sig.json"
    proc = subprocess.run([sys.executable, "scripts/p1_signal_by_rule.py", "--rollout-log", str(log),
                           "--cards", str(cards), "--out", str(out)],
                          cwd=root, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-600:]
    sig = json.load(open(out))
    al = sig["alignment"]
    assert "pairs_identical_verdicts" in al and "identical_verdict_pair_rate" in al
    assert al["pairs_identical_verdicts"] + al["pairs_differing_verdicts"] == 2
    assert 0.0 <= al["identical_verdict_pair_rate"] <= 1.0


def test_pos_conditional_abstains_when_the_instrument_is_blind():
    """POS-lite recognises finite verbs only among auxiliaries/modals. When it sees none, a
    word-order rule must ABSTAIN, not penalise: treating its blindness as a violation produced
    60% false penalties on a rule professionals satisfy."""
    from grammetarl.schema import MBGCard
    from grammetarl.validator import TranslationVerifier

    card = MBGCard.model_validate({
        "id": "TEST_pos", "language": "lb",
        "statement": "a negation follows the finite verb",
        "rule_status": "variable", "operation_type": "reorder", "scope": "clauses",
        "confidence": 0.7, "phenomenon_tags": ["word_order"],
        "trigger_conditions": [], "applicability": [],
        "output_constraints": [{
            "kind": "pos_conditional", "level": "any",
            "source_pattern": r"\bnot\b",
            "values": [r"[^\s]+/FINITE(?:\s+[^\s]+){0,12}?\s+[^\s]+/NEG\b"],
            "requires_tags": ["FINITE"], "description": "test"}],
        "examples": [], "source": {"source_id": "TEST", "page_start": 0, "page_end": 0,
                                   "section_title": "t", "excerpt": "e"},
    })
    v = TranslationVerifier()
    blind = v.verify("He did not leave.", "Hie verluer den Zuch net.", [card]).results[0]
    # no auxiliary/modal tagged FINITE -> instrument blind -> no verdict either way
    assert blind.verdict == "unknown", blind.messages
    assert any("instrument blind" in m for m in blind.messages), blind.messages
    decided = v.verify("He did not come.", "Hien ass net gekomm.", [card]).results[0]
    assert decided.verdict == "satisfied", decided.messages


def test_exclusion_absence_is_one_sided_and_cannot_earn_reward():
    """A positional prohibition whose forbidden shape is absent proves nothing: the order may be
    right, or the instrument may never have seen the verb. Marked vacuous => verdict stays unknown.
    Measured reason: with this decisive, a card that violated 0 policies and 0 references raised
    advantage coverage 5.0% -> 21.2% purely by separating 'certified' from 'not looked at'."""
    from grammetarl.schema import MBGCard
    from grammetarl.validator import TranslationVerifier

    card = MBGCard.model_validate({
        "id": "TEST_v1", "language": "lb",
        "statement": "a declarative clause does not open with its finite verb",
        "rule_status": "categorical", "operation_type": "reorder", "scope": "clauses",
        "confidence": 0.99, "phenomenon_tags": ["word_order"],
        "trigger_conditions": [], "applicability": [],
        "output_constraints": [{
            "kind": "pos_conditional", "level": "any", "negate": True,
            "source_pattern": r"^(?!.*[?]).*", "values": [r"^[^\s]+/FINITE\b"],
            "requires_tags": ["FINITE"], "description": "test"}],
        "examples": [], "source": {"source_id": "TEST", "page_start": 0, "page_end": 0,
                                   "section_title": "t", "excerpt": "e"},
    })
    v = TranslationVerifier()
    clean = v.verify("He is here.", "Hien ass hei.", [card]).results[0]
    assert clean.applicability == "applicable" and clean.passed
    assert clean.verdict == "unknown" and clean.vacuous, clean.messages
    bad = v.verify("Is he here? No.", "Ass hien hei. Nee.", [card]).results[0]
    # the violation side stays fully decisive: one-sidedness is not a licence to ignore breaches
    if bad.applicability == "applicable":
        assert bad.verdict in ("violated", "unknown")
        if bad.verdict == "unknown":
            assert any("instrument blind" in m for m in bad.messages), bad.messages


def test_probe_wilson_interval_brackets_and_degrades_safely():
    import importlib.util
    import sys as _sys

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("p3_lite_probe",
                                                 root / "scripts" / "p3_lite_probe.py")
    mod = importlib.util.module_from_spec(spec)
    _sys.modules["p3_lite_probe"] = mod
    spec.loader.exec_module(mod)
    lo, hi = mod._wilson(129, 240)
    assert lo <= 129 / 240 <= hi
    assert mod._wilson(0, 0) == [0.0, 0.0]
    a = mod._wilson(5, 10)
    b = mod._wilson(50, 100)
    assert (b[1] - b[0]) < (a[1] - a[0])
    # structural candidates are judged on clause instances, and a clause needs >=3 tokens
    inst = mod.clause_instances(["hien", "ass", "net", "hei"], ["U", "FINITE", "NEG", "U"], "x")
    assert "S3_neg_after_finite" in inst


def test_poslite_ships_a_selected_lexicon_and_records_its_identity():
    """The instrument must be a property of the checkout, not of the caller: the probe, the
    validator and the reward path have to tag FINITE identically, and every artifact should echo
    which lexicon was loaded. Variant was selected on held-out rule agreement, not on lexicon size
    (measured: the 101-type loose variant buys +12pp coverage but costs 3.5pp agreement on the V1
    rule because junk entries land clause-initially)."""
    from grammetarl import poslite as PL

    lex_path = Path(__file__).resolve().parents[1] / "data" / "rules" / "poslite_verb_lexicon.json"
    assert lex_path.exists(), "the selected verb lexicon must be in git"
    assert PL.LOADED_LEXICON and "poslite_verb_lexicon.json" in PL.LOADED_LEXICON
    payload = json.loads(lex_path.read_text("utf-8"))
    assert payload.get("variant"), "the lexicon must record which A/B variant it is"
    assert payload.get("trained_on_rows"), "the lexicon must record that it was fit-half induced"
    assert PL.EXTRA_FINITE, "import must have loaded it"
    assert PL.is_finite("gëtt")
    # the disqualifier must be recorded per type, or a future reader cannot see the junk channel
    first = next(iter(payload["lexicon"].values()))
    assert set(first) == {"neg", "pron", "det"}


def test_bite_artifact_records_sensitivity_and_false_penalty_floor():
    """A verifier card must be characterised by BOTH: how often it catches the error when the error
    exists, and how often it invents one on a correct translation. Reporting only the first is how a
    decoration looks like a detector."""
    art = Path(__file__).resolve().parents[1] / "artifacts" / "audit" / "structural_bite_probe.json"
    assert art.exists(), "run scripts/structural_bite_probe.py"
    d = json.loads(art.read_text("utf-8"))
    assert d.get("lexicon"), "the bite measurement must name its instrument"
    for cid, st in d["cards"].items():
        for key in ("perturbations", "bit", "bite_rate", "ref_governed", "false_bite_rate"):
            assert key in st, (cid, key)
    v1 = d["cards"]["LB_POS_v1_forbidden"]
    assert v1["bite_rate"] >= 0.8 and v1["false_bite_rate"] <= 0.1


def _load_teachability_module():
    """Import scripts/rule_teachability_table.py as a module so its helpers are unit-testable."""
    import importlib.util
    import sys as _sys

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("rule_teachability_table",
                                                 root / "scripts" / "rule_teachability_table.py")
    mod = importlib.util.module_from_spec(spec)
    _sys.modules["rule_teachability_table"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_fisher_two_sided_matches_known_exact_values():
    import importlib.util
    import sys as _sys

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("rule_teachability_table",
                                                 root / "scripts" / "rule_teachability_table.py")
    mod = importlib.util.module_from_spec(spec)
    _sys.modules["rule_teachability_table"] = mod
    spec.loader.exec_module(mod)
    assert abs(mod.fisher_two_sided(1, 9, 9, 1) - 0.0010933339) < 1e-6
    assert mod.fisher_two_sided(5, 5, 5, 5) == 1.0
    # [[0,10],[5,5]]: the two-sided-by-probability definition includes x=5 because P(5)==P(0)
    assert abs(mod.fisher_two_sided(0, 10, 5, 5) - 0.0325077) < 1e-5
    assert mod.fisher_two_sided(0, 0, 0, 0) == 1.0
    assert mod.wilson(0, 0) == [0.0, 0.0]
    lo, hi = mod.wilson(2, 541)
    assert lo <= 2 / 541 <= hi


def test_teachability_table_never_pools_prompt_regimes_into_the_headline():
    """Cue-targeted corpora choose prompts a named rule can decide; card-independent corpora do not.
    The headline must be the card-independent stratum, and the artifact must carry per-log counts so a
    pooled n=23 cannot hide three samples per stack."""
    art = Path(__file__).resolve().parents[1] / "artifacts" / "audit" / "rule_teachability_table.json"
    assert art.exists(), "run scripts/rule_teachability_table.py"
    d = json.loads(art.read_text("utf-8"))
    assert d["logs_by_stratum"], "the two prompt regimes must be named"
    for cid, rec in d["rules"].items():
        assert rec["headline"] == rec["per_stratum"]["card_independent"], cid
        for side in ("policy", "reference"):
            for log, cell in rec["per_log"].items():
                assert len(cell[side]) == 2, (cid, log)
    v1 = d["rules"]["LB_POS_v1_forbidden"]["headline"]
    assert v1["policy"]["violated"] == 0 and v1["policy"]["governed"] > 500
    assert v1["verdict"].startswith("verifier-only")
    # the verdict vocabulary is closed; a future run cannot invent a softer label
    allowed = ("TEACHABLE", "policy-favoured", "weak differential", "ANTI-PROFESSIONAL",
               "weak anti-differential",
               "verifier-only", "no differential")
    for cid, rec in d["rules"].items():
        assert rec["headline"]["verdict"].startswith(allowed), (cid, rec["headline"]["verdict"])


def test_capability_floor_is_first_class_in_the_teachability_artifact():
    """A policy too weak to produce Luxembourgish makes a zero violation rate meaningless: the
    verifier abstains on non-target text. Every zero in the table must therefore be readable next
    to a measured capability floor, per corpus, not only in prose."""
    art = Path(__file__).resolve().parents[1] / "artifacts" / "audit" / "rule_teachability_table.json"
    assert art.exists(), "run scripts/rule_teachability_table.py"
    d = json.loads(art.read_text("utf-8"))
    markers = d["capability_markers"]
    assert markers and "datt" in markers and "net" in markers
    # a marker that is also a French/English word would measure language presence, not Luxembourgish
    for stolen in ("de", "le", "la", "et", "que", "dans", "or", "no", "not", "so"):
        assert stolen not in markers, stolen
    assert d["capability_floor_by_log"], "every corpus needs a floor"
    for cid, rec in d["rules"].items():
        for log, cell in rec["per_log"].items():
            rate = cell["capability_floor_rate"]
            assert isinstance(rate, float) and 0.0 <= rate <= 1.0, (cid, log)
            assert isinstance(cell["capability_limited"], bool), (cid, log)
            assert cell["capability_limited"] == (rate < 0.5), (cid, log)
            assert rate == d["capability_floor_by_log"][log], (cid, log)


def test_capability_floor_marker_test_is_deterministic(tmp_path):
    mod = _load_teachability_module()
    mk = mod.capability_markers()
    assert mod.capability_floor(["Hien huet datt Buch vum Mann gelies."], mk) == 1.0
    # two English closed-class words must not count as Luxembourgish
    assert mod.capability_floor(["the book of the man"], mk) == 0.0
    # one marker is not enough: a lone article is not evidence of the target language
    assert mod.capability_floor(["the book net man"], mk) == 0.0
    assert mod.capability_floor([], mk) == 0.0
    # usable_rows: a log whose last line has no newline is still being written -> skip it whole;
    # a corrupt line is NOT skipped silently, because scoring half a corpus looks like a result.
    good = tmp_path / "good.jsonl"
    good.write_text('{"prompt_id": "a", "src": "s", "hyp": "h"}\n', "utf-8")
    assert len(mod.usable_rows(good)) == 1
    partial = tmp_path / "partial.jsonl"
    partial.write_text('{"prompt_id": "a", "src": "s", "hyp": "h"}\n{"prompt_id": "b", "sr', "utf-8")
    assert mod.usable_rows(partial) == []
    broken = tmp_path / "broken.jsonl"
    broken.write_text('not json at all\n', "utf-8")
    import json as _json

    import pytest as _pytest

    with _pytest.raises(_json.JSONDecodeError):
        mod.usable_rows(broken)


def test_external_tagger_ceiling_reports_coverage_next_to_the_agreement_it_costs():
    """The independent-instrument probe: coverage must never be quoted without the held-out
    agreement that the extra 'finite' recognitions buy, because a proxy tagger inflates coverage by
    mislabelling target-language forms."""
    art = Path(__file__).resolve().parents[1] / "artifacts" / "audit" / "pos_tagger_ceiling.json"
    assert art.exists(), "run scripts/pos_tagger_ceiling.py"
    d = json.loads(art.read_text("utf-8"))
    assert d["coverage_all"]["n"] == d["coverage_fit"]["n"] + d["coverage_heldout"]["n"]
    structural = ("S2_subord_verb_final", "S3_neg_after_finite", "S4_v1_only_if_question")
    for c in structural:
        b, af = d["heldout_before"][c], d["heldout_after"][c]
        assert b["n"] > 0 and af["n"] > 0, c
        assert d["agreement_delta"][c] == round(af["agree"] - b["agree"], 4), c
    # coverage WAS bought (blind 0.296 -> 0.007) and the verdict is only honest because the
    # simultaneous agreement collapse is reported next to it
    assert d["blind_rate_after"] < d["blind_rate_before"]
    assert min(d["agreement_delta"].values()) < -0.05
    assert d["verdict"] == "no_gain_ceiling_is_not_a_lexicon_artifact"
    # an independent strict-finite reading on the closest proxy sees ~ the same coverage as POS-lite
    assert abs(d["coverage_heldout"]["tagger_strict_finite"] - d["coverage_heldout"]["poslite_finite"]) < 0.05
    audit = d["disagreement_audit"]["classes"]
    assert audit["tagger_called_a_closed_class_word_a_verb"] > 0, "proxy error must be counted"
    assert d["instrument_identity"].startswith("poslite_verb_lexicon.json")


def test_movement_operator_leaves_punctuation_and_words_intact():
    from grammetarl import rewrites as RW
    from grammetarl.poslite import split_tokens

    t = "De Gemengestroem huet d'Hoffnung, datt d'Bezuelung vum Lisegeeld zur Rekkuperatioun féiert."
    out, ok = RW.inject(t, "v1_fronting")
    assert ok and out != t
    assert out.startswith("huet De Gemengestroem")           # capitalisation and case preserved
    assert out.count(",") == t.count(",") and out.endswith(".")
    assert sorted(split_tokens(out)) == sorted(split_tokens(t))  # order changed, tokens did not
    # a word carrying boundary punctuation must never be the one that moves
    t2 = "Well nach keng Referenzwäerter do sinn, ass et net méiglech."
    o2, ok2 = RW.inject(t2, "neg_before_finite")
    assert ok2 and "sinn," in o2 and "net ass" in o2
    assert sorted(split_tokens(o2)) == sorted(split_tokens(t2))


def test_pairwise_grammar_negatives_are_permutations_and_verified_on_both_sides(tmp_path):
    import json as _json

    from grammetarl.cards import load_cards
    from grammetarl.poslite import split_tokens
    from grammetarl.validator import TranslationVerifier

    root = Path(__file__).resolve().parents[1]
    ev = root / "artifacts" / "audit" / "grammar_pairs.json"
    assert ev.exists(), "run scripts/make_structure_negatives.py"
    d = _json.loads(ev.read_text("utf-8"))
    cards = {c.id: c for c in load_cards(root / "data" / "rules" / "mbg_cards_condv4.jsonl")}
    v = TranslationVerifier()
    for cid, rec in d["cards"].items():
        assert rec["pairs"] > 0 and "note" in rec, cid
        path = root / "data" / "processed" / "grammar_pairs" / f"{cid}.jsonl"
        rows = [_json.loads(l) for l in path.read_text("utf-8").splitlines()[:25]]
        assert rows, cid
        for r in rows:
            assert "CC0" in r["license"], r["id"]
            assert sorted(split_tokens(r["chosen"])) == sorted(split_tokens(r["rejected"])), r["id"]
            rc = v.verify(r["src"], r["chosen"], [cards[cid]]).results[0]
            rj = v.verify(r["src"], r["rejected"], [cards[cid]]).results[0]
            assert rc.applicability == "applicable" and rc.verdict != "violated", r["id"]
            assert rj.verdict == "violated", r["id"]


def test_pairwise_placebo_control_is_a_real_placebo_and_the_null_is_zero():
    """The pairwise route is only meaningful if (a) the identity margin is exactly zero, (b) the card
    fires on the injected error and NOT on the shuffled control, and (c) the control is recorded with
    its margin - otherwise a future run could claim grammar learning from fluency."""
    art = Path(__file__).resolve().parents[1] / "artifacts" / "audit" / "pairwise_placebo_control.json"
    assert art.exists(), "run scripts/pairwise_placebo_control.py"
    d = json.loads(art.read_text("utf-8"))
    assert d["pairs"] >= 50
    for stack, v in d["stacks"].items():
        m = v["margins"]
        assert m["identity"]["mean_margin"] == 0.0, stack
        assert m["error"]["pair_accuracy"] > 0.9, stack
        assert v["verifier_flag_rate"]["error"] == 1.0, stack
        assert v["verifier_flag_rate"]["placebo"] < 0.5, stack
        assert "error_minus_placebo_nats" in v, stack


def test_reward_filter_removes_only_measured_reasons(tmp_path):
    """The reward filter must be driven by measurement, not by the retracted formal claim.

    Pinned: a card listed under a MEASURED class is removed; the same card listed under only a
    formal reason ('obligation unsatisfiable in SIGMA*', whose certificates the p6 branch retracted)
    is NOT removed; a missing evidence file is a hard error; and an evidence file that records zero
    removals is also a hard error, because that is exactly what the p6 formal quarantine now is, and
    loading it would silently restore every bad actor.
    """
    import pytest

    from grammetarl.cards import load_cards, load_cards_for_reward, save_cards

    repo = Path(__file__).resolve().parents[1]
    cards = load_cards(repo / "data" / "rules" / "mbg_cards_condv4.jsonl")
    assert "LB_37643acfef1c" in {c.id for c in cards}, "the published set keeps the card, the filter removes it"
    mixed = tmp_path / "cards.jsonl"
    save_cards(cards, mixed)

    ev = tmp_path / "measured.json"
    ev.write_text(json.dumps({"removal_evidence": {
        "LB_37643acfef1c": {"class": "measured bad actor",
                            "reason": "measured bad actor: penalises 94.5% of the 767 professional "
                                      "references it decides in this pool"}}}),
                  encoding="utf-8")
    kept, dropped = load_cards_for_reward(mixed, ev)
    assert len(kept) == len(cards) - 1 and list(dropped) == ["LB_37643acfef1c"]
    assert "measured" in dropped["LB_37643acfef1c"]

    formal = tmp_path / "formal_only.json"
    formal.write_text(json.dumps({"removal_reasons":
                                  {"LB_37643acfef1c": ["obligation unsatisfiable in SIGMA*"]}}),
                      encoding="utf-8")
    # A formal-only quarantine removes nothing. Loading it would silently restore every measured bad
    # actor (FP 22.3 % -> 23.7 %, 44 % of professionals penalised), so it is refused outright.
    with pytest.raises(ValueError):
        load_cards_for_reward(mixed, formal)

    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"removal_evidence": {}}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_cards_for_reward(mixed, empty)

    with pytest.raises(FileNotFoundError):
        load_cards_for_reward(mixed, tmp_path / "absent.json")
    kept3, _ = load_cards_for_reward(mixed, tmp_path / "absent.json", strict=False)
    assert len(kept3) == len(cards)


def test_reward_card_set_equals_condv4_minus_measured_bad_actors():
    """The reward path loads a dedicated set whose composition must be pinned, and every exclusion
    must be justified by a tracked MEASUREMENT with a stated floor. None of these exclusions rests on
    the retracted formal unsatisfiability claim. Two removal classes come from a different ruler
    (scripts/relevance_audit.py): a constraint whose pattern matches nothing in the professional pool.
    Measured over the FULL pool (8,972 pairs), not the 4,000-pair sample an earlier artifact used."""
    from grammetarl.cards import load_cards

    repo = Path(__file__).resolve().parents[1]
    full = {c.id for c in load_cards(repo / "data" / "rules" / "mbg_cards_condv4.jsonl")}
    reward = {c.id for c in load_cards(repo / "data" / "rules" / "mbg_cards_condv4_reward.jsonl")}

    art = json.loads((repo / "artifacts" / "audit" / "reward_bad_actors.json").read_text("utf-8"))
    assert art["pairs"] == 8972, "the bad-actor ruler must be the whole CC0 pool, not a sample"
    assert full - reward == set(art["removed"]) == {
        "LB_0007", "LB_0009", "LB_353e50a17df4", "LB_37643acfef1c", "LB_473d56626cdb",
        "LB_9d86392ccf45", "LB_POS_v1_forbidden", "LB_b6ca111c6511", "LB_d24d2597cb78",
        # non-firing, from the relevance audit:
        "LB_20ad587cbb47", "LB_55952182c95e", "LB_8925c39346bf", "LB_bf1449011785",
        "LB_e934783fef93"}
    assert reward <= full and art["cards_out"] == len(reward)

    floors = art["thresholds"]
    rate_classes = ("measured bad actor", "measured penalty-only")
    for cid in art["removed"]:
        rec = art["removal_evidence"][cid]
        assert rec["class"] in rate_classes + ("measured inert obligation",
                                               "measured toothless guard"), f"{cid}: {rec}"
        assert "unsatisfiable in SIGMA" not in rec["reason"], \
            "a retracted formal claim must not be a removal reason"
        ev = rec["evidence"]
        if rec["class"] in rate_classes:
            assert ev["decided"] >= floors["min_governed"] and ev["penalty_rate"] >= floors["min_rate"]
        else:
            # The whole point of the relevance ruler: the pattern never matches a professional target.
            assert all(c["targets_matched"] == 0 for c in ev["constraints"]), f"{cid}: {ev}"

    # A removed card must never also sit on the watch list, and thin support is never removed on its
    # own: removal on a handful of observations is the mistake this repo has already made out loud.
    for w in art["watch_list"]:
        assert w["card"] not in art["removed"] and w["decided"] < floors["min_governed"]

    # The certified rules that DO carry the labelled dataset must survive the filter, or the label
    # path and the reward path would be describing different rule sets.
    certified = {"LB_946a24dd25d6", "LB_9789dfb15623", "LB_MIN01_comp_that", "LB_MIN02_cond_if",
                 "LB_MIN03_every_each", "LB_MIN04_negation_not", "LB_MIN05_than", "LB_MIN06_without"}
    assert certified <= reward, sorted(certified - reward)

    # The filter and the published file must be the same decision reached two ways: filtering the
    # full set, and scoring the pre-filtered reward file.
    a = json.loads((repo / "artifacts" / "audit" / "gated_condv4_badactor.json").read_text("utf-8"))
    b = json.loads((repo / "artifacts" / "audit" / "gated_condv4_rewardset_v2.json").read_text("utf-8"))
    assert a["allowed_card_ids"] == b["allowed_card_ids"]
    assert abs(a["false_penalty_rate_unweighted"] - b["false_penalty_rate_unweighted"]) < 1e-12
    assert a["decided_checks"] == b["decided_checks"] == 1934
    assert b["labeled_pairs"] == 1336 and b["cards_allowed"] == 7
    assert "LB_POS_v1_forbidden" not in b["per_rule_penalty_load"]

    # The admission bar is part of the measurement, and the artifact must carry it. Re-running at
    # 0.63 admits the possessive rule (agreement 0.636, just under the 0.65 certification bar) and
    # reproduces the numbers the previous run published - which is how the mismatch was traced to
    # an undocumented threshold rather than to the card filter.
    assert b["protocol"]["min_agreement"] == 0.65, "the published bar must travel with the number"
    c = json.loads((repo / "artifacts" / "audit"
                    / "gated_condv4_rewardset_v2_minagg063.json").read_text("utf-8"))
    assert c["protocol"]["min_agreement"] == 0.63
    assert c["cards_allowed"] == 8 and c["decided_checks"] == 3907 and c["labeled_pairs"] == 2555
    assert abs(c["false_penalty_rate_unweighted"] - 0.22293577981651377) < 1e-12

    # Same protocol (0.63), the only difference being the penalty-only certified rule: dropping it
    # lowers the false-penalty rate and the decided-check count.
    old = json.loads((repo / "artifacts" / "audit" / "gated_condv4_filtered.json").read_text("utf-8"))
    assert c["false_penalty_rate_unweighted"] < old["false_penalty_rate_unweighted"]
    assert c["decided_checks"] < old["decided_checks"], "dropping a penalty-only rule must drop checks"


def _empty_pattern_card(kind: str) -> MBGCard:
    """A card whose only constraint consumes a pattern but supplies none (extraction can emit this)."""
    return _card({
        "id": "LB_EMPTY_PROBE", "language": "lb", "scope": "clause", "operation_type": "include",
        "statement": "Probe card with a pattern-consuming constraint that has no pattern.",
        "rule_status": "categorical", "confidence": 0.9, "source": SOURCE,
        "output_constraints": [{"id": "LB_EMPTY_PROBE_c0", "kind": kind,
                               "description": "no pattern supplied", "value": None}],
    })


@pytest.mark.parametrize("kind", ["must_include_regex", "must_exclude_regex",
                                   "must_include_any_regex"])
def test_a_constraint_without_a_pattern_abstains_instead_of_penalising(kind):
    """A constraint with nothing executable cannot evidence a violation.

    This matches what source_conditional and the deferred kinds already do (verdict `unknown`), and
    it closes the path where a card extracted without a pattern would subtract from every hypothesis
    that retrieves it - including a professional translation. Defensive: measured across every
    tracked rule file, zero constraints currently reach this branch (see the test below), so this
    pins the semantics rather than repairing a live measurement.
    """
    rep = TranslationVerifier(require_applicability=False).verify(
        "the book is on the table", "d'Buch ass op der Dësch", [_empty_pattern_card(kind)])
    assert rep.results[0].verdict == "unknown", rep.results[0].messages
    assert rep.decided == 0
    assert grammar_reward_verdicts(rep.verdicts()) == 0.0


def test_no_tracked_card_currently_needs_the_empty_pattern_branch():
    """Keep the defensive branch honest: it must not be presented as the explanation for any
    published penalty rate. If a future extraction does produce an empty constraint, this test
    fails and says which card, instead of the branch silently becoming load-bearing."""
    from grammetarl.cards import load_cards

    repo = Path(__file__).resolve().parents[1]
    offenders = []
    for path in sorted((repo / "data" / "rules").glob("*.jsonl")):
        for card in load_cards(path):
            for cons in card.output_constraints or []:
                if cons.kind in ("must_include_regex", "must_exclude_regex"):
                    if not cons.value:
                        offenders.append((path.name, card.id, cons.kind))
                elif cons.kind == "must_include_any_regex":
                    if not [v for v in (cons.values or []) if v] and not cons.value:
                        offenders.append((path.name, card.id, cons.kind))
    assert not offenders, f"empty-pattern constraints now exist: {offenders[:5]}"

def test_the_reliability_table_survives_a_remeasurement_by_the_current_verifier():
    """A reliability weight is a measurement, and two of ours were measurements of a verifier that no
    longer exists. This pins the staleness audit and the rebuilt table together, so a future edit cannot
    quietly reintroduce a weight that the running verifier cannot reproduce.
    """
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    fresh = json.loads((root / "artifacts/audit/reliability_staleness_reliability_condv4_v2.json"
                        ).read_text("utf-8"))
    legacy = json.loads((root / "artifacts/audit/reliability_staleness_reliability_condv4.json")
                        .read_text("utf-8"))

    # the current table must be reproducible; the legacy one is kept precisely because it is not
    assert fresh["stale"] == [], fresh["stale"]
    assert fresh["silent_now"] == []
    assert len(legacy["stale"]) >= 10 and len(legacy["silent_now"]) >= 7
    # the two named defects: a toothless guard crowned by precision weighting, and a penalty-only
    # prohibition whose agreement predates the one-sided-evidence fix
    assert "LB_20ad587cbb47" in legacy["silent_now"]
    assert legacy["rules"]["LB_20ad587cbb47"]["table_weight"] > 0.8
    assert legacy["rules"]["LB_POS_v1_forbidden"]["table_weight"] > 0.9

    v2 = json.loads((root / "data/rules/reliability_condv4_v2.json").read_text("utf-8"))
    assert v2["relevance_gate"] is True
    assert "LB_20ad587cbb47" not in v2["rules"], "the toothless guard must not survive re-measurement"
    # support floor: no positive weight earned on fewer than 30 decided checks
    assert all(r["weight"] == 0.0 or r["applicable"] >= 30 for r in v2["rules"].values())
    # the possessive rule is what settled the admission-bar question
    p = v2["rules"]["LB_946a24dd25d6"]
    assert p["applicable"] == 1973 and p["raw_agreement"] > 0.65


def test_normalization_folds_typographic_quotes_so_elision_patterns_can_fire():
    """The licensed corpus contains no ASCII apostrophes at all, so a literal-' pattern matched nothing.

    The CC0 pool uses U+2019 exclusively (4,420 occurrences, 0 ASCII apostrophes, 3,364 of 8,972
    professional sentences). Every constraint written with a literal apostrophe - which is how Luxembourgish
    writes elision, and it elides constantly (d'KI, d'Meiglechkeet) - therefore silently never matched. I
    very nearly recorded "the proclitic article is absent from this corpus" while the corpus contains the
    form outright. This test pins the fold so the blindness cannot come back.
    """
    from grammetarl.validator import TranslationVerifier

    v = TranslationVerifier(require_applicability=False)
    folded = v.normalize_text("Zënter 2020 ass d’Nathalie Jacoby zu Miersch.")
    assert "'" in folded and "’" not in folded, folded
    assert v._pattern_hits(r"(^|\s)d'[A-Za-zà-ÿ]", folded, "sentence")[0] > 0

    # and the reverse direction: a pattern that expects the typographic mark must not be required
    plain = v.normalize_text("d\u2019KI ass nëtzlech")
    assert v._pattern_hits(r"\bd'ki\b", plain, "sentence")[0] > 0


def test_a_card_repair_is_rejected_when_its_firing_exceeds_the_calibrated_ceiling():
    """The repair I wrote to satisfy an axis was rejected by the anti-junk threshold, and had to stay rejected.

    Adding the proclitic article alternative made `LB_34e781490e7b` cover its grammar-book example, and the
    pattern introduced fires on 38.5% of the professional corpus - it names the whole elided-article system,
    not that card's rule. The other card's repair fires at 10.1%, inside the band, and is kept. So the same
    ceiling separates a bad repair from a good one; this asserts both halves, because a threshold that only
    ever rejects is as useless as one that only ever accepts.
    """
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    art = json.loads((root / "artifacts/audit/card_example_consistency.json").read_text("utf-8"))
    rejected = [r for r in art["rows"] if r.get("repair_rejected")]
    accepted = [r for r in art["rows"]
                if r.get("repaired_pattern_corpus_firing") and not r.get("repair_rejected")]
    assert rejected, "the over-broad proclitic repair must still be rejected"
    assert accepted, "the in-band proclitic repair must still be accepted"
    for r in rejected:
        assert max(r["repaired_pattern_corpus_firing"].values()) > 0.20
    for r in accepted:
        assert max(r["repaired_pattern_corpus_firing"].values()) <= 0.20
    # a rejected repair must not leak into the written card set
    kept = {json.loads(l)["id"]: json.loads(l)
            for l in (root / "data/rules/mbg_cards_condv4_reward_repaired.jsonl").read_text().splitlines()
            if l.strip()}
    src = {json.loads(l)["id"]: json.loads(l)
           for l in (root / "data/rules/mbg_cards_condv4_reward.jsonl").read_text().splitlines() if l.strip()}
    for r in rejected:
        cid = r["card"]
        if cid in kept:
            assert kept[cid] == src[cid], f"{cid}: rejected repair leaked into the written set"


def test_only_specificity_free_high_firing_patterns_are_retired():
    """Retirement must come from a card-independent measurement, never from naming a card."""
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    art = json.loads((root / "artifacts/audit/card_example_consistency.json").read_text("utf-8"))
    retire = art["retired"]
    assert set(retire) == {"LB_430c8fe9970a"}, retire
    assert "91%" in retire["LB_430c8fe9970a"] or "9" in retire["LB_430c8fe9970a"]
    # examples_unreliable is a flag about the axis, and must never remove a card
    flagged = [r["card"] for r in art["rows"] if r.get("class") == "examples_unreliable"]
    assert flagged, "the axis problem is still expected to be flagged"
    assert not (set(flagged) & set(retire)), "flagging the axis must not retire cards"


def test_the_corpus_axis_ceiling_holds_both_named_anchors():
    """The oracle's near-constant ceiling must reject the vacuous rule and keep the certified one.

    This is a regression test against a defect that reversed a published conclusion: the ceiling was 0.05,
    which rejects `LB_9789dfb15623` (comparative, three-axis certified, professional-text firing 0.114)
    for being frequent. Frequent is not vacuous - frequency is coverage, the property a reward needs - and
    the miscalibration made the rule-program closure an artifact of the instrument. The ceiling is now set
    between two named measurements rather than by preference; both are asserted here.
    """
    import importlib.util
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    cal = json.loads((root / "artifacts/audit/oracle_axis_calibration.json").read_text("utf-8"))
    sweep = cal["sweep"]
    # 0.05 (the old default) cannot admit the certified rule; 0.85 admits the vacuous one.
    assert sweep["0.05"]["anchors"]["certified_admitted"] == 0
    assert sweep["0.85"]["anchors"]["vacuous_admitted"] > 0
    # the plateau that the default sits on: 0.15, 0.20 and 0.30 all satisfy both anchors
    for c in ("0.15", "0.2", "0.3"):
        assert sweep[c]["anchors"]["consistent"] is True, c
    assert "0.2" in cal["consistent_ceilings"]
    # and the plateau really is flat: the spread does not move much across it
    sp = [sweep[c]["nonzero_spread_rate_binary"] for c in ("0.15", "0.2", "0.3")]
    assert max(sp) - min(sp) < 0.10, sp

    # the default in the script must be the calibrated value, not the old one
    src = (root / "scripts" / "p62b_program_spread.py").read_text("utf-8")
    assert '--max-corpus-fire", type=float, default=0.20' in src


def test_the_blowup_guard_refuses_the_catastrophic_class_and_no_real_rule():
    """The wall-clock guard cannot interrupt a C-level regex match, so the guard must be static.

    `safe_hits` checked its budget BETWEEN texts; one catastrophically backtracking text never returns to
    Python and is therefore never interrupted - which is how a "2h53m hang" happened after the budget was
    added, and how a later run stalled on one card with CPU and RAM free. Refusal has to happen before
    matching. The invariant that keeps this guard honest: NOTHING the production card set uses may be
    refused - a guard that rejects real rules is the same error as the corpus band that did.
    """
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "p62b", root / "scripts" / "p62b_program_spread.py")
    p62b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p62b)

    for catastrophic in ("(a+)+b", "(a|ab)*c", "(?:\\s+\\w+\\s+)+x"):
        assert p62b.unsafe_pattern(catastrophic), catastrophic
    # a card-set pattern refused by the guard would silently change published scoring
    from grammetarl.cards import load_cards

    pats = set()
    for card_file in ("data/rules/mbg_cards_condv4.jsonl",
                      "data/rules/mbg_cards_condv4_reward.jsonl"):
        for card in load_cards(str(root / card_file)):
            for con in card.output_constraints:
                for v in (list(con.values or []) + ([con.value] if con.value else [])
                          + ([con.source_pattern] if con.source_pattern else [])):
                    if v:
                        pats.add(v)
    refused = [p for p in pats if p62b.unsafe_pattern(p)]
    assert not refused, f"{len(refused)} of {len(pats)} production patterns refused: {refused[:3]}"


def test_source_conditional_rules_abstain_when_the_source_cue_is_destroyed():
    """The fourth axis, for the rule class the other three cannot judge.

    Discrimination is worthless for a source-conditional rule: corrupting the target cue flips the check
    by construction, so screening reports 1.00 even for rules with agreement 0.06. The axis that judges
    them is the other side of the conditional - destroy the SOURCE cue and the rule must abstain. A rule
    that still returns satisfied/violated when the English never showed the phenomenon is a constant, and
    a constant that can penalise is a false-penalty generator.
    """
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    art = json.loads((root / "artifacts/audit/applicability_sensitivity.json").read_text("utf-8"))
    assert art["not_conditional"] == [], art["not_conditional"]
    assert art["measurable"] >= 8, art["measurable"]
    assert art["sensitive"] == art["measurable"]
    for row in art["rows"]:
        if row["measurable"]:
            assert row["abstain_rate"] >= 0.9, (row["card"], row["abstain_rate"])


def test_the_admission_bars_agree_once_the_weights_are_re_measured():
    """0.63 and 0.65 used to disagree because ONE rule's agreement estimate was stale (0.6361 from a
    subset audit; 0.6965 measured by the current verifier over the full pool). Re-measured, both floors
    admit the same eight rules and produce the same labels, so the open protocol question was an
    artifact. Pinned so a future table rebuild that reopens the gap is noticed, not silently published.
    """
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    a = json.loads((root / "artifacts/audit/gated_condv4_freshreliability_minagg065.json")
                   .read_text("utf-8"))
    b = json.loads((root / "artifacts/audit/gated_condv4_freshreliability_minagg063.json")
                   .read_text("utf-8"))
    assert sorted(a["allowed_card_ids"]) == sorted(b["allowed_card_ids"])
    assert len(a["allowed_card_ids"]) == 8
    for k in ("labeled_pairs", "decided_checks", "false_penalty_rate_unweighted",
              "false_penalty_rate_weighted"):
        assert a[k] == b[k], (k, a[k], b[k])
    assert a["labeled_pairs"] == 2555 and a["decided_checks"] == 3907
    assert round(a["false_penalty_rate_unweighted"], 5) == 0.22294


def test_a_failed_program_carries_every_aggregated_key():
    """The repair path compares candidates on `admitted`; a candidate that is an invalid regex used to
    return a dict WITHOUT that key and crashed a multi-hour k=16 run with KeyError. A failed rollout is
    a first-class measurement, so it must be schema-complete."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "p62b", Path(__file__).resolve().parents[1] / "scripts" / "p62b_program_spread.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class A:
        level_mode = "both"
        corpus_token_subsample = 50
        max_pattern_len = 120
        min_example_hit = 1.0
        min_heldout_hit = 0.5
        max_corpus_fire = 0.05
        min_corpus_fire = 0.002
        require_heldout = True
        max_minimal_fire = 0.10

    card = {"targets": ["ginn ech gutt"], "heldout": ["eng gutt Léisung"], "minimals": ["gutt"]}
    required = {"ok", "admitted", "reward_binary", "reward_graded", "pattern", "why",
                "example_hit", "heldout_hit", "heldout_n", "pattern_len"}
    res = mod.score_candidate("(", card, ["eng gutt Léisung"], A())
    assert res["ok"] is False and res["admitted"] is False
    assert required <= set(res), sorted(required - set(res))
    good = mod.score_candidate("gutt", card, ["eng gutt Léisung"], A())
    assert required <= set(good), sorted(required - set(good))
    # the repair comparator must tolerate a broken candidate instead of raising
    assert (res.get("admitted", False), res.get("example_hit") or 0.0,
            res.get("reward_graded", 0.0)) <= (good.get("admitted", False),
                                               good.get("example_hit") or 0.0,
                                               good.get("reward_graded", 0.0))


