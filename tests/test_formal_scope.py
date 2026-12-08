r"""The card-level formal certificates must respect the SCOPE of each constraint.

The runtime verifier decides an anchored pattern like ^(dat|d')$ token-wise: the sentence satisfies
it if SOME token matches. Intersecting the per-token languages of two constraints of one card asks a
different question ("is there ONE token that is both"), and doing so manufactured two false
'provably unsatisfiable' certificates that the production verifier contradicts on real corpus
sentences. These tests pin the corrected contract:

  * the formal layer resolves `level` exactly like the verifier (shared infer_level);
  * token-scoped constraints never get a card-level satisfiability/unsatisfiability certificate by
    intersecting per-token languages; a token_only card is proved satisfiable by concatenating one
    witness per constraint;
  * a constraint value that is source code, not a pattern, is reported as such instead of being
    compiled into a dead language and certified unsatisfiable.
"""
from pathlib import Path
import re as _re

from grammetarl.cards import load_cards
from grammetarl.formal.card_analysis import analyze_cards, build_alphabet
from grammetarl.formal.regex_dfa import infer_level
from grammetarl.schema import MBGCard

ALPHA = build_alphabet([Path("data/external/pairs_en_lb.jsonl")], max_chars=60)


def _card(cid: str, patterns: list[str]) -> MBGCard:
    template = next(c for c in load_cards("data/rules/mbg_cards_condv4.jsonl")
                    if c.id == "LB_9789dfb15623")
    data = template.model_dump()
    data["id"] = cid
    data["statement"] = f"synthetic scope probe {cid}"
    data["output_constraints"] = [
        {"kind": "must_include_regex", "value": p, "negate": False,
         "description": f"scope probe constraint {i}"} for i, p in enumerate(patterns)
    ]
    data["applicability"] = []
    return MBGCard.model_validate(data)


def test_formal_level_resolution_matches_the_verifier():
    """`^(dat|d')$` is a word-form inventory: the verifier matches it token-wise, so must we."""
    card = _card("LB_SCOPE_a", ["^(dat|d')$", "^(deem|dem)$"])
    res = analyze_cards([card], ALPHA)
    levels = {f["level"] for f in res["facts"]}
    assert levels == {"token"}, levels
    for p in ("^(dat|d')$", "^(deem|dem)$"):
        assert infer_level(p) == "token"
    # and the scope split says so explicitly
    assert card.id in res["obligation_scope"]["token_only_cards"]


def test_two_token_constraints_are_not_intersected_as_one_token():
    """Individually satisfiable word-form constraints are jointly satisfiable in a sentence.

    This is the exact shape of the two cards that section 26 certified as 'no translation can
    satisfy them' while the deployed verifier returns `satisfied` on real sentences.
    """
    card = _card("LB_SCOPE_b", ["^(déi|d')$", "^(deenen|den)$"])
    res = analyze_cards([card], ALPHA)
    per_constraint = [f for f in res["facts"] if f["kind"] == "must_include_regex"]
    assert all(f["status"] == "ok" for f in per_constraint), per_constraint
    unsat = {u["card_id"] for u in res["unsatisfiable_cards"]}
    assert card.id not in unsat, "per-token languages must not be intersected into a card verdict"
    assert card.id in res["card_certificates_withheld_for_scope"]
    # a token_only card can still be PROVED satisfiable, with a real joined witness
    wit = res["obligation_scope"]["token_only_satisfiable_witnesses"].get(card.id)
    assert wit, wit
    # which alternative the witness picks is the automaton's choice; what must hold is that the
    # joined sentence is decided token-wise by EVERY constraint of the card
    for pat in ("^(déi|d')$", "^(deenen|den)$"):
        assert any(_re.search(pat, tok) for tok in wit.split()), (pat, wit)


def test_mixed_scope_gets_no_card_certificate():
    card = _card("LB_SCOPE_c", ["^(dat|d')$", "well .* ass"])
    res = analyze_cards([card], ALPHA)
    assert card.id in res["obligation_scope"]["mixed_scope_cards_withheld"]
    assert card.id in res["card_certificates_withheld_for_scope"]
    assert card.id not in {u["card_id"] for u in res["unsatisfiable_cards"]}


def test_a_code_predicate_value_is_reported_as_a_data_defect_not_a_dead_pattern():
    """`adjective_suffix == '-em'` was compiled as a literal, came back `dead`, and condemned the
    card. The defect is that the value is not a pattern at all."""
    card = _card("LB_SCOPE_d", ["adjective_suffix == '-em'"])
    res = analyze_cards([card], ALPHA)
    facts = [f for f in res["facts"] if f["kind"] == "must_include_regex"]
    assert facts and facts[0]["status"] == "out_of_fragment"
    assert facts[0]["reason"] == "value is a code predicate, not a regex pattern"
    assert card.id not in {u["card_id"] for u in res["unsatisfiable_cards"]}


def test_the_shipped_condv4_set_contains_no_sound_unsatisfiability_certificate():
    """Measured correction: the three cards removed from the reward path in section 26-27 were

    two scope artifacts and one non-pattern value. With the scope model fixed, zero cards carry a
    sound 'obligation unsatisfiable' certificate - which does NOT undo their removal from the
    reward set, because that removal is justified by the measured professional-penalty rate.
    """
    cards = load_cards("data/rules/mbg_cards_condv4.jsonl")
    res = analyze_cards(cards, ALPHA)
    assert res["unsatisfiable_cards"] == [], res["unsatisfiable_cards"]
    withheld = set(res["card_certificates_withheld_for_scope"])
    assert {"LB_37643acfef1c", "LB_b6ca111c6511"} <= withheld
