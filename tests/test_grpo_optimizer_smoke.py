"""CPU checks for the reward and EOS handling of the actual GPU smoke."""
from scripts.grpo_optimizer_smoke import char_f2, first_stop, rewards_for_row


def test_char_f2_exact_empty_and_precision():
    assert char_f2("Gudde Moien", "gudde moien") == 1
    assert char_f2("", "gudde Moien") == 0
    assert char_f2("gudde Moien nonsense", "gudde Moien") < 1
    assert char_f2("a", "aaa") < 1


def test_first_stop_includes_eos_excludes_padding():
    assert first_stop([11, 7, 0, 0], {7, 8}) == 2
    assert first_stop([8, 0], {7, 8}) == 1
    assert first_stop([1, 2, 3], {7, 8}) == 3


def test_empty_translation_gets_no_grammar_reward():
    def must_not_call(*_):
        raise AssertionError("verifier should not see a blank completion")

    report = rewards_for_row({"src": "Hello", "tgt_ref": "Moien"}, "  ", [], {}, must_not_call, 0.15)
    assert report == {"mt": 0.0, "grammar": 0.0, "reward": 0.0, "verdicts": {}, "decided": 0}
