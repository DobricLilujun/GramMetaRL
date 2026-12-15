"""Pin the source-only admission fix and the matching scorer's fail-safe."""
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import p62b_program_spread as probe


def args():
    return SimpleNamespace(level_mode="sentence", min_corpus_fire=0.002, max_corpus_fire=0.20,
                           min_example_hit=1.0, min_source_coverage=0.5, min_heldout_hit=0.5,
                           require_heldout=True, max_minimal_fire=0.10, max_pattern_len=120)


def test_source_has_no_second_heldout_requirement():
    card = dict(targets=["ech si bei him", "si kommen"], heldout=[], minimals=["ouni hien"])
    corpus = ["ech si bei him"] + ["gudde Moien"] * 9
    source = probe.score_candidate(r"\bbei\b", dict(card, positive_axis="source-cue"), corpus, args())
    assert source["admitted"] and source["heldout_hit"] is None
    old = probe.score_candidate(r"\bbei\b", dict(card, targets=["ech si bei him"]), corpus, args())
    assert not old["admitted"] and "no held-out positives" in old["why"]


def test_paired_score_captures_timeout(monkeypatch):
    def timeout(*_args):
        raise TimeoutError
    monkeypatch.setattr(probe, "score_candidate", timeout)
    out = probe.score_paired("a", {}, [], args())
    assert not out["admitted"] and out["why"] == "paired scorer deadline"
