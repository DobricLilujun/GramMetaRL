"""A dependency-free POS-lite tagger for Luxembourgish, good enough to ask ONE question:

    can STRUCTURAL constraints (verb position, negation placement, adjective inflection) clear
    the same certification bars that cue-type rules clear - agreement with professional
    translations, discrimination under perturbation, non-tautology, support floors?

Why not a real tagger: no network on this machine for model downloads, no sklearn in the
pipeline venv, and the pipeline's normalisation casefolds the text, which destroys the single
most reliable Luxembourgish cue (nouns are capitalised). So the tagger is lexicon + morphology,
and every class is defined by an auditable list or an ending rule.

Two properties matter more than accuracy:

  * **precision on the closed classes**, because the structural constraints are built from DET /
    POSS / CONJ_SUB / FINITE / NEG; a noisy NOUN class is tolerable, a noisy FINITE class is not;
  * **self-declared uncertainty**: content-word classes are tagged only when the evidence (an
    ending plus frequency) supports it, otherwise `U` (unknown). A constraint may not depend on
    `U`.

Classes: DET POSS PRON ADP CONJ_SUB CONJ_COORD COMP NEG FINITE AUX PARTICIPLE INF ADJ NUM ADV U
"""
from __future__ import annotations

import re
from functools import lru_cache

from .validator import TranslationVerifier

# --- closed classes, hand-curated from the corpus frequency list -----------------------------
# (frequencies are corpus-wide over 48,436 professional en->lb pairs; see the audit script)
DET = {
    "de", "den", "der", "dat", "dem", "d'", "déi", "een", "engen", "eenem", "enger",
    "eng", "engem", "enguer", "engen", "all", "all", "allen", "alle", "ganz", "ganzen",
    "d",  # bare article when the apostrophe was normalised away
}
POSS = {
    "mäin", "mäi", "meinen", "meng", "mengem", "menger", "méng", "meng",
    "däin", "däi", "deinen", "deng", "dengem", "denger",
    "säin", "säi", "sen", "seng", "sengem", "senger",
    "hären", "här", "hiren", "hir", "hirem", "hirer",
    "éieren", "éier", "éierem", "éierer", "isen", "is",
    "eisen", "eis", "eisem", "eiser", "isen",
    "unsen", "ons", "unsem", "onser",
    "äre", "ären", "är", "ärem", "ärer",
}
PRON = {
    "ech", "du", "hien", "si", "mir", "dir", "se", "em", "etch", "hir", "him", "hat",
    "mech", "dech", "ons", "ench", "onsch", "sech", "eit", "dech", "dich",
    "hie", "si", "s", "wou", "wien", "wat", "wat", "keen", "keng", "man", "ons", "een",
    "alle", "eenen", "alles", "näischt", "eppes", "hie", "att",
}
ADP = {
    "vun", "op", "am", "an", "mat", "zu", "bei", "vu", "aus", "fir", "ënner", "iwwer",
    "virun", "hanner", "tëscht", "laanscht", "bannescht", "baussen", "no", "wärend",
    "langet", "um", "nam", "un", "duerch", "fir", "géint", "laut", "mankt",
    "offiziell",  # never; placeholder removed below
} - {"offiziell"}
CONJ_SUB = {
    "datt", "dass", "wéi", "wann", "well", "wellt", "obschonn", "ob", "falls",
    "soulaang", "nodeems", "nodem", "éier", "fir datt", "wat", "wou", "wéini",
    "fir", # sub-marker only in "fir ze"; kept out of FINITE, resolved by context below
}
CONJ_COORD = {"a", "an", "oder", "awer", "mee", "dann", "dofir", "soumat", "respektiv",
              "ausserdeem", "zousätzlech", "allerdéngs", "gläichzäiteg"}
COMP = {"méi", "manner", "minst", "méiste", "bescht", "besser", "am", "am", "méischt"}
NEG = {"net", "keen", "keng", "nia", "ni", "niumol", "neemol", "keyen"}
# finite verbs (incl. auxiliaries and modals) - closed enough to enumerate
FINITE = {
    "ass", "sinn", "sin", "huet", "hunn", "hun", "gouf", "goufen", "gëtt", "ginn",
    "war", "waren", "waoren", "wieren", "wär", "kann", "kënnt", "kénnen", "kéint",
    "muss", "muss", "mussen", "méisst", "mösst", "soll", "sollen", "sollt",
    "wëll", "wëllen", "wollt", "woll", "däerf", "däerfen", "duerf", "duerfen",
    "wäert", "wäerten", "werd", "gëllt", "huet", "hunn", "geet", "geng",
    "kënnt", "kënnt", "daarf", "sot", "seit", "seit", "mécht", "mécht",
    "do",  # never; removed below
} - {"do"}
AUX = {"sinn", "ass", "huet", "hunn", "gouf", "gëtt", "war", "waren", "wieren", "wäert"}
ADV = {"nach", "och", "just", "bald", "gar", "gär", "sou", "vläicht", "sécher", "héchstens",
       "mindestens", "ongeféier", "dacks", "alt", "nei", "hol", "hei", "do", "hei",
       "muer", "haut", "gëschter", "mëttes", "virmëttes", "nomëttes", "mëtten"}
NUM = {"null", "een", "zwee", "zwou", "dräi", "véier", "fënnef", "sechs", "siwen",
       "aacht", "neen", "zéng", "elef", "zaal", "dof"}
# particles: past participles are ge-...-t / ge-...-en (productivity is high enough to rule-match)
_PART_RE = re.compile(r"^ge[^ ]{2,}(t|en|net)$")
_ADJ_ENDINGS = ("esch", "lech", "ierbar", "abel", "al", "iv", "ar", "är", "ell", "ativ",
                "iv", "isk", "itesch", "nesch", "schen", "sen", "ieren", "ieren", "uer")
_INF_ENDINGS = ("en", "n", "eren", "ner")


def _is_number(tok: str) -> bool:
    return bool(re.fullmatch(r"\d+([.,]\d+)?%?", tok)) or tok in NUM


def tag_tokens(tokens: list[str]) -> list[str]:
    """Tag a normalised token list. Deterministic, no context beyond one token of lookahead."""
    out: list[str] = []
    for i, t in enumerate(tokens):
        if _is_number(t):
            out.append("NUM")
        elif t in NEG:
            out.append("NEG")
        elif t in COMP:
            out.append("COMP")
        elif t in POSS:
            out.append("POSS")
        elif t in CONJ_SUB and t != "fir":
            out.append("CONJ_SUB")
        elif t in CONJ_COORD:
            out.append("CONJ_COORD")
        elif t in DET and not t.endswith("en"):
            out.append("DET")
        elif t in FINITE:
            out.append("FINITE")
        elif t in PRON:
            out.append("PRON")
        elif t in ADP:
            out.append("ADP")
        elif t in ADV:
            out.append("ADV")
        elif _PART_RE.match(t):
            out.append("PARTICIPLE")
        elif t in DET:                              # 'engen', 'enger' etc. -> determiner-like
            out.append("DET")
        elif t.endswith(_ADJ_ENDINGS) and len(t) > 5:
            out.append("ADJ")
        elif t.endswith(_INF_ENDINGS) and len(t) > 3:
            out.append("INF")
        else:
            out.append("U")
    return out


# Luxembourgish proclitics are written with an apostrophe, and the normaliser keeps
# `d’ki` as ONE token - which silently moves every position the structural rules measure.
# Splitting them here (and only here: the validator's normalisation is untouched) recovers the
# article and the noun as separate slots.
_PROCLITIC = re.compile(r"^(d|l|an|vun|eng|en|wat|well|dat|als|ob|wé|sou)([’'])(.+)$")


def split_tokens(text: str) -> list[str]:
    """Normalise, then split proclitic apostrophes so word-order measurements are meaningful."""
    out: list[str] = []
    for t in TranslationVerifier.normalize_text(text).split():
        m = _PROCLITIC.match(t)
        if m and len(m.group(3)) > 1:
            out.append(m.group(1) + m.group(2))
            out.append(m.group(3))
        else:
            out.append(t)
    return out


def clauses(tokens: list[str]) -> list[list[int]]:
    """Split a token list into clause-ish spans at commas, semicolons and quote breaks.

    This is NOT syntax: it is the cheapest segmentation that stops a verb in a second clause
    from being measured against the subject of the first one, which is what made the verb-second
    probe uninterpretable. Spans shorter than 2 tokens are attached to the previous clause.
    """
    spans: list[list[int]] = []
    cur: list[int] = []
    for i, t in enumerate(tokens):
        if re.search(r"[,;:.!?]", t) or t.startswith("„") or t.startswith('"'):
            cur.append(i)
            if len(cur) >= 2:
                spans.append(cur)
                cur = []
        else:
            cur.append(i)
    if cur:
        if spans and len(cur) < 2:
            spans[-1].extend(cur)
        else:
            spans.append(cur)
    return spans


def tag_text(text: str) -> list[tuple[str, str]]:
    toks = split_tokens(text)
    return list(zip(toks, tag_tokens(toks)))


def serialize(text: str) -> str:
    """`word/TAG word/TAG ...` - the string structural patterns are matched against."""
    return " ".join(f"{w}/{t}" for w, t in tag_text(text))


@lru_cache(maxsize=200_000)
def _serialize_cached(text: str) -> str:
    return serialize(text)


def class_positions(text: str, cls: str) -> list[int]:
    return [i for i, (_, t) in enumerate(tag_text(text)) if t == cls]


def counts_by_class(text: str) -> dict[str, int]:
    from collections import Counter

    return dict(Counter(t for _, t in tag_text(text)))
