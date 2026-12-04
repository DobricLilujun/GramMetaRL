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

import collections
import json
import re
from functools import lru_cache
from pathlib import Path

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
       "nëmmen", "dowéinst", "doher", "dono", "direkt", "wéinst", "iwwert",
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


# POS-lite's FINITE class is a closed list of auxiliaries and modals, which is why 36% of the
# pairs its own rules govern are instrument blind (measured in the POS-lite card audit). Content
# verbs are recoverable from a frame, not from a dictionary: in a V2 language the token right after
# a clause-initial subject pronoun sits in a verbal position. Inducing this way is unsupervised (no
# labels involved), but it must be induced on the FIT HALF only when a rule is certified on the
# held-out half, and the lexicon is written to disk for human audit.
EXTRA_FINITE: set[str] = set()
LOADED_LEXICON: str | None = None
_LEXICON_PATH = Path(__file__).resolve().parents[1] / "data" / "rules" / "poslite_verb_lexicon.json"


def load_shipped_lexicon(path: Path | None = None) -> int:
    """Load the frame-induced verb lexicon that `scripts/poslite_lexicon_ab.py` selected on the
    held-out table. Called on import so the probe, the validator and the reward path cannot score
    the same card with different instruments; the provenance is recorded in LOADED_LEXICON and
    every artifact should echo it."""
    global LOADED_LEXICON
    p = path or _LEXICON_PATH
    if not p.exists():
        return 0
    raw = json.loads(p.read_text("utf-8"))
    lex = raw.get("lexicon", {}) if isinstance(raw, dict) else raw
    EXTRA_FINITE.clear()
    EXTRA_FINITE.update(lex)
    LOADED_LEXICON = f"{p.name}:{raw.get('variant', 'ad-hoc')}:{len(lex)}"
    return len(lex)
_SUBJECT_PRON = {"hien", "si", "ech", "mir", "se", "hat", "hie", "du", "dir", "em", "et", "een"}
_VERB_TAIL = ("t", "en", "chen", "eren")


_FIN_SUF = ("éiert", "eiert", "éieren", "eieren", "st", "en", "t", "s")


def verb_stem(tok: str) -> tuple[str | None, str | None]:
    """Strip a finite ending, longest first, keeping a usable stem (>= 4 chars). Decidable and
    corpus-internal: it needs no dictionary, only the observation that Luxembourgish finite forms
    carry a small closed set of endings."""
    for suf in _FIN_SUF:
        if tok.endswith(suf) and len(tok) - len(suf) >= 4:
            return tok[: -len(suf)], suf
    return None, None


def induce_verb_lexicon(texts: list[str], min_neg: int = 2, min_pron: int = 8,
                        max_types: int = 2000) -> dict[str, dict[str, int]]:
    """Induce finite verb forms from two frames, and keep the frames APART because they have very
    different precision:

      VERB | net            high precision (sentential negation follows the finite verb)
      pronoun | VERB        lower precision: an adverb or preposition can sit after a subject

    A candidate is kept when the high-precision frame supports it (>= min_neg) or the pronoun frame
    supports it strongly (>= min_pron). `net_neg` is the trustworthy count and is what the audit
    script prints; `pron` alone admitting a token is the junk channel (measured: 'direkt',
    'winst', 'iwwert' entered through it)."""
    negc: dict[str, int] = {}
    pronc: dict[str, int] = {}
    detc: dict[str, int] = {}   # nominal frame: right after a determiner/possessive/preposition/numeral
    # Two disqualifier channels, added because the three frames above still admit junk (measured on
    # the SHIPPED 32-type lexicon: 7 of 32 are not verbs - iwwerhaapt, absolut, absolutt, firwat,
    # cotisatiounen, participanten, entitéiten).
    #   after_fin : token directly follows a CLOSED-class finite verb ("ass absolutt", "war
    #               iwwerhaapt") -> adjective/adverb/participle wearing a verb ending.
    #   subj_after: token directly precedes a subject pronoun, the V2 slot a finite verb occupies.
    #   stem_det  : the token's stem is itself governed by a determiner somewhere in the corpus,
    #               which is what a plural -en noun looks like (den cotisatiounen / der entitéit).
    afterfin: dict[str, int] = {}
    subjafter: dict[str, int] = {}
    # NOTE: an adjective-before channel was attempted and dropped: poslite has no ADJ closed class,
    # and inventing one from a word list would move the noise from FINITE into ADJ.
    vocab_detbefore: dict[str, int] = {}

    def ok(w: str) -> bool:
        return (len(w) > 3 and w.endswith(_VERB_TAIL) and w not in DET and w not in POSS
                and w not in ADP and w not in PRON and w not in CONJ_SUB and w not in ADV
                and w not in COMP and w not in NEG and w not in NUM)

    for t in texts:
        toks = [x.rstrip(",.;:!?") for x in split_tokens(t)]
        for i in range(len(toks) - 1):
            if toks[i] in DET or toks[i] in POSS or toks[i] in ADP or toks[i] in NUM:
                vocab_detbefore[toks[i + 1]] = vocab_detbefore.get(toks[i + 1], 0) + 1
    for t in texts:
        toks = split_tokens(t)
        for i in range(len(toks) - 1):
            a = toks[i].rstrip(",.;:!?")
            b = toks[i + 1].rstrip(",.;:!?")
            # the negation frame must be tested before the `ok(b)` filter, because the frame's own
            # cue ('net') is itself in NEG and would be filtered out (measured: neg counts all zero)
            if b == "net" and ok(a):
                negc[a] = negc.get(a, 0) + 1
            # The post-verbal subject frame must be counted BEFORE the ok(b) filter, because the
            # subject (a determiner) is not itself verb-shaped: with the filter first, this counter
            # measured zero for every real verb and looked like an empty instrument (found by
            # probing one sentence where the frame obviously holds).
            if (b in DET or b in POSS or b in _SUBJECT_PRON or b in NUM) and ok(a):
                subjafter[a] = subjafter.get(a, 0) + 1
            if not ok(b):
                continue
            if a in _SUBJECT_PRON:
                pronc[b] = pronc.get(b, 0) + 1
            if a in DET or a in POSS or a in ADP or a in NUM:
                detc[b] = detc.get(b, 0) + 1
            if a in FINITE and ok(b):
                afterfin[b] = afterfin.get(b, 0) + 1
            # The post-verbal subject slot in V2 is filled by a determiner, possessive or numeral
            # far more often than by a pronoun ("huet de Gemengestroem…"), so restricting this frame
            # to _SUBJECT_PRON measured zero for every real verb - the counter looked like evidence
            # and was an empty instrument.
            if (b in DET or b in POSS or b in _SUBJECT_PRON or b in NUM) and ok(a):
                subjafter[a] = subjafter.get(a, 0) + 1
    # The nominal frame is the disqualifier: a token that appears after determiners more often
    # than in verbal positions is a noun or an adverb wearing a verb ending ('autoen', 'leit',
    # 'nemmchen'). Measured junk that entered through the pronoun frame alone: direkt, winst,
    # iwwert, deen, autoen.
    keep = {}
    for w in set(negc) | set(pronc):
        n, pr, d = negc.get(w, 0), pronc.get(w, 0), detc.get(w, 0)
        if pr + n == 0:
            continue
        st = verb_stem(w)[0]
        sd = vocab_detbefore.get(st, 0) if st else 0
        if n >= min_neg or (pr >= min_pron and pr >= 2 * d):
            keep[w] = {"neg": n, "pron": pr, "det": d,
                       "after_fin": afterfin.get(w, 0), "subj_after": subjafter.get(w, 0),
                       "stem_det": sd}
    if len(keep) > max_types:
        keep = dict(sorted(keep.items(), key=lambda kv: -(kv[1]["neg"] * 3 + kv[1]["pron"]))[:max_types])
    return keep


def set_extra_verbs(lex) -> None:
    EXTRA_FINITE.clear()
    EXTRA_FINITE.update(lex if isinstance(lex, (set, frozenset)) else set(lex))


_PUNCT_ONLY = re.compile(r"[,\.;:!?\u201e\u201c\u201d\u2018\u2019()\[\]]+")
_TRAIL_PUNCT = re.compile(r"([,\.;:!?\u201e\u201c\u201d\u2018\u2019)\]]+)$")


def index_map(text: str) -> tuple[list[str], list[str], list[int]]:
    """(original whitespace slots, normalised tokens, and for each normalised token the slot it came
    from). A rule decides positions on the normalised token stream - proclitics split, so `d’ki` is
    two slots of information - while the rewrite must happen on the ORIGINAL text, keeping
    capitalisation and the punctuation that marks clause boundaries."""
    orig = text.split()
    norm: list[str] = []
    slots: list[int] = []
    for k, t in enumerate(orig):
        pieces = split_tokens(t)
        norm.extend(pieces)
        slots.extend([k] * len(pieces))
    return orig, norm, slots


def move_word_keep_punctuation(text: str, src_norm_idx: int, dst_norm_idx: int) -> tuple[str, bool]:
    """Move the WORD at a normalised-token position to another position, leaving every punctuation
    mark and every capital where it was.

    Doing this on normalised tokens instead (the first version) silently lower-cased the whole
    sentence and dragged the comma along with the verb, so the "negative" differed from the
    original in style and clause segmentation as well as word order - three confounds in one
    operation. Here the punctuation belongs to the SLOT, not to the word."""
    orig, norm, slots = index_map(text)
    if not (0 <= src_norm_idx < len(norm)) or not (0 <= dst_norm_idx < len(norm)):
        return text, False
    if src_norm_idx == dst_norm_idx:
        return text, False
    parts = []           # (word, trailing punctuation) per original slot
    for t in orig:
        m = _TRAIL_PUNCT.search(t)
        if m and len(t) > len(m.group(1)):
            parts.append([t[: len(t) - len(m.group(1))], m.group(1)])
        elif m:
            parts.append(["", m.group(1)])
        else:
            parts.append([t, ""])
    si, di = slots[src_norm_idx], slots[dst_norm_idx]
    word = parts[si][0]
    if not word or parts[si][1]:
        # A word carrying clause-boundary punctuation must not move: its comma would either travel
        # with it (creating a boundary in a new place) or be left dangling and then get glued to the
        # neighbour, so the "negative" would differ in segmentation, not just in word order. The
        # multiset check downstream catches this, but skipping here keeps the pairs plentiful.
        return text, False
    parts[si][0] = ""
    # insert the word at the destination slot, pushing the rest right; punctuation never moves
    parts.insert(di, [word, ""])
    out = " ".join(w + q for w, q in parts if (w or q))
    out = re.sub(r"\s+([,\.;:!?\u201d\u2019)\]])", r"\1", out).strip()
    return out, out != text.strip()


def words_equal_multiset(a: str, b: str) -> bool:
    """Same WORDS (normalised, proclitics split, punctuation ignored) in a different order."""
    def words(t: str) -> list[str]:
        return [w for w in split_tokens(t) if not _PUNCT_ONLY.fullmatch(w)]

    return sorted(words(a)) == sorted(words(b))


def is_finite(tok: str) -> bool:
    return tok in FINITE or tok in EXTRA_FINITE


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
        elif t in FINITE or t in EXTRA_FINITE:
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
    """Split a token list into clause-ish spans at punctuation, then merge back any fragment that
    contains no verb.

    The merging is the point: a comma-delimited verb-less run is apposition or a list ("Creative
    professions, such as producers, or painters, are ..."), not a clause. Splitting at every comma
    put the finite verb at token 4 of its span and made verb-second measure at agreement 0.53 - a
    segmentation artifact that looked like a refuted grammar rule.
    """
    raw: list[list[int]] = []
    cur: list[int] = []
    for i, t in enumerate(tokens):
        if re.search(r"[,;:.!?]", t) or t.startswith("\u201e") or t.startswith('"'):
            cur.append(i)
            if len(cur) >= 2:
                raw.append(cur)
                cur = []
        else:
            cur.append(i)
    if cur:
        raw.append(cur)

    spans: list[list[int]] = []
    for frag in raw:
        cls = tag_tokens([tokens[i] for i in frag])
        verbless = bool(frag) and not any(c in ("FINITE", "PARTICIPLE", "INF") for c in cls)
        if spans and (verbless or len(frag) < 2):
            spans[-1].extend(frag)
        else:
            spans.append(frag)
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


# Import-time load: instrument identity must be a property of the checkout, not of the caller.
load_shipped_lexicon()
