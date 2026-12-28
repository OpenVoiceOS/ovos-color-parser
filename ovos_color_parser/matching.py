import json
import math
import os.path
import re
import threading
from dataclasses import dataclass
from functools import lru_cache
from typing import List, Optional, Dict, Tuple, Iterable

from ovos_utils.log import LOG
from ovos_utils.parse import fuzzy_match, MatchStrategy

from ovos_color_parser.core import (srgb8_to_linear, linear_to_srgb8, blend_linear,
                                    GamutPolicy, fit_to_gamut, srgb8_distance)
from ovos_color_parser.match import SubstringMatcher
from ovos_color_parser.match.automaton import _word_flags
from ovos_color_parser.models import Color, sRGBAColor, HLSColor, sRGBAColorPalette
from ovos_color_parser.vocab import (iter_color_dicts, load_palettes, palette_names)
from ovos_color_parser.vocab.loader import _resolve_lang_dir


def color_distance(color_a: Color, color_b: Color) -> float:
    if not isinstance(color_a, sRGBAColor):
        color_a = color_a.as_rgb
    if not isinstance(color_b, sRGBAColor):
        color_b = color_b.as_rgb
    return srgb8_distance((color_a.r, color_a.g, color_a.b),
                          (color_b.r, color_b.g, color_b.b))


def closest_color(color: Color, color_opts: List[Color],
                  name: Optional[str] = None, lang: str = "en") -> Color:
    """The option nearest to ``color``.

    With ``name``, the first whole-name match using the case rules of ``lang``
    wins before any distance is compared. The options come in palette priority
    order, so the common palette's entry for a name wins, as in ``lookup_name``.
    """
    if name is not None:
        for c in color_opts:
            if c.name and _norm(c.name, lang) == _norm(name, lang):
                return c if isinstance(c, sRGBAColor) else c.as_rgb
    color_opts = [c if isinstance(c, sRGBAColor) else c.as_rgb for c in color_opts]
    scores = {c: color_distance(color, c) for c in color_opts}
    return min(scores, key=lambda k: scores[k])


def _load_color_json(lang: str) -> Iterable[Dict[str, str]]:
    """Locale color dicts, cached. Delegates to the vocab loader (kept as a thin
    wrapper for backward compatibility)."""
    return iter_color_dicts(lang)


def lookup_name(color: Color, lang: str = "en",
                namespace: Optional[str] = None, nearest: bool = False) -> str:
    """Name ``color`` from the known vocabularies.

    - ``namespace`` restricts the lookup to a single palette (e.g. ``"webcolors"``,
      ``"RAL_classic"``) instead of searching all of them.
    - Resolution order is deterministic (common palettes before niche catalogs),
      so the same hex always yields the same name.
    - With ``nearest=True`` an exact-miss falls back to the perceptually closest
      named color in scope instead of raising.

    Raises ``ValueError`` if nothing matches and ``nearest`` is False.
    """
    if not isinstance(color, sRGBAColor):
        color = color.as_rgb
    palettes = load_palettes(lang)
    if namespace is not None:
        if namespace not in palettes:
            raise ValueError(f"unknown color namespace: {namespace!r}. "
                             f"available: {palette_names(lang)}")
        palettes = {namespace: palettes[namespace]}

    for colorlist in palettes.values():
        if color.hex_str in colorlist:
            return colorlist[color.hex_str]

    if nearest:
        best_name, best_dist = None, None
        for colorlist in palettes.values():
            for hex_str, name in colorlist.items():
                try:
                    d = color_distance(color, sRGBAColor.from_hex_str(hex_str))
                except ValueError:
                    continue
                if best_dist is None or d < best_dist:
                    best_name, best_dist = name, d
        if best_name is not None:
            return best_name
    raise ValueError("Unnamed color")


# Arabic short vowels and other tashkeel are optional diacritics: the same word
# is written with or without them ("أَحْمَر" and "أحمر" are the same word). They
# occupy dedicated Arabic-script code points that never appear in other scripts,
# so removing them makes matching diacritic-insensitive without affecting any
# other language. Tatweel (kashida) is a purely cosmetic letter-stretching
# character and is dropped for the same reason.
_ARABIC_DIACRITICS = re.compile(
    "[ؐ-ًؚ-ٰٟۖ-ۜ۟-۪ۨ-ۭ࣓-ࣿـ]"
)


def _strip_arabic_diacritics(k: str) -> str:
    return _ARABIC_DIACRITICS.sub("", k)


def _fold_case(text: str, lang: str) -> str:
    """Fold case for matching, keeping dotted and dotless I distinct."""
    if lang and lang.lower().replace("_", "-").split("-", 1)[0] in ("tr", "az"):
        # A dotted capital I can also be written as I plus a combining dot.
        text = text.replace("I\u0307", "i").replace("İ", "i").replace("I", "ı")
    return text.casefold()


def _clean_name(text: str) -> str:
    """Drop Arabic diacritics, normalize separators and trim punctuation."""
    return _strip_arabic_diacritics(text).replace("-", " ").replace("_", " ").strip(" ,.!\n:;")


def _norm(k: str, lang: str = "en") -> str:
    return _fold_case(_clean_name(k), lang)


_DEFAULT_STRATEGY = MatchStrategy.DAMERAU_LEVENSHTEIN_SIMILARITY
_MIN_SCORE = 0.15  # discard weak name matches below this similarity
_MIN_FUZZY_LEN = 3  # names shorter than this are matched exactly, never fuzzily


def _build_automaton(color_dicts: Iterable[Dict[str, str]], lang: str) -> SubstringMatcher:
    automaton = SubstringMatcher()
    for colorlist in color_dicts:
        for hex_str, name in colorlist.items():
            automaton.add_word(_norm(name, lang), hex_str)
    if len(automaton):
        automaton.make_automaton()
    return automaton


def _hits(automaton: SubstringMatcher, description: str, lang: str) -> List[str]:
    # an automaton built from an empty wordlist is never made, so guard on len
    if len(automaton) == 0:
        return []
    return [hex_str for _, hex_str in automaton.iter(_norm(description, lang))]


def _specificity(name: str) -> float:
    """Weight an exact match by how specific its name is: a longer, multi-word
    name ("moss green") describes the intent more precisely than a short generic
    one ("green"), so it should dominate the blend. Scoring by name length also
    means a real match no longer washes out on long input, unlike comparing the
    name against the whole sentence."""
    # Case folding can expand a single letter (ß to ss). Keep its original weight.
    return float(max(1, len(_clean_name(name))))


def _exact_color_matches(color_dicts: List[Dict[str, str]], automaton: SubstringMatcher,
                         description: str, lang: str) -> List[Tuple[HLSColor, float]]:
    # word-boundary spotting already guarantees each hit is a real, whole-word
    # occurrence, so matches are weighted by specificity rather than re-scored
    hits = _hits(automaton, description, lang)
    out = []
    for color_dict in color_dicts:
        for hex_str in hits:
            if hex_str not in color_dict:
                continue
            name = color_dict[hex_str]
            out.append((HLSColor.from_hex_str(hex_str, name=name), _specificity(name)))
    return out


def _fuzzy_color_matches(color_dicts: List[Dict[str, str]], description: str,
                         strategy: MatchStrategy, lang: str) -> List[Tuple[HLSColor, float]]:
    """Similarity scan that also catches compound names an exact spotter misses
    (e.g. "dunkles rot" ~ "dunkelrot").

    A cheap token-set gate rejects most names before the more expensive
    edit-distance score is computed, so this stays bounded in practice.
    """
    out = []
    norm_desc = _norm(description, lang)
    for color_dict in color_dicts:
        for hex_str, name in color_dict.items():
            norm_name = _norm(name, lang)
            # very short names (e.g. the two-letter دم "blood") fuzzy-match almost
            # any word that contains them; edit distance is meaningless at that
            # length, and exact word-boundary spotting already covers them
            if len(norm_name) < _MIN_FUZZY_LEN:
                continue
            gate = fuzzy_match(norm_name, norm_desc, strategy=MatchStrategy.TOKEN_SET_RATIO)
            if gate < 0.8:
                continue
            s = fuzzy_match(norm_name, norm_desc, strategy=strategy)
            if s >= _MIN_SCORE:
                try:
                    out.append((HLSColor.from_hex_str(hex_str, name=name), s))
                except ValueError:
                    pass
    return out


def _merge_matches(*groups: List[Tuple[HLSColor, float]]) -> List[Tuple[HLSColor, float]]:
    """Union matches from several passes, keeping the highest score per
    (hex, name) so the exact and fuzzy passes don't double-count a color."""
    best: Dict[Tuple[str, Optional[str]], Tuple[HLSColor, float]] = {}
    for group in groups:
        for color, score in group:
            key = (color.hex_str, color.name)
            if key not in best or score > best[key][1]:
                best[key] = (color, score)
    return list(best.values())


def _object_matches(obj_dict: Dict[str, str], automaton: SubstringMatcher,
                    description: str, lang: str) -> List[Tuple[HLSColor, float]]:
    out = []
    for hex_s in _hits(automaton, description, lang):
        if hex_s not in obj_dict:
            continue
        name = obj_dict[hex_s]
        out.append((HLSColor.from_hex_str(hex_s, name=name), _specificity(name)))
    return out


class ColorMatcher:
    """Spots color and object names in free text.

    Can be used statically (``ColorMatcher.match_color_automaton(...)``, backed by
    a per-language global cache) or instantiated with a fixed language — or with
    custom vocabularies — for isolated, injectable matching::

        matcher = ColorMatcher("en")
        matcher.match_colors("moss green")
        ColorMatcher("xx", color_palettes=[{"#FF0000": "rood"}]).match_colors("rood")

    Matching is exact-first: the substring automaton is the fast path, and the
    costlier fuzzy scan runs only when exact spotting finds nothing.
    """

    _color_automatons: Dict[str, SubstringMatcher] = {}
    _object_automatons: Dict[str, SubstringMatcher] = {}
    __lock = threading.Lock()

    def __init__(self, lang: str = "en",
                 color_palettes: Optional[Iterable[Dict[str, str]]] = None,
                 object_colors: Optional[Dict[str, str]] = None) -> None:
        self.lang = lang
        self._color_dicts = (list(color_palettes) if color_palettes is not None
                             else list(iter_color_dicts(lang)))
        self._object_dict = (dict(object_colors) if object_colors is not None
                             else self._get_object_colors(lang))
        self._color_automaton = _build_automaton(self._color_dicts, lang)
        self._object_automaton = _build_automaton([self._object_dict], lang)

    def match_colors(self, description: str,
                     strategy: MatchStrategy = _DEFAULT_STRATEGY,
                     fuzzy: bool = False) -> List[Tuple[HLSColor, float]]:
        exact = _exact_color_matches(self._color_dicts, self._color_automaton,
                                     description, self.lang)
        if not fuzzy:
            return exact
        return _merge_matches(exact, _fuzzy_color_matches(self._color_dicts, description, strategy, self.lang))

    def match_objects(self, description: str,
                      strategy: MatchStrategy = _DEFAULT_STRATEGY) -> List[Tuple[HLSColor, float]]:
        return _object_matches(self._object_dict, self._object_automaton, description, self.lang)

    @staticmethod
    def _get_object_colors(lang: str) -> Dict[str, str]:
        res_dir = _resolve_lang_dir(lang)
        if not res_dir:
            return {}
        path = f"{res_dir}/object_colors.json"
        if not os.path.isfile(path):
            return {}
        with open(path) as f:
            return json.load(f)

    @classmethod
    def load_color_automaton(cls, lang: str) -> SubstringMatcher:
        with cls.__lock:
            if lang not in cls._color_automatons:
                cls._color_automatons[lang] = _build_automaton(iter_color_dicts(lang), lang)
        return cls._color_automatons[lang]

    @classmethod
    def load_object_automaton(cls, lang: str) -> SubstringMatcher:
        with cls.__lock:
            if lang not in cls._object_automatons:
                cls._object_automatons[lang] = _build_automaton([cls._get_object_colors(lang)], lang)
        return cls._object_automatons[lang]

    @staticmethod
    def match_automaton(automaton, description, lang: str = "en") -> List[str]:
        return _hits(automaton, description, lang)

    @classmethod
    def match_color_automaton(cls, description: str, lang: str = "en",
                              strategy: MatchStrategy = _DEFAULT_STRATEGY,
                              fuzzy: bool = False) -> List[Tuple[HLSColor, float]]:
        color_dicts = list(iter_color_dicts(lang))
        exact = _exact_color_matches(color_dicts, cls.load_color_automaton(lang),
                                     description, lang)
        if not fuzzy:
            return exact
        return _merge_matches(exact, _fuzzy_color_matches(color_dicts, description, strategy, lang))

    @classmethod
    def match_object_automaton(cls, description: str, lang: str = "en",
                               strategy: MatchStrategy = _DEFAULT_STRATEGY
                               ) -> List[Tuple[HLSColor, float]]:
        return _object_matches(cls._get_object_colors(lang),
                               cls.load_object_automaton(lang), description, lang)


def _get_color_adjectives(lang: str) -> Dict[str, List[str]]:
    res_dir = _resolve_lang_dir(lang)
    if not res_dir:
        return {}
    path = f"{res_dir}/color_descriptors.json"
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        return json.load(f)


def _fit(color: sRGBAColor, gamut: GamutPolicy) -> sRGBAColor:
    """Bring ``color`` into the sRGB gamut using ``gamut`` (hue-preserving MAP,
    per-channel CLAMP, or REJECT). In-gamut colors are returned unchanged."""
    lin, _ = fit_to_gamut(srgb8_to_linear(color.r, color.g, color.b, color.a), gamut)
    r, g, b, a = linear_to_srgb8(lin)
    return sRGBAColor(r, g, b, a, name=color.name, description=color.description)


def _contains_word(text: str, word: str, word_chars: List[bool]) -> bool:
    start = text.find(word)
    while start != -1:
        end = start + len(word)
        if ((start == 0 or not word_chars[start - 1]) and
                (end == len(text) or not word_chars[end])):
            return True
        start = text.find(word, start + 1)
    return False


def _adjust_color_attributes(color: Color, description: str, adjectives: dict,
                             gamut: GamutPolicy = GamutPolicy.CLAMP, lang: str = "en") -> sRGBAColor:
    if not isinstance(color, HLSColor):
        color = color.as_hls

    # no descriptor wordlist for this locale -> nothing to adjust
    if not adjectives:
        return color.as_rgb

    # strip diacritics so a vowelled modifier ("غَامِق") matches its bare
    # descriptor entry, exactly as color names are matched
    description = _fold_case(_strip_arabic_diacritics(description), lang).strip()
    word_chars = list(_word_flags(description, underscores=True))

    def matches(key: str) -> bool:
        # match descriptor words on word boundaries so "light" fires on "light
        # blue" but not on "delight", and multi-word cues still match verbatim
        for word in adjectives.get(key, []):
            w = _fold_case(_strip_arabic_diacritics(word), lang).strip()
            if w and _contains_word(description, w, word_chars):
                return True
        return False

    # Saturation adjustments with additive/subtractive control
    if matches("very_high_saturation"):
        color.s = min(1.0, color.s + 0.2)  # Increase saturation
    elif matches("high_saturation"):
        color.s = min(1.0, color.s + 0.1)
    elif matches("low_saturation"):
        color.s = max(0.0, color.s - 0.1)
    elif matches("very_low_saturation"):
        color.s = max(0.0, color.s - 0.2)

    # Brightness adjustments with gamma-like control
    if matches("very_high_brightness"):
        color.l = min(1.0, color.l + 0.2)
    elif matches("high_brightness"):
        color.l = min(1.0, color.l + 0.1)
    elif matches("low_brightness"):
        color.l = max(0.0, color.l - 0.1)
    elif matches("very_low_brightness"):
        color.l = max(0.0, color.l - 0.2)

    color = color.as_rgb

    # Opacity adjustments (alpha channel, 0-255)
    if matches("very_high_opacity"):
        color.a = min(255, round(color.a * 1.5))
    elif matches("high_opacity"):
        color.a = min(255, round(color.a * 1.2))
    elif matches("low_opacity"):
        color.a = max(0, round(color.a * 0.7))
    elif matches("very_low_opacity"):
        color.a = max(0, round(color.a * 0.5))

    # Temperature adjustments using RGB tinting (channels are 0-255)
    if matches("very_high_temperature"):
        color.r = min(255, color.r + 26)
        color.g = max(0, color.g - 13)  # Add warmth by reducing green/blue tones
    elif matches("high_temperature"):
        color.r = min(255, color.r + 13)
    elif matches("low_temperature"):
        color.b = min(255, color.b + 13)  # Add coolness by increasing blue tones
    elif matches("very_low_temperature"):
        color.b = min(255, color.b + 26)

    return _fit(color, gamut)


@dataclass(frozen=True)
class ColorSpan:
    """A colour expression located inside a piece of text.

    ``start``/``end`` are code-point offsets into the original text (half-open,
    ``text[start:end] == surface``), so callers never need to re-tokenise to
    place the match back in context.
    """
    start: int
    end: int
    surface: str
    hex: str
    name: str


_MAX_SPAN_WORDS = 3
_HEX_RE = re.compile(r"^#?([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
_warned_bad_hex = set()

# CJK Unified Ideographs (+ extension/compatibility blocks) and the Japanese
# kana syllabaries: the scripts this package's tables use that are written
# with no space between words. Every other script in the vocabulary (Latin,
# Cyrillic, Greek, Arabic, Hebrew, Hangul...) is space-separated, so its names
# still need the word-boundary tokenizer to reject a colour word embedded
# inside a longer word ("red" inside "redirect"). Hangul is spaced by Korean
# orthography and stays on that word-token path too; an unspaced Korean
# compound ("빨강자동차", "red car" written as one run) is not
# split into words and so is not matched, the same limitation Latin scripts
# have without a token to anchor a window on.
_UNSPACED_SCRIPT_RE = re.compile(
    "^[぀-ゟ゠-ヿ㐀-䶿一-鿿豈-﫿]+$"
)

# Ideographs only (no kana): used to decide whether a one-ideograph table
# entry sits next to another ideograph. There is no CJK word segmenter here,
# so a single ideograph is treated as ambiguous only against another
# ideograph, never against kana, punctuation, Latin, digits, whitespace or a
# string edge, all of which are boundaries: "赤い車" matches "赤" because
# い (kana) follows; "赤字" does not because 字 (ideograph) follows. This
# still lets a genuine kana-suffixed word like "赤ちゃん" ("baby") match
# "赤" the same way "赤い" ("red") does -- the two are not distinguishable
# without real segmentation, and this rule does not attempt to. An entry of
# two or more ideographs has no such restriction and matches unconditionally,
# anywhere it occurs, including inside a longer compound the entry is not a
# semantic part of ("蛋白色素", "pigment protein", a biology term, yields a
# "白色" span because those two characters occur inside it).
_CJK_IDEOGRAPH_RE = re.compile("[㐀-䶿一-鿿豈-﫿]")


def _is_unspaced_script_name(name: str) -> bool:
    """Whether ``name`` is written entirely in a script with no inter-word
    whitespace, so it must be matched as a plain substring instead of via the
    token windows below (there is no token to anchor a window on)."""
    return bool(_UNSPACED_SCRIPT_RE.fullmatch(name))


def _normalize_hex(hex_str: str, lang: str) -> Optional[str]:
    """3- or 6-digit hex -> lowercase ``#rrggbb``, or None for anything else.

    A vocabulary file has been seen storing 3-digit shorthand (``#000``); the
    spec requires the full 6-digit form, so shorthand is expanded and anything
    that isn't valid hex at all is dropped rather than shipped malformed.
    """
    m = _HEX_RE.match(hex_str)
    if not m:
        key = (lang, hex_str)
        if key not in _warned_bad_hex:
            _warned_bad_hex.add(key)
            LOG.warning(f"skipping malformed hex {hex_str!r} in {lang!r} color table")
        return None
    digits = m.group(1)
    if len(digits) == 3:
        digits = "".join(c * 2 for c in digits)
    return f"#{digits.lower()}"


def _norm_substring(k: str) -> str:
    """Like :func:`_norm` but never strips leading/trailing characters.

    The substring scan below tries raw text slices of every length at a given
    start position; if a slice one character too long got trimmed back down to
    a stored key by ``str.strip``, it would report a surface that includes a
    trailing space or punctuation mark the matched name never had.
    """
    return _strip_arabic_diacritics(k).lower().replace("-", " ").replace("_", " ")


def _word_spans(text: str) -> Iterable[Tuple[int, int]]:
    """Yield whole words using offsets in the original, unnormalized text."""
    start = None
    for i, in_word in enumerate(_word_flags(text, underscores=True)):
        if in_word:
            if start is None:
                start = i
        elif start is not None:
            yield start, i
            start = None
    if start is not None:
        yield start, len(text)


def _is_word_gap(gap: str) -> bool:
    """Two tokens still form one phrase across whitespace or a hyphen/underscore
    ("off-white"), matching how :func:`_norm` folds those into the same word
    for every other lookup in this module."""
    return gap.isspace() or gap in ("-", "_")


@lru_cache(maxsize=None)
def _color_name_maps(lang: str) -> Tuple[Dict[str, Tuple[str, str]], Dict[str, Tuple[str, str]]]:
    """Normalized color name -> (hex, canonical name), split into the names
    matched via word-token windows and the names matched as raw substrings
    (see :func:`_is_unspaced_script_name`).

    Palettes are folded in :func:`iter_color_dicts` order, so the first
    palette to define a name keeps it: a common palette is never overridden by
    a niche catalog, exactly like the substring automaton.
    """
    word_map: Dict[str, Tuple[str, str]] = {}
    substring_map: Dict[str, Tuple[str, str]] = {}
    for colorlist in iter_color_dicts(lang):
        for hex_str, name in colorlist.items():
            hex_norm = _normalize_hex(hex_str, lang)
            if hex_norm is None:
                continue
            if _is_unspaced_script_name(name):
                substring_map.setdefault(_norm_substring(name), (hex_norm, name))
            else:
                word_map.setdefault(_norm(name, lang), (hex_norm, name))
    return word_map, substring_map


def _substring_spans(text: str, substring_map: Dict[str, Tuple[str, str]]) -> List[ColorSpan]:
    """Greedy longest-match-first scan for names in scripts that use no
    inter-word whitespace, so there is no token to anchor a window on.

    A one-ideograph entry is only accepted when neither neighbouring
    character is itself an ideograph (see :data:`_CJK_IDEOGRAPH_RE`); an
    entry of two or more ideographs is accepted unconditionally.
    """
    spans: List[ColorSpan] = []
    if not substring_map:
        return spans
    max_len = max(len(k) for k in substring_map)
    n = len(text)
    i = 0
    while i < n:
        for length in range(min(max_len, n - i), 0, -1):
            surface = text[i:i + length]
            hit = substring_map.get(_norm_substring(surface))
            if hit is None:
                continue
            hex_str, name = hit
            if length == 1 and _CJK_IDEOGRAPH_RE.fullmatch(name):
                prev_char = text[i - 1] if i > 0 else ""
                next_char = text[i + 1] if i + 1 < n else ""
                if _CJK_IDEOGRAPH_RE.match(prev_char) or _CJK_IDEOGRAPH_RE.match(next_char):
                    continue
            spans.append(ColorSpan(i, i + length, surface, hex_str, name))
            i += length
            break
        else:
            i += 1
    return spans


def extract_color_spans(text: str, lang: str = "en") -> List[ColorSpan]:
    """Locate every colour expression in ``text`` and return its span.

    This never fuzzy-matches: a typo'd colour name is not a colour span, only a
    name the language's colour table knows exactly (case-folded, accent-
    insensitive the same way the table itself is normalized) counts. Instead of
    scanning the whole utterance the way :func:`color_from_description` does,
    the text is tokenised with offsets and windows of one to three consecutive
    words are looked up against the vocabulary; the longest window that
    resolves wins, so a known modifier phrase ("light blue") is returned as one
    span instead of the two spans "light" and "blue" would otherwise give (even
    with extra whitespace between the words), a hyphenated table entry
    ("off-white") is one span rather than a dropped "off" and a lone "white",
    and a colour word buried inside an unrelated word ("redirect",
    "greenhouse") never matches because the lookup is against whole tokens,
    not substrings.

    Names written in a script with no inter-word whitespace (Chinese,
    Japanese kanji/kana) have no tokens to anchor a window on, so those are
    matched as plain substrings instead (see :func:`_substring_spans` for the
    one-ideograph disambiguation this requires). Hangul is spaced by Korean
    orthography and stays on the token-window path, so an unspaced Korean
    compound is not matched, the same limitation any spaced script has here.
    """
    word_map, substring_map = _color_name_maps(lang)
    spans = _substring_spans(text, substring_map)

    tokens = list(_word_spans(text))
    i = 0
    while i < len(tokens):
        max_words = min(_MAX_SPAN_WORDS, len(tokens) - i)
        for size in range(max_words, 0, -1):
            window = tokens[i:i + size]
            if any(not _is_word_gap(text[window[j][1]:window[j + 1][0]])
                   for j in range(len(window) - 1)):
                continue
            start, end = window[0][0], window[-1][1]
            surface = text[start:end]
            # a run of whitespace between words is one word-boundary, however
            # wide, so the lookup key joins the tokens with a single space
            # rather than normalizing the raw (possibly multi-space) surface
            key = _norm(" ".join(text[t[0]:t[1]] for t in window), lang)
            hit = word_map.get(key)
            if hit is not None:
                hex_str, name = hit
                spans.append(ColorSpan(start, end, surface, hex_str, name))
                i += size
                break
        else:
            i += 1
    spans.sort(key=lambda s: s.start)
    return spans


def palette_from_description(description: str, lang: str = "en",
                               strategy: MatchStrategy = MatchStrategy.DAMERAU_LEVENSHTEIN_SIMILARITY) -> sRGBAColorPalette:
    colors = [c for c, _ in ColorMatcher.match_color_automaton(description, lang, strategy, fuzzy=True)]
    #print(f"DEBUG: matched color names -> {[(_.name, _.hex_str) for _ in colors]}")
    return sRGBAColorPalette(colors=[_.as_rgb for _ in colors])


def color_from_description(description: str, lang: str = "en",
                           strategy: MatchStrategy = MatchStrategy.DAMERAU_LEVENSHTEIN_SIMILARITY,
                           cast_to_palette: bool = False,
                           fuzzy: bool = True,
                           gamut: GamutPolicy = GamutPolicy.CLAMP) -> Optional[sRGBAColor]:
    candidates: List[HLSColor] = []
    weights: List[float] = []

    # step 1 - match color db
    for color, conf in ColorMatcher.match_color_automaton(description, lang, strategy, fuzzy=fuzzy):
        candidates.append(color)
        weights.append(conf)

    # Step 2 - match object names
    for color, conf in ColorMatcher.match_object_automaton(description, lang, strategy):
        candidates.append(color)
        weights.append(conf)

    # Step 3 - select base color
    if candidates:
        c = average_colors(candidates, weights)
        # c2 = closest_color(c, candidates)
        # print(f"DEBUG: closest candidate color: {c2}:{c2.hex_str}")
    else:
        return None

    # Step 4 - match luminance/saturation keywords
    c = _adjust_color_attributes(c, description,
                                 _get_color_adjectives(lang), gamut, lang)
    c.name = description.title()

    # do not invent colors
    if cast_to_palette:
        #print(f"DEBUG: candidate colors: {[(_.name, _.hex_str) for _ in candidates]}")
        c = closest_color(c, candidates, name=description, lang=lang)
        #print(f"DEBUG: closest candidate color: {c} {c.hex_str}")

    c.description = description
    return c


def average_colors(colors: List[Color], weights: Optional[List[float]] = None) -> HLSColor:
    """Weighted mix of colors, returned as an :class:`HLSColor`.

    The mix is computed in **linear-light sRGB** (see :mod:`core.space`), which is
    how light physically combines. Averaging in gamma-encoded HLS instead darkens
    and desaturates the result — the classic "muddy blend" artefact. Named inputs
    are recorded in the description without leaking Python container internals.
    """
    if not colors:
        raise ValueError("colors must be a non-empty list")
    if weights is not None and len(weights) != len(colors):
        raise ValueError("weights must have the same length as colors")

    rgbs = [c if isinstance(c, sRGBAColor) else c.as_rgb for c in colors]
    lin = blend_linear([srgb8_to_linear(c.r, c.g, c.b, c.a) for c in rgbs], weights)
    r, g, b, a = linear_to_srgb8(lin)

    names = [c.name for c in colors if getattr(c, "name", None)]
    desc = "Weighted average of " + (", ".join(names) if names else f"{len(colors)} colors")
    return sRGBAColor(r, g, b, a, description=desc).as_hls


def convert_K_to_RGB(colour_temperature: int) -> sRGBAColor:
    """
    Taken from: http://www.tannerhelland.com/4435/convert-temperature-rgb-algorithm-code/
    Converts from K to RGB, algorithm courtesy of
    http://www.tannerhelland.com/4435/convert-temperature-rgb-algorithm-code/
    """
    # range check
    if colour_temperature < 1000 or colour_temperature > 40000:
        raise ValueError("color temperature out of range, only values between 1000 and 40000 supported")

    tmp_internal = colour_temperature / 100.0

    # red
    if tmp_internal <= 66:
        red = 255
    else:
        tmp_red = 329.698727446 * math.pow(tmp_internal - 60, -0.1332047592)
        if tmp_red < 0:
            red = 0
        elif tmp_red > 255:
            red = 255
        else:
            red = tmp_red

    # green
    if tmp_internal <= 66:
        tmp_green = 99.4708025861 * math.log(tmp_internal) - 161.1195681661
        if tmp_green < 0:
            green = 0
        elif tmp_green > 255:
            green = 255
        else:
            green = tmp_green
    else:
        tmp_green = 288.1221695283 * math.pow(tmp_internal - 60, -0.0755148492)
        if tmp_green < 0:
            green = 0
        elif tmp_green > 255:
            green = 255
        else:
            green = tmp_green

    # blue
    if tmp_internal >= 66:
        blue = 255
    elif tmp_internal <= 19:
        blue = 0
    else:
        tmp_blue = 138.5177312231 * math.log(tmp_internal - 10) - 305.0447927307
        if tmp_blue < 0:
            blue = 0
        elif tmp_blue > 255:
            blue = 255
        else:
            blue = tmp_blue

    return sRGBAColor(int(red), int(green), int(blue), description=f"{colour_temperature}K")


def get_contrasting_black_or_white(hex_code: str) -> sRGBAColor:
    """Get a contrasting black or white color for text display.

    This gets calculated based off the input color using the YIQ system.
    https://en.wikipedia.org/wiki/YIQ

    Args:
        hex_code of base color

    Returns:
        black or white as a hex_code
    """
    color = sRGBAColor.from_hex_str(hex_code)
    yiq = ((color.r * 299) + (color.g * 587) + (color.b * 114)) / 1000
    ccolor = sRGBAColor.from_hex_str("#000000", name="black") \
        if yiq > 125 else sRGBAColor.from_hex_str("#ffffff", name="white")
    return ccolor


def is_hex_code_valid(hex_code: str) -> bool:
    """Validate whether the input string is a valid 3 or 6 digit hex color code.

    One optional leading ``#``, then ASCII hex digits only: ``int(x, 16)``
    also takes spaces, signs, underscores and non-ASCII digits."""
    hex_code = hex_code.removeprefix("#")
    return len(hex_code) in (3, 6) and re.fullmatch(r"[0-9a-fA-F]+", hex_code) is not None


def rgb_to_cmyk(r, g, b, cmyk_scale=100, rgb_scale=255) -> Tuple[float, float, float, float]:
    if (r, g, b) == (0, 0, 0):
        # black
        return 0, 0, 0, cmyk_scale

    # rgb [0,255] -> cmy [0,1]
    c = 1 - r / rgb_scale
    m = 1 - g / rgb_scale
    y = 1 - b / rgb_scale

    # extract out k [0, 1]
    min_cmy = min(c, m, y)
    c = (c - min_cmy) / (1 - min_cmy)
    m = (m - min_cmy) / (1 - min_cmy)
    y = (y - min_cmy) / (1 - min_cmy)
    k = min_cmy

    # rescale to the range [0,CMYK_SCALE]
    return c * cmyk_scale, m * cmyk_scale, y * cmyk_scale, k * cmyk_scale


def cmyk_to_rgb(c, m, y, k, cmyk_scale=100, rgb_scale=255) -> Tuple[int, int, int]:
    r = rgb_scale * (1.0 - c / float(cmyk_scale)) * (1.0 - k / float(cmyk_scale))
    g = rgb_scale * (1.0 - m / float(cmyk_scale)) * (1.0 - k / float(cmyk_scale))
    b = rgb_scale * (1.0 - y / float(cmyk_scale)) * (1.0 - k / float(cmyk_scale))
    return int(r), int(g), int(b)
