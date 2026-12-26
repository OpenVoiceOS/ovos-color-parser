# Parse a color description

<!-- agent-hint
covers: color_from_description, palette_from_description, its steps, arguments and limits
source: ovos_color_parser/matching.py, ovos_color_parser/match/automaton.py, ovos_color_parser/core/gamut.py
generated: no
verify: python3 docs/check_examples.py
see: keywords.md, extract.md
-->

`color_from_description` takes a phrase and returns one color.
This page gives its steps, its arguments and its limits.

```python
from ovos_color_parser import color_from_description

color = color_from_description("muted warm gray", lang="en")
if color:
    print(color.hex_str, color.r, color.g, color.b, color.a)
    print(color.name)  # the description in title case
```

The function returns an `sRGBAColor`, or `None` when no name matches.
A language with no locale data also gives `None`.

## Steps

1. **Names.** The parser finds each name of the locale's word lists in the phrase.
   `object_colors.json` adds names of things, such as "carrot", when the locale has that file.
2. **Mix.** It takes a weighted average of all matches in linear light.
3. **Modifier words.** It applies the words of [keywords.md](keywords.md) to the average.

An exact match needs a whole word or a whole group of words.
"red" matches in "dark red", but not in "shredded".
Letter case does not matter, except for the Turkish and Azerbaijani letters "ı" and "İ" and the German letter "ß".
A capital "I" does not match "ı": "KIRMIZI" does not match "kırmızı".
A capital "İ" before another letter, such as in "YEŞİL", stops an exact match.
The capital form "WEISS" does not match "weiß".
See [issue #150](https://github.com/OpenVoiceOS/ovos-color-parser/issues/150).
In names and in the phrase, hyphens and underscores count as spaces.

An exact match has a weight equal to the number of characters in the name of its list entry.
A hex code that several lists hold gives a match for each different name. With `fuzzy=False`, it gives a match for each list.
Thus "green" can weigh more in total than the longer name "moss green".
A name that only `object_colors.json` holds counts two times.
When `object_colors.json` and the first color list that has the name give different hex codes, the parser mixes both colors.
"carrot" in English is such a name.

## Fuzzy matching

`fuzzy=True` is the default. The parser then also compares each name of the locale with the whole phrase.
A fuzzy match has a weight between 0 and 1.
Names of one or two characters match only exactly.

With `fuzzy=False`, only exact whole-word matches count.
Each color name then gives one hex code, from the first color list that has the name.
`object_colors.json` can add a second hex code for the same name.
This mode does less work, because it does not compare every name.

The `strategy` argument is a `MatchStrategy` from `ovos_utils.parse`.
It scores the fuzzy matches. The default is `DAMERAU_LEVENSHTEIN_SIMILARITY`.

## Get a color from the lists

The mix can be a color that no list holds.
`cast_to_palette=True` returns one of the matched entries instead.

```python
from ovos_color_parser import color_from_description

color = color_from_description("red", cast_to_palette=True)
print(color.name, color.hex_str)  # Red #FF0000
```

An entry with a name equal to the whole phrase wins.
The lists are searched in [priority order](names.md#color-lists), and the first entry wins.
When no entry has that name, the entry closest to the mixed color wins.
The result is the entry itself, so modifier words change only which entry is closest.

## Get all matches

`palette_from_description` returns every color name match as an `sRGBAColorPalette`.
It uses fuzzy matching. It does not apply modifier words.

```python
from ovos_color_parser import palette_from_description

for color in palette_from_description("navy blue").colors:
    print(color.name, color.hex_str)
```

## Limits

- **Chinese and Japanese without spaces.** An exact color name or a modifier word matches only between spaces or punctuation.
  The fuzzy comparison finds a name only when the phrase is almost equal to it.
  Use [`extract_color_spans`](extract.md) to find names in running text.
  See [issue #152](https://github.com/OpenVoiceOS/ovos-color-parser/issues/152).
- **Hindi.** A vowel sign counts as the end of a word.
  The name "नील" (indigo) thus also matches inside "नीला" (blue), and the parser mixes both colors.
  See [issue #151](https://github.com/OpenVoiceOS/ovos-color-parser/issues/151).
- **`gamut` has no effect.** The parser computes the result in 8-bit sRGB, which is always inside the gamut.
  `color_from_description` returns the same color for each `GamutPolicy`.
  For a color outside the gamut, use [`fit_to_gamut`](api.md#gamut).
- **No check of meaning.** The parser mixes the names that it matches.
  A phrase for an [impossible color](https://en.wikipedia.org/wiki/Impossible_color) still gives a result.

---
[Home](index.md) · [Next →](keywords.md)
