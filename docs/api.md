# API reference

<!-- agent-hint
covers: public names, signatures, color models, helpers
source: ovos_color_parser/__init__.py, ovos_color_parser/matching.py, ovos_color_parser/models.py, ovos_color_parser/core/, ovos_color_parser/vocab/loader.py
generated: no
verify: python3 docs/check_examples.py
see: usage.md, names.md
-->

This page lists the names that you can import from `ovos_color_parser`.

## Text and names

| Signature | Result |
|---|---|
| `color_from_description(description, lang='en', strategy=MatchStrategy.DAMERAU_LEVENSHTEIN_SIMILARITY, cast_to_palette=False, fuzzy=True, gamut=GamutPolicy.CLAMP)` | one `sRGBAColor`, or `None`. See [usage.md](usage.md) |
| `palette_from_description(description, lang='en', strategy=MatchStrategy.DAMERAU_LEVENSHTEIN_SIMILARITY)` | an `sRGBAColorPalette` of the name matches |
| `extract_color_spans(text, lang='en')` | a list of `ColorSpan`. See [extract.md](extract.md) |
| `lookup_name(color, lang='en', namespace=None, nearest=False)` | the name, or `ValueError`. See [names.md](names.md) |
| `palette_names(lang='en', include_shared=True)` | the names of the color lists |
| `load_palettes(lang='en', include_shared=True)` | the lists of a locale, then `webcolors` |
| `load_locale_palettes(lang)` | the lists of a locale |
| `load_shared_palettes()` | the `webcolors` list |

## Color math

| Signature | Result |
|---|---|
| `color_distance(color_a, color_b)` | the CIEDE2000 difference |
| `srgb8_distance(rgb1, rgb2)` | the same difference for two `(r, g, b)` tuples |
| `closest_color(color, color_opts, name=None, lang='en')` | the closest option, preferring an exact name match using the given language |
| `average_colors(colors, weights=None)` | an `HLSColor` mixed in linear light. An empty list raises `ValueError` |
| `convert_K_to_RGB(colour_temperature)` | the color of a temperature from 1000 K to 40000 K. Other values raise `ValueError` |
| `get_contrasting_black_or_white(hex_code)` | black or white text color for a background, by the [YIQ](https://en.wikipedia.org/wiki/YIQ) luma |
| `is_hex_code_valid(hex_code)` | `True` for 3 or 6 hex digits, with or without one `#` |
| `rgb_to_cmyk(r, g, b, cmyk_scale=100, rgb_scale=255)` | a `(c, m, y, k)` tuple |
| `cmyk_to_rgb(c, m, y, k, cmyk_scale=100, rgb_scale=255)` | an `(r, g, b)` tuple |

`convert_K_to_RGB` uses
[Tanner Helland's approximation](http://www.tannerhelland.com/4435/convert-temperature-rgb-algorithm-code/).

```python
from ovos_color_parser import convert_K_to_RGB, get_contrasting_black_or_white, rgb_to_cmyk

print(convert_K_to_RGB(2700).r)  # 255
print(get_contrasting_black_or_white("#FFFF00").hex_str)  # #000000
print(rgb_to_cmyk(0, 0, 0))  # (0, 0, 0, 100)
```

## Gamut

| Signature | Result |
|---|---|
| `in_gamut(lin)` | `True` when each channel of a `LinearRGB` is between 0 and 1 |
| `fit_to_gamut(lin, policy=GamutPolicy.CLAMP)` | a `(LinearRGB, was_outside)` pair |

`GamutPolicy.CLAMP` clips each channel. `GamutPolicy.MAP` moves the color toward gray and keeps the hue.
`GamutPolicy.REJECT` raises `ValueError`. `LinearRGB` is in `ovos_color_parser.core`.

```python
from ovos_color_parser import GamutPolicy, fit_to_gamut
from ovos_color_parser.core import LinearRGB

fitted, was_outside = fit_to_gamut(LinearRGB(1.4, -0.1, 0.2), GamutPolicy.MAP)
print(was_outside)  # True
```

## ColorMatcher

`ColorMatcher(lang="en", color_palettes=None, object_colors=None)` finds names in a phrase.

| Signature | Result |
|---|---|
| `match_colors(description, strategy=MatchStrategy.DAMERAU_LEVENSHTEIN_SIMILARITY, fuzzy=False)` | pairs of color and weight, from the lists of the instance |
| `match_objects(description, strategy=MatchStrategy.DAMERAU_LEVENSHTEIN_SIMILARITY)` | the same, from the object names |
| `match_color_automaton(description, lang='en', strategy=MatchStrategy.DAMERAU_LEVENSHTEIN_SIMILARITY, fuzzy=False)` | class method, with a cache per language |
| `match_object_automaton(description, lang='en', strategy=MatchStrategy.DAMERAU_LEVENSHTEIN_SIMILARITY)` | class method for object names |

With `fuzzy=True`, the fuzzy matches join the exact matches.

## Color models

| Class | Fields |
|---|---|
| `sRGBAColor` | `r`, `g`, `b`, `a`, `name`, `description` |
| `HSVColor` | `h`, `s`, `v`, `name`, `description` |
| `HLSColor` | `h`, `l`, `s`, `name`, `description` |
| `SpectralColor` | `wavelen_nm_min`, `wavelen_nm_max`, `hex_approximation`, `hue_approximation`, `name` |
| `HueRange` | `min_hue_approximation`, `max_hue_approximation`, `name`, `hex_approximation` |
| `ColorTerm` | `name`, `hue`, `hex_approximation` |
| `LanguageColorVocabulary` | `terms` |
| `sRGBAColorPalette` | `colors` |
| `HSVColorPalette` | `colors` |
| `HLSColorPalette` | `colors` |
| `SpectralColorPalette` | `colors` |
| `ColorSpan` | `start`, `end`, `surface`, `hex`, `name` |

- `r`, `g`, `b` and `a` go from 0 to 255. A hue goes from 0 to 360.
  `s`, `v` and `l` go from 0 to 1. A value outside its range raises `ValueError`.
- `sRGBAColor.from_hex_str` reads 3, 4, 6 or 8 hex digits.
  The 4 and 8 digit forms carry alpha ([CSS Color 4](https://www.w3.org/TR/css-color-4/), section 5.2).
- `hex_str` is `#RRGGBB` and has no alpha. `HSVColor` and `HLSColor` have no alpha.
- `sRGBAColor`, `HSVColor` and `HLSColor` convert to each other with `as_rgb`, `as_hsv` and `as_hls`.
- A palette converts all its colors in the same way.
- A `ColorTerm` with only a hex code gets a hue range of 15 degrees on each side.

```python
from ovos_color_parser import sRGBAColor

color = sRGBAColor.from_hex_str("#1DA2DF")
print(color.r, color.g, color.b, color.a)  # 29 162 223 255
print(color.as_hls, color.as_hsv)
```

## Spectral colors

A `SpectralColor` is a range of wavelengths in nanometers.
`as_spectral_color` gives one from an RGB, HSV or HLS color, from its hue.

- `wavelen` is the middle of the range.
- `is_visible` is `True` when `wavelen` is between `VISIBLE_MIN_NM` (380) and `VISIBLE_MAX_NM` (750).
- The infrared, microwave and radio bands have a black placeholder color.
  The ultraviolet, X-ray and gamma bands have a white one. Check `is_visible` first.
- `HueRange.sample(steps=5)` returns an `HSVColorPalette` of fully saturated hues from the range.

`color_from_description` does not read a wavelength such as "520 nanometres".

You can import these term sets from `ovos_color_parser`:

- `NewtonSpectralColorTerms`
- `ISCCNBSSpectralColorTerms`, which maps hues to wavelengths
- `EnglishColorTerms`, basic English words with their hue ranges

`ovos_color_parser.models` also has `MalacaraSpectralColorTerms`, `CRCHandbookSpectralColorTerms`,
`IRSpectralColors`, `UVSpectralColors`, `ElectroMagneticSpectrum` and `OtjihereroColorTerms`.
For the Otjiherero terms, the code names this source:
<https://www.nature.com/articles/s41599-022-01045-3>.

---
[← Own lists and new languages](extending.md) · [Home](index.md)
