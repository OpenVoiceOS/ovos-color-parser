# OVOS Color Parser

<!-- agent-hint
covers: what the library does, how to install it, one quickstart and the links into docs/
source: ovos_color_parser/__init__.py, ovos_color_parser/matching.py, pyproject.toml, ovos_color_parser/res/
generated: no
verify: python3 docs/check_examples.py
see: docs/index.md
-->

This library changes a color description into a color object, and a color into a name.
It has word lists for 45 locales.
It uses word lists and color math, with no machine learning model and no network access.
[OpenVoiceOS](https://github.com/OpenVoiceOS) maintains it, and you can use it in any Python program.

## Install

```bash
uv pip install --prerelease=allow ovos-color-parser
```

Use the prerelease: the stable release on PyPI does not have `extract_color_spans`, which these pages describe.

## Quickstart

```python
from ovos_color_parser import color_from_description, extract_color_spans, lookup_name, sRGBAColor

# description -> a named color from the word lists
color = color_from_description("red", lang="en", cast_to_palette=True)
print(color.name, color.hex_str)  # Red #FF0000

# text -> the position of each color name
span = extract_color_spans("the car is red", lang="en")[0]
print(span.surface, span.hex)  # red #ff0000

# color -> name
print(lookup_name(sRGBAColor.from_hex_str("#FF0000"), lang="zh-CN"))  # 红色

# no match
print(color_from_description("qzxwv", lang="en"))  # None
```

Without `cast_to_palette=True`, `color_from_description` mixes all the colors that match.
It then applies modifier words such as "dark", "vivid" or "warm".

```python
from ovos_color_parser import color_from_description

color = color_from_description("very dark blue", lang="en")
print(color.hex_str)
```

The [examples/](examples/) folder holds more scripts.

## Languages

The word lists cover 45 locales, from Aragonese to Chinese.
[Language support](docs/languages.md) gives the data that each locale has.

## Documentation

| Page | What you get there |
|---|---|
| [Parse a description](docs/usage.md) | the steps of `color_from_description`, its arguments and its limits |
| [Modifier words](docs/keywords.md) | what "dark", "vivid", "warm" or "transparent" change |
| [Find colors in text](docs/extract.md) | the position of each color name in a sentence |
| [Name and compare colors](docs/names.md) | `lookup_name`, the color lists, color distance |
| [Language support](docs/languages.md) | the locales, their data and how a language tag is resolved |
| [Own lists and new languages](docs/extending.md) | match your own colors, add a locale |
| [API reference](docs/api.md) | public names, signatures, color models and helpers |
| [OVOS technical manual](https://openvoiceos.github.io/beta-technical-manual/color-parser/) | where the library sits in OpenVoiceOS |

## Credits

The word lists include data from the xkcd color survey, Crayola, RAL, Pantone, ISCC-NBS,
traditional Japanese colors and Wikipedia color lists.
The spectral color terms follow
[Wikipedia's spectral color tables](https://en.wikipedia.org/wiki/Spectral_color#Spectral_color_terms).

## License

Apache License 2.0. See [LICENSE](LICENSE).
