# Own lists and new languages

<!-- agent-hint
covers: matching against your own colors, and the files of a locale
source: ovos_color_parser/matching.py (ColorMatcher), ovos_color_parser/vocab/loader.py, scripts/order_locale_colors.py, test/test_languages.py
generated: no
verify: python3 docs/check_examples.py
see: languages.md, api.md
-->

This page shows how to match your own colors, and how to add a locale to the library.

## Match your own colors

`ColorMatcher` takes your lists as `{"#RRGGBB": "name"}` dictionaries.

```python
from ovos_color_parser import ColorMatcher

matcher = ColorMatcher("xx", color_palettes=[{"#FF0000": "rood", "#0000FF": "blauw"}])
print([color.name for color, weight in matcher.match_colors("maak het rood")])  # ['rood']
```

`match_colors` returns pairs of an `HLSColor` and a weight. It uses exact matching unless you set `fuzzy=True`.
`match_objects` searches the `object_colors` dictionary that you give, or the one of the locale.

To pick the closest of your colors, use `closest_color`.

```python
from ovos_color_parser import closest_color, sRGBAColor

brand = {"#0A66C2": "Brand Blue", "#F5A623": "Brand Amber", "#2E2E2E": "Brand Ink"}
options = [sRGBAColor.from_hex_str(code, name=name) for code, name in brand.items()]
print(closest_color(sRGBAColor.from_hex_str("#0B5FB0"), options).name)
```

## Add a locale

1. Make `ovos_color_parser/res/<lang>-<REGION>/colors.json` with `{"#RRGGBB": "name"}` entries.
2. Add more list files with the same shape, if you have them.
3. Add `color_descriptors.json` for modifier words. It must have all 16 categories of `en-US`.
4. Add `object_colors.json` for names of things.
5. Add a red word and a blue word of the language to `ANCHORS` in `test/test_languages.py`.

Write each code as `#` and six uppercase hex digits, so that the exact search of `lookup_name` finds it.
A name must not contain a hex code. A test rejects such a name.

## Order of the entries

The order in `colors.json` matters.
A cast with `cast_to_palette=True` takes the first entry whose name is the whole phrase.

A `colors.json` that translates the `en-US` file needs the `en-US` order.
From the root of the repository, with the package installed, run:

```bash
python scripts/order_locale_colors.py
```

The script also puts the entry of each basic color term first among the entries with the same name.
`scripts/order_locale_colors_first.json` lists entries that a locale puts before all others.

---
[← Language support](languages.md) · [Home](index.md) · [Next →](api.md)
