# Name and compare colors

<!-- agent-hint
covers: lookup_name, the color lists and their order, color_distance, closest_color, average_colors
source: ovos_color_parser/matching.py, ovos_color_parser/vocab/loader.py, ovos_color_parser/core/distance.py
generated: partly (the list order, by docs/check_examples.py --write)
verify: python3 docs/check_examples.py
see: api.md, languages.md
-->

This page shows how to get the name of a color, and how to compare colors.

```python
from ovos_color_parser import lookup_name, palette_names, sRGBAColor

color = sRGBAColor.from_hex_str("#2E8B57")
print(lookup_name(color, lang="en", nearest=True))  # the closest named color

print(palette_names("en"))  # the lists that you can name in `namespace=`
print(lookup_name(color, lang="en", namespace="crayola", nearest=True))
```

## lookup_name

`lookup_name` first looks for the same hex code in the lists.

- `nearest=True` returns the closest name when no list has the hex code.
- Without `nearest=True`, a hex code that no list has raises `ValueError`.
- `namespace` limits the search to one list. An unknown list name raises `ValueError`.

The `webcolors` list has English names and is searched for every language.
A color that the locale lists do not name can thus get an English name.
For a language with no locale data, only `webcolors` is searched.

The exact search uses the uppercase six-digit code.
A few list entries have a short or a lowercase code. The exact search does not see them.

## Color lists

Each JSON file of a locale, except `color_descriptors.json`, is one list, named after the file.
The search order puts the locale lists first, in this order, when the locale has them:

<!-- generated:namespaces -->

1. `colors`
2. `99colors`
3. `crayola`
4. `xkcd_colors`
5. `wikipedia_color_list`
6. `ISCC-NBS`
7. `japan_colors`
8. `dot-net-colors`
9. `pantome_colors`
10. `RAL_classic`
11. `RAL_design`
12. `RAL_effect`
13. `RAL_plastics_p1`
14. `RAL_plastics_p2`
15. `object_colors`

<!-- /generated -->

Other lists of a locale follow in alphabetical order.
The shared `webcolors` list comes last.
`object_colors` is also a list, so a name can be the name of a thing.

`load_palettes(lang)` returns the lists with their content.
`load_locale_palettes(lang)` leaves out `webcolors`, and `load_shared_palettes()` returns only `webcolors`.

## Distance and closest color

`color_distance` is the CIEDE2000 difference between two colors (Sharma, Wu and Dalal, 2005).
A smaller value means that the colors look more alike. The function ignores alpha.

`closest_color` returns the option with the smallest distance.
With `name`, an option with that name wins before the distance counts.

```python
from ovos_color_parser import closest_color, sRGBAColor

near = sRGBAColor(250, 0, 0, name="Near")
far = sRGBAColor(0, 0, 255, name="Blue")
target = sRGBAColor(255, 0, 0)

print(closest_color(target, [near, far]).name)  # Near
print(closest_color(target, [near, far], name="blue").name)  # Blue
```

## Average

`average_colors` mixes colors in linear light, with optional weights, and returns an `HLSColor`.

```python
from ovos_color_parser import average_colors, sRGBAColor

mix = average_colors([sRGBAColor(255, 0, 0), sRGBAColor(0, 0, 255)], weights=[3, 1])
print(mix.as_rgb.hex_str)
```

## References

- Sharma, G., Wu, W. and Dalal, E. N. (2005). The CIEDE2000 color-difference formula: implementation notes,
  supplementary test data, and mathematical observations. Color Research and Application 30(1).
  [doi:10.1002/col.20070](https://doi.org/10.1002/col.20070)

---
[← Find colors in text](extract.md) · [Home](index.md) · [Next →](languages.md)
