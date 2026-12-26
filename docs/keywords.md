# Modifier words

<!-- agent-hint
covers: the categories of modifier words and the change that each one makes
source: ovos_color_parser/matching.py (_adjust_color_attributes), ovos_color_parser/res/en-US/color_descriptors.json
generated: partly (the category table, by docs/check_examples.py --write)
verify: python3 docs/check_examples.py
see: usage.md, languages.md
-->

Modifier words change the color that the names give. This page says which words do what.

```python
from ovos_color_parser import color_from_description

base = color_from_description("red")
darker = color_from_description("dark red")
print(darker.as_hls.l < base.as_hls.l)  # True
```

A locale keeps its words in `color_descriptors.json`, in 16 categories.
There are four properties: saturation, brightness, opacity and temperature.
Each property has a `very_high`, a `high`, a `low` and a `very_low` category.

## Categories

Saturation and lightness changes apply to the HLS values, which go from 0 to 1.
Red, green and blue changes apply to the channels, which go from 0 to 255.
Alpha is multiplied and stays at or below 255.

<!-- generated:modifiers -->

| Category | Change | First three en-US words |
|---|---|---|
| `very_high_saturation` | saturation +0.2 | neon, saturated, intense |
| `high_saturation` | saturation +0.1 | vibrant, rich, bold |
| `low_saturation` | saturation -0.1 | dull, muted, faded |
| `very_low_saturation` | saturation -0.2 | drab, grayed, washed out |
| `very_high_brightness` | lightness +0.2 | blinding, radiant, glowing |
| `high_brightness` | lightness +0.1 | bright, light, pale |
| `low_brightness` | lightness -0.1 | dim, shadowy, gloomy |
| `very_low_brightness` | lightness -0.2 | pitch dark, dark, shadowed |
| `very_high_opacity` | alpha x1.5 | impenetrable, opaque, dense |
| `high_opacity` | alpha x1.2 | solid, thick, cloudy |
| `low_opacity` | alpha x0.7 | transparent, see through, misty |
| `very_low_opacity` | alpha x0.5 | ethereal, ghostly, barely there |
| `very_high_temperature` | red +26, green -13 | fiery, lava, burning |
| `high_temperature` | red +13 | warm, hot, sunny |
| `low_temperature` | blue +13 | cool, chilly, crisp |
| `very_low_temperature` | blue +26 | icy, arctic, frigid |

<!-- /generated -->

The table shows three words of each category.
The full lists are in [en-US/color_descriptors.json](../ovos_color_parser/res/en-US/color_descriptors.json).

## Rules

- A modifier matches as a whole word or a whole group of words.
  In Hindi, a vowel sign counts as the end of a word, so a modifier word can also match inside a longer word.
  See [issue #151](https://github.com/OpenVoiceOS/ovos-color-parser/issues/151).
- Each property takes one category at most. The order is `very_high`, `high`, `low`, `very_low`.
  "transparent" is in `low_opacity` and in `very_low_opacity`, so it counts as `low_opacity`.
- One word can be in two properties. "deep" changes saturation and lightness.
- A color starts fully opaque, so the high opacity words do not change it.
- The parser searches the whole phrase. A modifier word inside a color name, such as "midnight blue", also applies.
- A hyphen is not a space here. "washed-out" does not match the entry "washed out".
- A locale with no `color_descriptors.json` matches color names only.

---
[← Parse a description](usage.md) · [Home](index.md) · [Next →](extract.md)
