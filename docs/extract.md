# Find colors in text

<!-- agent-hint
covers: extract_color_spans and ColorSpan
source: ovos_color_parser/matching.py, test/test_color_spans.py
generated: no
verify: python3 docs/check_examples.py
see: usage.md
-->

`extract_color_spans` finds each color name in a text and gives its position.
Use it to mark or to cut out colors in a sentence.

```python
from ovos_color_parser import extract_color_spans

for span in extract_color_spans("off-white walls", lang="en"):
    print(span.surface, span.name)  # off-white Off White

span = extract_color_spans("bright orange", lang="en")[0]
print(span.name, span.hex)  # Bright Orange #ff5b00

print([s.surface for s in extract_color_spans("red and blue", lang="en")])  # ['red', 'blue']
print([s.surface for s in extract_color_spans("这是红色", lang="zh-CN")])  # ['红色']
print(extract_color_spans("blu car", lang="en"))  # [], a typo does not match
```

Each result is a `ColorSpan`.

| Field | Content |
|---|---|
| `start`, `end` | code point offsets, so `text[start:end] == surface` |
| `surface` | the matched text |
| `hex` | the hex code of the list entry, as lowercase `#rrggbb` |
| `name` | the name as the list writes it |

The list is in the order of `start`.

## Matching rules

- Only exact names of the locale's lists match, object names included. There is no fuzzy matching.
- The `webcolors` list is not searched.
- Modifier words do not change `hex`. "light blue" is one span because a list holds that name.
- The longest name wins. A window holds at most three words, so a longer name is not found as a whole.
- Whitespace, one hyphen or one underscore can separate the words of a name.
- A color word inside another word, such as "red" in "redirect", does not match.
- Letter case does not matter, except in Turkish, Azerbaijani and German. A capital "I" does not match "ı",
  and a capital "İ" does not match "i". Thus "SARI" and "MAVİ" give no span.
  "SS" does not match "ß", so "WEISS" gives no span for "weiß".
  See [issue #150](https://github.com/OpenVoiceOS/ovos-color-parser/issues/150).
- An Arabic diacritic inside a word stops the match. A diacritic at the end of a word also stops a name of two or more words.
  Remove the diacritics first, or use [`color_from_description`](usage.md), which ignores them.
  See [issue #153](https://github.com/OpenVoiceOS/ovos-color-parser/issues/153).

## Scripts without spaces

A name in Chinese characters or Japanese kana matches as a substring.
A name of one ideograph does not match next to another ideograph, so "赤字" holds no color.
A name of two or more ideographs matches anywhere, also inside a longer word.
A name of one ideograph next to kana does match, so "赤ちゃん" (baby) gives "赤".

Korean text matches by words. A color joined to another word without a space does not match.

## Limits

- **Hindi.** None of the 36 names matches, because the function ends a word at each Devanagari vowel sign or other mark.
  Use [`color_from_description`](usage.md) for Hindi.
  See [issue #151](https://github.com/OpenVoiceOS/ovos-color-parser/issues/151).
- **Symbols.** A name with an apostrophe, a bracket or another symbol inside it, such as "Davy's grey", does not match.
  See [issue #153](https://github.com/OpenVoiceOS/ovos-color-parser/issues/153).
- **Persian.** Four names hold a zero-width non-joiner, such as `قهوه‌ای` (brown). They do not match.
  See [issue #153](https://github.com/OpenVoiceOS/ovos-color-parser/issues/153).

---
[← Modifier words](keywords.md) · [Home](index.md) · [Next →](names.md)
