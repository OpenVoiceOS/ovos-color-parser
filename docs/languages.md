# Language support

<!-- agent-hint
covers: the locales, the data of each one, and how a language tag selects a locale
source: ovos_color_parser/res/, ovos_color_parser/vocab/loader.py (_resolve_lang_dir)
generated: partly (the support table, by docs/check_examples.py --write)
verify: python3 docs/check_examples.py
see: extending.md, keywords.md
-->

The word lists are in `ovos_color_parser/res/<locale>/`, for 45 locales.
This page says what each locale holds.

## How a tag selects a locale

1. The tag itself, without regard to letter case. `_` counts as `-`.
2. A folder with the name of the primary subtag, such as `kab`.
3. The first folder in alphabetical order with the same primary subtag. `en-GB` gives `en-US`.

A tag with no match gives no locale lists.
`color_from_description` then returns `None`, and `palette_from_description` returns an empty palette.
Norwegian needs `nb` or `nn`: the tag `no` matches no locale.

## Support table

A name entry is one `hex code: name` pair in the color lists of the locale. The count leaves out `object_colors.json`.

<!-- generated:languages -->

| Locale | Language | Data used | Name entries | Modifier words | Object names |
|---|---|---|---|---|---|
| pt-PT | Portuguese (Portugal) | pt-BR | 8238 | yes | yes |
| pt-BR | Portuguese (Brazil) | pt-BR | 8238 | yes | yes |
| es-CO | Spanish (Colombia) | es-ES | 7250 | yes | no |
| fr-FR | French | fr-FR | 14712 | yes | yes |
| it-IT | Italian | it-IT | 6820 | yes | no |
| de-DE | German | de-DE | 1548 | yes | no |
| nl-NL | Dutch | nl-NL | 101 | no | no |
| da-DK | Danish | da-DK | 14701 | yes | yes |
| kab | Kabyle | kab | 12 | no | no |
| hi-IN | Hindi | hi-IN | 36 | yes | no |
| bn-IN | Bengali | not supported | 0 | no | no |
| mwr | Marwari | not supported | 0 | no | no |
| an-ES | Aragonese | an-ES | 14 | no | no |
| ar-SA | Arabic | ar-SA | 71 | yes | yes |
| ast-ES | Asturian | ast-ES | 17 | no | no |
| az-AZ | Azerbaijani | az-AZ | 43 | yes | no |
| bg-BG | Bulgarian | bg-BG | 32 | no | no |
| ca-ES | Catalan | ca-ES | 3421 | no | no |
| cs-CZ | Czech | cs-CZ | 54 | no | no |
| el-GR | Greek | el-GR | 32 | yes | no |
| en-US | English | en-US | 14712 | yes | yes |
| es-ES | Spanish | es-ES | 7250 | yes | no |
| et-EE | Estonian | et-EE | 87 | yes | no |
| eu-ES | Basque | eu-ES | 8011 | yes | no |
| fa-IR | Persian | fa-IR | 46 | yes | no |
| fi-FI | Finnish | fi-FI | 94 | yes | no |
| fy-NL | West Frisian | fy-NL | 15 | no | no |
| gl-ES | Galician | gl-ES | 32 | yes | no |
| he-IL | Hebrew | he-IL | 44 | yes | no |
| hr-HR | Croatian | hr-HR | 30 | no | no |
| hu-HU | Hungarian | hu-HU | 31 | yes | no |
| id-ID | Indonesian | id-ID | 44 | yes | no |
| ja-JP | Japanese | ja-JP | 40 | yes | no |
| ko-KR | Korean | ko-KR | 39 | yes | no |
| ms-MY | Malay | ms-MY | 40 | yes | no |
| mwl-PT | Mirandese | mwl-PT | 15 | yes | no |
| nb-NO | Norwegian Bokmål | nb-NO | 93 | yes | no |
| nn-NO | Norwegian Nynorsk | nn-NO | 93 | yes | no |
| oc-FR | Occitan | oc-FR | 23 | yes | no |
| pl-PL | Polish | pl-PL | 173 | no | no |
| ro-RO | Romanian | ro-RO | 101 | yes | no |
| ru-RU | Russian | ru-RU | 216 | no | no |
| sk-SK | Slovak | sk-SK | 35 | no | no |
| sl-SI | Slovenian | sl-SI | 28 | yes | no |
| sv-SE | Swedish | sv-SE | 94 | yes | no |
| tr-TR | Turkish | tr-TR | 50 | yes | no |
| uk-UA | Ukrainian | uk-UA | 29 | yes | no |
| vi-VN | Vietnamese | vi-VN | 38 | yes | no |
| zh-CN | Chinese | zh-CN | 44 | yes | no |

<!-- /generated -->

- **Modifier words** come from `color_descriptors.json`. See [keywords.md](keywords.md).
- **Object names** come from `object_colors.json`.

## Arabic

Arabic has four color lists: `colors`, `dialectal_colors`, `object_colors` and `orthographic_variants`.

- `dialectal_colors.json` holds colloquial names, such as `بمبي` for pink.
- `orthographic_variants.json` holds other spellings, such as `احمر` without the hamza.
- `color_from_description` removes tashkeel and tatweel before it matches, so `أَحْمَر` and `أحمر` give the same color.
- [`extract_color_spans`](extract.md) does not match a word with a diacritic inside it.
  See [issue #153](https://github.com/OpenVoiceOS/ovos-color-parser/issues/153).
- A name of two letters, such as `دم` (blood), matches only as a whole word.

## Kabyle

The Kabyle list gives the name `azegzaw` to a blue and to a green hex code.
Kabyle has no modifier word list.

## Word list sources

The lists of a locale can include basic colors and these sets:

- [web colors](https://en.wikipedia.org/wiki/Web_colors)
- the [xkcd color survey](https://xkcd.com/color/rgb/)
- [Crayola crayons](https://en.wikipedia.org/wiki/List_of_Crayola_crayon_colors)
- [RAL colors](https://en.wikipedia.org/wiki/List_of_RAL_colours)
- [traditional colors of Japan](https://en.wikipedia.org/wiki/Traditional_colors_of_Japan)
- Pantone, ISCC-NBS, .NET named colors and the Wikipedia list of colors

Some locales translate the `en-US` lists entry by entry.

---
[← Name and compare colors](names.md) · [Home](index.md) · [Next →](extending.md)
