# ovos-color-parser: agent guide

A Python library that changes color descriptions into colors and colors into names.
It has word lists per locale. It has no plugin or skill entry point.

## Map

| Path | Content |
|---|---|
| `ovos_color_parser/__init__.py` | the public names |
| `ovos_color_parser/matching.py` | parsing, spans, names, color helpers, `ColorMatcher` |
| `ovos_color_parser/models.py` | color dataclasses, spectral term sets |
| `ovos_color_parser/core/` | CIEDE2000 distance, linear-light conversion, gamut policy |
| `ovos_color_parser/match/automaton.py` | whole-word substring matcher |
| `ovos_color_parser/vocab/loader.py` | list loading, list order, locale selection |
| `ovos_color_parser/res/` | `<locale>/*.json` lists and the shared `webcolors.json` |
| `ovos_color_parser/version.py` | version block, written by release automation |
| `scripts/order_locale_colors.py` | order of the translated `colors.json` files |
| `examples/` | runnable scripts |
| `test/` | pytest suite |
| `docs/` | user documentation and `check_examples.py` |

Dependencies are in `requirements.txt`, which `pyproject.toml` reads.

## Test

`.github/workflows/unit_tests.yml` installs the package, `pytest` and `pytest-cov`, then runs the suite.

```bash
uv venv
uv pip install --python .venv/bin/python -e . pytest pytest-cov
.venv/bin/python -m pytest --cov=ovos_color_parser --cov-report term-missing test/
```

The workflow files run no linter.

Check the docs tables and examples against the source:

```bash
python3 docs/check_examples.py          # --write rewrites the generated tables
```

## Rules that tests enforce

- Each locale folder has a `colors.json`. Each list is a non-empty object with hex keys (`test_languages.py`).
- A `color_descriptors.json` has all 16 categories (`test_languages.py`).
- No color name contains a hex code (`test_no_answer_text_in_names.py`).
- The basic color words in `test_cast_basic_words.py` cast to the basic color, for it-IT, da-DK, es-ES and eu-ES.
  Danish "grøn" and Spanish "negro" are strict expected failures: remove the mark when you fix one.
- `version.py` keeps its block of four integer literals (`test_packaging.py`).
- All `res/` JSON files are package data, and `rapidfuzz` stays in `requirements.txt` (`test_packaging.py`).

## Release

- Work goes to `dev`. A merged pull request publishes an alpha (`release_workflow.yml`).
- A push to `master` publishes the stable release (`publish_stable.yml`).
- Do not edit `version.py` or `CHANGELOG.md`.
- `downstream.yml` writes `downstream_report.txt`.
