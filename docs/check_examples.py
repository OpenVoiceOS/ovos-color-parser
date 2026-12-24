#!/usr/bin/env python3
"""Compare README.md and docs/ with the source. Standard library only.

    python3 docs/check_examples.py            check, exit 1 on a difference
    python3 docs/check_examples.py --write    rewrite the generated tables
"""
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "ovos_color_parser"
RES = PKG / "res"
PAGES = [ROOT / "README.md"] + sorted((ROOT / "docs").glob("*.md"))

# leader languages of the docs standard, in its order
LEADERS = ["pt-PT", "pt-BR", "es-CO", "fr-FR", "it-IT", "de-DE", "nl-NL", "da-DK",
           "kab", "hi-IN", "bn-IN", "mwr"]
NAMES = {
    "an-ES": "Aragonese", "ar-SA": "Arabic", "ast-ES": "Asturian", "az-AZ": "Azerbaijani",
    "bg-BG": "Bulgarian", "bn-IN": "Bengali", "ca-ES": "Catalan", "cs-CZ": "Czech",
    "da-DK": "Danish", "de-DE": "German", "el-GR": "Greek", "en-US": "English",
    "es-CO": "Spanish (Colombia)", "es-ES": "Spanish", "et-EE": "Estonian", "eu-ES": "Basque",
    "fa-IR": "Persian", "fi-FI": "Finnish", "fr-FR": "French", "fy-NL": "West Frisian",
    "gl-ES": "Galician", "he-IL": "Hebrew", "hi-IN": "Hindi", "hr-HR": "Croatian",
    "hu-HU": "Hungarian", "id-ID": "Indonesian", "it-IT": "Italian", "ja-JP": "Japanese",
    "kab": "Kabyle", "ko-KR": "Korean", "ms-MY": "Malay", "mwl-PT": "Mirandese",
    "mwr": "Marwari", "nb-NO": "Norwegian Bokmål", "nl-NL": "Dutch",
    "nn-NO": "Norwegian Nynorsk", "oc-FR": "Occitan", "pl-PL": "Polish",
    "pt-BR": "Portuguese (Brazil)", "pt-PT": "Portuguese (Portugal)", "ro-RO": "Romanian",
    "ru-RU": "Russian", "sk-SK": "Slovak", "sl-SI": "Slovenian", "sv-SE": "Swedish",
    "tr-TR": "Turkish", "uk-UA": "Ukrainian", "vi-VN": "Vietnamese", "zh-CN": "Chinese",
}
LOCALES = sorted(d.name for d in RES.iterdir() if d.is_dir())
errors = []


def tree(path):
    return ast.parse((PKG / path).read_text(encoding="utf-8"))


def node(module, name):
    return next(n for n in ast.walk(tree(module)) if getattr(n, "name", None) == name)


def constant(module, name):
    return next(ast.literal_eval(n.value) for n in tree(module).body
                if isinstance(n, ast.Assign) and n.targets[0].id == name)


def data(path):
    return json.loads(path.read_text(encoding="utf-8"))


def resolve(lang):
    """The locale directory that vocab/loader.py _resolve_lang_dir picks."""
    by_lower = {d.lower(): d for d in LOCALES}
    requested = lang.lower().replace("_", "-")
    primary = requested.split("-")[0]
    if requested in by_lower:
        return by_lower[requested]
    if primary in by_lower:
        return by_lower[primary]
    return next((d for d in LOCALES if d.lower().split("-")[0] == primary), None)


def language_table():
    rows = ["| Locale | Language | Data used | Name entries | Modifier words | Object names |",
            "|---|---|---|---|---|---|"]
    for locale in LEADERS + [d for d in LOCALES if d not in LEADERS]:
        used = resolve(locale)
        if used is None:
            rows.append(f"| {locale} | {NAMES[locale]} | not supported | 0 | no | no |")
            continue
        folder = RES / used
        entries = sum(len(data(f)) for f in folder.glob("*.json")
                      if f.name not in ("color_descriptors.json", "object_colors.json"))
        words = "yes" if (folder / "color_descriptors.json").is_file() else "no"
        objects = "yes" if (folder / "object_colors.json").is_file() else "no"
        rows.append(f"| {locale} | {NAMES[locale]} | {used} | {entries} | {words} | {objects} |")
    return "\n".join(rows)


def modifier_table():
    labels = {"s": "saturation", "l": "lightness", "a": "alpha", "r": "red", "g": "green", "b": "blue"}
    signs = {ast.Add: "+", ast.Sub: "-", ast.Mult: "x"}
    words = data(RES / "en-US" / "color_descriptors.json")
    rows = ["| Category | Change | First three en-US words |", "|---|---|---|"]
    chains = [n for n in node("matching.py", "_adjust_color_attributes").body if isinstance(n, ast.If)]
    for branch in chains:
        while branch is not None:
            test = branch.test
            if isinstance(test, ast.Call) and getattr(test.func, "id", "") == "matches":
                key = test.args[0].value
                changes = []
                for assign in branch.body:
                    op = next(n for n in ast.walk(assign.value) if isinstance(n, ast.BinOp))
                    changes.append(f"{labels[assign.targets[0].attr]} {signs[type(op.op)]}{op.right.value}")
                rows.append(f"| `{key}` | {', '.join(changes)} | {', '.join(words[key][:3])} |")
            following = branch.orelse
            branch = following[0] if following and isinstance(following[0], ast.If) else None
    return "\n".join(rows)


def namespace_list():
    order = constant("vocab/loader.py", "_PREFERRED_ORDER")
    # webcolors is shared, so load_palettes puts it after all locale lists
    local = [name for name in order if name != "webcolors"]
    return "\n".join(f"{i}. `{name}`" for i, name in enumerate(local, 1))


GENERATED = {"languages": language_table, "modifiers": modifier_table, "namespaces": namespace_list}


def check_generated(write):
    seen = set()
    for page in PAGES:
        text = page.read_text(encoding="utf-8")
        for name, build in GENERATED.items():
            pattern = re.compile(rf"(<!-- generated:{name} -->\n)(.*?)(<!-- /generated -->)", re.S)
            match = pattern.search(text)
            if not match:
                continue
            seen.add(name)
            expected = build()
            if match.group(2).strip() != expected:
                if write:
                    text = pattern.sub(lambda m: m.group(1) + "\n" + expected + "\n\n" + m.group(3), text)
                    page.write_text(text, encoding="utf-8")
                else:
                    errors.append(f"{page.name}: generated table '{name}' differs from the source")
        print(f"read {page.relative_to(ROOT)}")
    errors.extend(f"no page holds the generated table '{n}'" for n in set(GENERATED) - seen)
    print(f"generated tables compared: {len(seen)}")


def signature(function):
    args = function.args
    plain = [a.arg for a in args.args if a.arg not in ("self", "cls")]
    defaults = [None] * (len(plain) - len(args.defaults)) + list(args.defaults)
    parts = [a if d is None else f"{a}={ast.unparse(d)}" for a, d in zip(plain, defaults)]
    written = f"{function.name}({', '.join(parts)})"
    return written.replace("_DEFAULT_STRATEGY", "MatchStrategy.DAMERAU_LEVENSHTEIN_SIMILARITY")


def exports():
    return {alias.name: stmt.module for stmt in tree("__init__.py").body
            if isinstance(stmt, ast.ImportFrom) for alias in stmt.names}


def check_api():
    text = (ROOT / "docs" / "api.md").read_text(encoding="utf-8")
    functions = {}
    for module in ("matching.py", "vocab/loader.py", "core/gamut.py", "core/distance.py"):
        functions.update({f.name: f for f in tree(module).body if isinstance(f, ast.FunctionDef)})
    methods = {f.name: f for f in node("matching.py", "ColorMatcher").body if isinstance(f, ast.FunctionDef)}
    documented = {m.group(2): m.group(1)
                  for m in re.finditer(r"^\| `((\w+)\([^`]*\))` \|", text, re.M)}
    for name, written in documented.items():
        found = functions.get(name) or methods.get(name)
        if found is None or written != signature(found):
            errors.append(f"api.md: {written} must be {signature(found) if found else 'removed'}")
    for name in exports():
        if f"`{name}" not in text:
            errors.append(f"api.md: public name {name} is missing")
        if name in functions and name not in documented:
            errors.append(f"api.md: no signature row for {name}")
    classes = {c.name: c for m in ("models.py", "matching.py") for c in tree(m).body
               if isinstance(c, ast.ClassDef)}
    rows = re.findall(r"^\| `(\w+)` \| (`[^|]*`) \|", text, re.M)
    for name, cell in rows:
        fields = [s.target.id for s in classes[name].body if isinstance(s, ast.AnnAssign)
                  and not s.target.id.startswith("_")]
        if re.findall(r"`(\w+)`", cell) != fields:
            errors.append(f"api.md: fields of {name} must be {fields}")
    print(f"public names: {len(exports())}, signatures: {len(documented)}, classes: {len(rows)}")


def check_python_blocks():
    blocks = 0
    for page in PAGES:
        for code in re.findall(r"^```python\n(.*?)^```", page.read_text(encoding="utf-8"), re.M | re.S):
            blocks += 1
            try:
                parsed = ast.parse(code)
            except SyntaxError as error:
                errors.append(f"{page.name}: python block does not parse: {error}")
                continue
            for stmt in ast.walk(parsed):
                if not isinstance(stmt, ast.ImportFrom) or not stmt.module.startswith("ovos_color_parser"):
                    continue
                path = Path(*stmt.module.split(".")[1:])
                module = PKG / path / "__init__.py" if (PKG / path).is_dir() else PKG / f"{path}.py"
                if not module.is_file():
                    errors.append(f"{page.name}: no module {stmt.module}")
                    continue
                known = set()
                for top in ast.parse(module.read_text(encoding="utf-8")).body:
                    if isinstance(top, ast.ImportFrom):
                        known.update(a.name for a in top.names)
                    elif isinstance(top, ast.Assign):
                        known.update(t.id for t in top.targets)
                    elif hasattr(top, "name"):
                        known.add(top.name)
                errors.extend(f"{page.name}: {stmt.module} has no {a.name}"
                              for a in stmt.names if a.name not in known)
    print(f"python blocks parsed: {blocks}")


def entries(locale):
    order = constant("vocab/loader.py", "_PREFERRED_ORDER")
    files = {f.stem: f for f in (RES / locale).glob("*.json") if f.stem != "color_descriptors"}
    for stem in [n for n in order if n in files] + sorted(set(files) - set(order)):
        yield from data(files[stem]).items()


def check_outputs():
    """Printed values on the pages against the word lists."""
    cases = [  # page, printed text, locale, name, hex
        ("README.md", "# Red #FF0000", "en-US", "Red", "#FF0000"),
        ("README.md", "# red #ff0000", "en-US", "Red", "#FF0000"),
        ("README.md", "# 红色", "zh-CN", "红色", "#FF0000"),
        ("docs/extract.md", "# Bright Orange #ff5b00", "en-US", "Bright Orange", "#FF5B00"),
    ]
    for page, printed, locale, name, hex_code in cases:
        first = next((h for h, n in entries(locale) if n.lower() == name.lower()), None)
        if printed not in (ROOT / page).read_text(encoding="utf-8"):
            errors.append(f"{page}: expected output '{printed}' is missing")
        elif first is None or first.upper() != hex_code:
            errors.append(f"{page}: {locale} gives {first} for {name}, not {hex_code}")
    for page in ("README.md", "docs/index.md", "docs/languages.md"):
        counts = re.findall(r"(\d+) locales", (ROOT / page).read_text(encoding="utf-8"))
        if counts != [str(len(LOCALES))] * len(counts) or not counts:
            errors.append(f"{page}: the locale count must be {len(LOCALES)}")
    print(f"printed values compared: {len(cases)}, locales: {len(LOCALES)}")


if __name__ == "__main__":
    check_generated(write="--write" in sys.argv)
    check_api()
    check_python_blocks()
    check_outputs()
    for error in errors:
        print(f"FAIL {error}")
    print(f"differences: {len(errors)}")
    sys.exit(1 if errors else 0)
