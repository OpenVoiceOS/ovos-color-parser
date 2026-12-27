"""Hindi (hi-IN) color parsing behavior."""
import unittest

from ovos_color_parser import color_from_description, extract_color_spans, lookup_name, sRGBAColor
from ovos_color_parser.vocab import load_locale_palettes


def hue(c):
    return c.as_hls.h


class TestHindi(unittest.TestCase):
    def test_palette_names_keep_their_marks_and_offsets(self):
        for hex_str, name in load_locale_palettes("hi-IN")["colors"].items():
            with self.subTest(name=name):
                text = f"({name})"
                spans = extract_color_spans(text, "hi-IN")
                self.assertEqual(len(spans), 1)
                self.assertEqual(spans[0].hex, hex_str.lower())
                self.assertEqual(spans[0].surface, name)
                self.assertEqual((spans[0].start, spans[0].end), (1, 1 + len(name)))

    def test_vowel_sign_keeps_blue_distinct_from_indigo(self):
        self.assertEqual(color_from_description("नीला", "hi-IN", fuzzy=False).hex_str, "#0000FF")
        self.assertEqual(color_from_description("नील", "hi-IN", fuzzy=False).hex_str, "#4B0082")

    def test_warm_modifier_requires_a_whole_word(self):
        blue = color_from_description("नीला", "hi-IN", fuzzy=False)
        heat = color_from_description("नीला गर्मी", "hi-IN", fuzzy=False)
        warm = color_from_description("नीला गर्मी गर्म", "hi-IN", fuzzy=False)
        self.assertEqual(heat.hex_str, blue.hex_str)
        self.assertGreater(warm.r, blue.r)

    def test_basic_colors_resolve_to_expected_hue(self):
        cases = {
            "लाल": lambda h: h <= 40 or h >= 320,   # red
            "नीला": lambda h: 180 <= h <= 280,       # blue
            "हरा": lambda h: 80 <= h <= 170,         # green
            "पीला": lambda h: 40 <= h <= 70,         # yellow
            "नारंगी": lambda h: 20 <= h <= 45,        # orange
            "बैंगनी": lambda h: 270 <= h <= 320,      # purple
        }
        for word, ok in cases.items():
            with self.subTest(word=word):
                c = color_from_description(word, "hi-IN", fuzzy=False)
                self.assertIsNotNone(c, f"no match for {word}")
                self.assertTrue(ok(hue(c)), f"{word} -> {c.hex_str} h={hue(c)}")

    def test_exact_hex_for_black_and_white(self):
        self.assertEqual(
            color_from_description("काला", "hi-IN", fuzzy=False).hex_str.upper(), "#000000")
        self.assertEqual(
            color_from_description("सफ़ेद", "hi-IN", fuzzy=False).hex_str.upper(), "#FFFFFF")

    def test_dark_modifier_lowers_lightness(self):
        base = color_from_description("लाल", "hi-IN", fuzzy=False)
        dark = color_from_description("गहरा लाल", "hi-IN", fuzzy=False)
        self.assertIsNotNone(dark)
        self.assertLess(dark.as_hls.l, base.as_hls.l)

    def test_lookup_name_is_native(self):
        name = lookup_name(sRGBAColor.from_hex_str("#FF0000"), "hi-IN")
        self.assertEqual(name, "लाल")

    def test_gibberish_returns_none(self):
        self.assertIsNone(color_from_description("qzxwvqq", "hi-IN"))


if __name__ == "__main__":
    unittest.main()
