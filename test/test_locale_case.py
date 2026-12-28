import unittest

from ovos_color_parser import ColorMatcher, color_from_description, extract_color_spans


class TestLocaleCase(unittest.TestCase):
    def test_exact_names_keep_original_offsets(self):
        for lang, upper, lower in (("de-DE", "WEISS", "weiß"),
                                   ("tr", "KIRMIZI", "kırmızı"),
                                   ("tr-TR", "MAVİ", "mavi"),
                                   ("TR_tr", "MAVI\u0307", "mavi"),
                                   ("az-AZ", "QIRMIZI", "qırmızı")):
            with self.subTest(lang=lang, upper=upper):
                expected, = extract_color_spans(lower, lang)
                span, = extract_color_spans(f"({upper})", lang)
                self.assertEqual((span.start, span.end, span.surface), (1, 1 + len(upper), upper))
                self.assertEqual((span.name, span.hex), (expected.name, expected.hex))
                self.assertEqual(color_from_description(upper, lang, fuzzy=False).hex_str,
                                 color_from_description(lower, lang, fuzzy=False).hex_str)

    def test_modifier_with_dotless_i(self):
        for lang, upper, lower in (("tr", "AÇIK", "açık"), ("az", "AÇIQ", "açıq")):
            with self.subTest(lang=lang):
                def blue(prefix):
                    return color_from_description(prefix + " mavi", lang, fuzzy=False).hex_str

                self.assertNotEqual(blue(lower), blue(""))
                self.assertEqual(blue(upper), blue(lower))

    def test_dotted_and_dotless_i_remain_distinct(self):
        matcher = ColorMatcher("tr", color_palettes=[{"#ff0000": "KIRMIZI"}])
        self.assertTrue(matcher.match_colors("kırmızı"))
        self.assertFalse(matcher.match_colors("kirmizi"))
        self.assertTrue(extract_color_spans("PINK", "en"))

    def test_expanded_letter_keeps_the_original_weight(self):
        matcher = ColorMatcher("de", color_palettes=[{"#ffffff": "Weiß"}])
        (_, weight), = matcher.match_colors("WEISS")
        self.assertEqual(weight, 4)
