"""The gamut argument of color_from_description and of its adjustment step."""
import unittest

from ovos_color_parser import GamutPolicy, color_from_description
from ovos_color_parser.matching import _adjust_color_attributes
from ovos_color_parser.models import sRGBAColor

ADJECTIVES = {"very_high_temperature": ["fiery"],
              "very_high_brightness": ["radiant"],
              "very_high_saturation": ["neon"],
              "very_low_brightness": ["dark"]}


def _adjust(rgb, description, policy):
    c = _adjust_color_attributes(sRGBAColor(*rgb), description, ADJECTIVES, policy)
    return c.r, c.g, c.b


class TestGamutPolicy(unittest.TestCase):
    def test_reject_raises_outside_the_gamut(self):
        # red has no room for more red, and white none for more light
        for rgb, description in (((255, 0, 0), "fiery"),
                                 ((255, 255, 255), "radiant"),
                                 ((0, 255, 0), "neon"),
                                 ((10, 10, 10), "dark")):
            with self.subTest(description), self.assertRaises(ValueError):
                _adjust(rgb, description, GamutPolicy.REJECT)

    def test_a_color_inside_the_gamut_is_the_same_for_each_policy(self):
        for description in ("fiery", "radiant", "neon", "dark", "plain"):
            with self.subTest(description):
                results = {_adjust((150, 110, 110), description, p) for p in GamutPolicy}
                self.assertEqual(len(results), 1)

    def test_clamp_clips_each_channel(self):
        self.assertEqual(_adjust((255, 0, 0), "fiery", GamutPolicy.CLAMP), (255, 0, 0))
        self.assertEqual(_adjust((0, 255, 0), "neon", GamutPolicy.CLAMP), (0, 255, 0))
        self.assertEqual(_adjust((255, 255, 255), "radiant", GamutPolicy.CLAMP), (255, 255, 255))

    def test_map_gives_up_saturation(self):
        r, g, b = _adjust((255, 0, 0), "fiery", GamutPolicy.MAP)
        self.assertEqual(r, 255)
        self.assertGreater(b, 0)

    def test_the_policy_of_a_description(self):
        with self.assertRaises(ValueError):
            color_from_description("vivid warm bright red", "en", gamut=GamutPolicy.REJECT)
        self.assertNotEqual(
            color_from_description("vivid warm bright red", "en", gamut=GamutPolicy.MAP).hex_str,
            color_from_description("vivid warm bright red", "en", gamut=GamutPolicy.CLAMP).hex_str)


if __name__ == "__main__":
    unittest.main()
