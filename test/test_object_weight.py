import unittest
from collections import Counter
from unittest.mock import patch

from ovos_color_parser import color_from_description
from ovos_color_parser.matching import average_colors


class TestObjectWeight(unittest.TestCase):
    def _candidates(self, description):
        """(hex, name) of the colors that go into the average."""
        with patch("ovos_color_parser.matching.average_colors", wraps=average_colors) as average:
            color_from_description(description, "en")
        return Counter((c.hex_str, c.name) for c in average.call_args.args[0])

    def test_an_object_name_has_the_weight_of_one_match(self):
        for description in ("carrot", "red carrot"):
            candidates = self._candidates(description)
            self.assertTrue(any(name.lower() == "carrot" for _, name in candidates))
            self.assertEqual(set(candidates.values()), {1}, candidates)


if __name__ == "__main__":
    unittest.main()
