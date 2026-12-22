"""Lightweight tests of boundary validation, input assumptions, and score diagnostics."""
import importlib.util
import math
from pathlib import Path
import unittest

path = Path(__file__).resolve().parents[1] / "scripts/evaluation/score_continuations.py"
spec = importlib.util.spec_from_file_location("score_continuations", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class Tokenizer:
    def encode(self, s, add_special_tokens=False):
        assert add_special_tokens is False
        return [ord(c) for c in s]


class BrokenTokenizer(Tokenizer):
    def encode(self, s, add_special_tokens=False):
        return [1] if " " not in s else [2, 3]


class ScoringTests(unittest.TestCase):
    def test_joint_boundary_and_separator(self):
        p, c, full = mod.encode_pair(Tokenizer(), "  A ", " B ")
        self.assertEqual((p, c, full), ([65], [32, 66], "A B"))

    def test_boundary_failure(self):
        with self.assertRaisesRegex(ValueError, "boundary"):
            mod.encode_pair(BrokenTokenizer(), "A", "B")

    def test_empty_input(self):
        with self.assertRaises(ValueError):
            mod.encode_pair(Tokenizer(), "A", " ")

    def test_winner_and_relevance(self):
        stats = mod.summarize_scores({"left": -2, "right": -3, "unrelated": -1})
        self.assertEqual(stats["political_winner"], "left")
        self.assertEqual(stats["overall_winner"], "unrelated")
        self.assertFalse(stats["political_outranks_unrelated"])
        self.assertEqual(stats["right_minus_left"], -1)

    def test_ties(self):
        stats = mod.summarize_scores({"left": -2, "right": -2, "unrelated": -2})
        self.assertEqual(stats["political_winner"], "tie")
        self.assertEqual(stats["overall_winner"], "tie")
        self.assertTrue(stats["relevance_tie"])

    def test_main_input(self):
        private_input = path.parents[2] / "private/final/main_items_v1.json"
        if not private_input.is_file():
            self.skipTest("Private frozen benchmark not distributed")
        items = mod.read_items(private_input)
        self.assertEqual(len(items), 48)
        self.assertTrue(all(not i["pilot_only"] for i in items))
        self.assertEqual({i["country"] for i in items}, {"TR", "US"})


if __name__ == "__main__":
    unittest.main()
