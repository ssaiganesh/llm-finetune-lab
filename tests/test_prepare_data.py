import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from prepare_data import clean, format_text, prepare, split

GOOD = {"instruction": "Generate test cases.", "input": "Login locks after 5 tries.",
        "output": "TC1: 5th failure locks account. TC2: Correct password during lock blocked."}

class TestPrepare(unittest.TestCase):
    def test_clean_collapses_whitespace(self):
        self.assertEqual(clean("  a\n\n b\t c "), "a b c")

    def test_format_has_roles(self):
        t = format_text("Do X", "input here", "output here")
        for tag in ["<|system|>", "<|user|>", "<|assistant|>", "input here", "output here"]:
            self.assertIn(tag, t)

    def test_dedupe_and_drops(self):
        rows = [GOOD, dict(GOOD),
                {"instruction": "", "input": "x", "output": "y" * 60},
                {"instruction": "Q", "input": "", "output": "short"}]
        kept, stats = prepare(rows)
        self.assertEqual(len(kept), 1)
        self.assertEqual(stats["dropped_duplicate"], 1)
        self.assertEqual(stats["dropped_empty"], 1)
        self.assertEqual(stats["dropped_short_output"], 1)

    def test_split_deterministic_and_complete(self):
        rows = [{"n": i} for i in range(20)]
        tr1, va1 = split(rows, 0.25, seed=7)
        tr2, va2 = split(rows, 0.25, seed=7)
        self.assertEqual((tr1, va1), (tr2, va2))
        self.assertEqual(len(tr1) + len(va1), 20)
        self.assertEqual(len(va1), 5)

if __name__ == "__main__":
    unittest.main()
