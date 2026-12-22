import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from generate_comparison import build_prompt, clean_generation, comparison_row, derive_keywords
from train_lora import precision_for_capability

class TestPrecision(unittest.TestCase):
    def test_t4_is_fp16(self):
        # Tesla T4 is compute capability 7.5: no bf16 tensor cores.
        self.assertEqual(precision_for_capability(7, 5), "fp16")

    def test_ampere_and_newer_is_bf16(self):
        self.assertEqual(precision_for_capability(8, 0), "bf16")   # A100
        self.assertEqual(precision_for_capability(8, 9), "bf16")   # L4
        self.assertEqual(precision_for_capability(9, 0), "bf16")   # H100

    def test_older_is_fp16(self):
        self.assertEqual(precision_for_capability(6, 1), "fp16")
        self.assertEqual(precision_for_capability(7, 0), "fp16")

class TestGenerateHelpers(unittest.TestCase):
    def test_prompt_matches_training_format(self):
        p = build_prompt("Generate test cases.", "Login locks after 5 tries.")
        self.assertIn("<|system|>", p)
        self.assertIn("<|user|>\nGenerate test cases.\n\nLogin locks after 5 tries.", p)
        self.assertTrue(p.endswith("<|assistant|>\n"))

    def test_derive_keywords_keeps_boundaries(self):
        kw = derive_keywords(
            "TC1: 5th failed attempt locks account for 15 minutes. "
            "TC2: Correct password during lock blocked.")
        self.assertIn("15 minutes", kw)
        self.assertIn("locks", kw)
        self.assertLessEqual(len(kw), 8)

    def test_clean_generation_cuts_markers(self):
        self.assertEqual(clean_generation("TC1: ok<|end|>\n<|user|>junk"), "TC1: ok")

    def test_comparison_row_shape_for_evaluate(self):
        row = {"instruction": "Generate test cases.", "input": "Login locks.",
               "output": "TC1: account locks for 15 minutes."}
        out = comparison_row(row, "base text", "adapter text")
        for key in ["input", "expected_keywords", "base_output", "adapter_output"]:
            self.assertIn(key, out)
        self.assertEqual(out["input"], "Login locks.")
        self.assertTrue(out["expected_keywords"])

    def test_keyword_override_wins(self):
        row = {"input": "x", "output": "TC1: locks account."}
        out = comparison_row(row, "b", "a", keywords=["custom"])
        self.assertEqual(out["expected_keywords"], ["custom"])

if __name__ == "__main__":
    unittest.main()
