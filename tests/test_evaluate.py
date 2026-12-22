import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from evaluate import evaluate, format_score, keyword_score, score_output

GOOD = ("TC1: 5th failed attempt locks the account for 15 minutes. "
        "TC2: Correct password during lock is blocked. TC3: After 15 minutes login works. "
        "TC4: Empty password shows validation. TC5: Successful login resets the counter.")
BAD = "Test login works and fails."

class TestEvaluate(unittest.TestCase):
    def test_keyword_score(self):
        self.assertEqual(keyword_score(GOOD, ["locks", "15 minutes"]), 1.0)
        self.assertEqual(keyword_score(BAD, ["locks", "15 minutes"]), 0.0)
        self.assertEqual(keyword_score("anything", []), 1.0)

    def test_format_score(self):
        self.assertEqual(format_score(GOOD), 1.0)
        self.assertEqual(format_score(BAD), 0.0)

    def test_good_beats_bad(self):
        kw = ["locks", "15 minutes"]
        self.assertGreater(score_output(GOOD, kw)["total"],
                           score_output(BAD, kw)["total"])

    def test_evaluate_summary(self):
        rows = [{"input": "login lock", "expected_keywords": ["locks"],
                 "base_output": BAD, "adapter_output": GOOD}]
        _, summary = evaluate(rows)
        self.assertEqual(summary["n"], 1)
        self.assertEqual(summary["adapter_wins"], 1)
        self.assertGreater(summary["adapter"]["total"], summary["base"]["total"])

if __name__ == "__main__":
    unittest.main()
