import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qwen3_tts_ft.data.split import split_train_eval


class SplitTests(unittest.TestCase):
    def test_split_reproducible(self):
        samples = list(range(20))
        a_train, a_eval = split_train_eval(samples, eval_ratio=0.1, seed=42)
        b_train, b_eval = split_train_eval(samples, eval_ratio=0.1, seed=42)
        self.assertEqual(a_train, b_train)
        self.assertEqual(a_eval, b_eval)
        self.assertEqual(len(a_train) + len(a_eval), 20)
        self.assertEqual(len(a_eval), 2)

    def test_no_eval(self):
        train, eval_data = split_train_eval([1, 2, 3], eval_ratio=0.0)
        self.assertEqual(train, [1, 2, 3])
        self.assertEqual(eval_data, [])


if __name__ == "__main__":
    unittest.main()
