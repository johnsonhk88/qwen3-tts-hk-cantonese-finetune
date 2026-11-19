import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qwen3_tts_ft.eval.wer_cer import clean_reference_text, tokenize_mixed_text


class WerCerTests(unittest.TestCase):
    def test_clean_asr_prefix(self):
        self.assertEqual(clean_reference_text("hello"), "hello")
        self.assertEqual(clean_reference_text("meta <asr_text> 喂"), "喂")

    def test_tokenize_mixed_text(self):
        tokens = tokenize_mixed_text("喂，你食咗飯未呀？Hello-world 123")
        self.assertIn("Hello-world", tokens)
        self.assertIn("123", tokens)


if __name__ == "__main__":
    unittest.main()
