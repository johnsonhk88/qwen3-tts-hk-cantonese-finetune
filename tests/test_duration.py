import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import numpy as np
    import soundfile as sf
    from qwen3_tts_ft.data.duration import check_samples
except ImportError:
    np = None
    sf = None
    check_samples = None


class DurationTests(unittest.TestCase):
    @unittest.skipIf(check_samples is None, "numpy/soundfile not installed")
    def test_keeps_in_range_and_drops_short(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            short = tmp_path / "short.wav"
            ok = tmp_path / "ok.wav"
            sr = 16000
            sf.write(short, np.zeros(sr, dtype=np.float32), sr)
            sf.write(ok, np.zeros(sr * 8, dtype=np.float32), sr)
            samples = [
                {"audio": str(short), "text": "too short", "ref_audio": str(short)},
                {"audio": str(ok), "text": "ok", "ref_audio": str(ok)},
                {"audio": str(tmp_path / "missing.wav"), "text": "gone"},
            ]
            kept, df = check_samples(samples, min_duration=5.0, max_duration=30.0)
            self.assertEqual(len(kept), 1)
            self.assertEqual(kept[0]["text"], "ok")
            self.assertIn("too_short", set(df["status"]))
            self.assertIn("missing", set(df["status"]))
            self.assertIn("kept", set(df["status"]))


if __name__ == "__main__":
    unittest.main()
