import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qwen3_tts_ft.train.speakers import (
    build_first_ref_audio_map,
    build_speaker_slot_map,
    require_speaker_ids,
)


class SpeakerMapTests(unittest.TestCase):
    def test_slot_map_sorted(self):
        train_data = [
            {"speaker_id": "spk_115", "ref_audio": "./audio/b.wav"},
            {"speaker_id": "spk_021", "ref_audio": "./audio/a.wav"},
            {"speaker_id": "spk_115", "ref_audio": "./audio/b.wav"},
        ]
        self.assertEqual(
            build_speaker_slot_map(train_data, start_slot=3000),
            {"spk_021": 3000, "spk_115": 3001},
        )

    def test_first_ref_audio_map(self):
        train_data = [
            {"speaker_id": "spk_115", "ref_audio": "./audio/b.wav"},
            {"speaker_id": "spk_021", "ref_audio": "./audio/a.wav"},
            {"speaker_id": "spk_115", "ref_audio": "./audio/b.wav"},
        ]
        self.assertEqual(
            build_first_ref_audio_map(train_data),
            {"spk_115": "./audio/b.wav", "spk_021": "./audio/a.wav"},
        )

    def test_conflicting_ref_audio(self):
        with self.assertRaisesRegex(ValueError, "conflicting ref_audio"):
            build_first_ref_audio_map(
                [
                    {"speaker_id": "spk_001", "ref_audio": "./audio/1.wav"},
                    {"speaker_id": "spk_001", "ref_audio": "./audio/2.wav"},
                ]
            )

    def test_require_speaker_ids(self):
        with self.assertRaisesRegex(ValueError, "speaker_id"):
            require_speaker_ids([{"audio": "a.wav"}])


if __name__ == "__main__":
    unittest.main()
