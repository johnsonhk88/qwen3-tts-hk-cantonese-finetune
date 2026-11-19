import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qwen3_tts_ft.config import apply_cli_overrides, cfg_get, deep_merge, expand_env, load_config


class ConfigTests(unittest.TestCase):
    def test_deep_merge(self):
        base = {"train": {"lr": 1e-4, "batch_size": 1}, "data": {"speaker_mode": "single"}}
        overlay = {"train": {"lr": 2e-4}, "data": {"speaker_mode": "multi"}}
        merged = deep_merge(base, overlay)
        self.assertEqual(merged["train"]["lr"], 2e-4)
        self.assertEqual(merged["train"]["batch_size"], 1)
        self.assertEqual(merged["data"]["speaker_mode"], "multi")

    def test_expand_env_default(self):
        expanded = expand_env({"uri": "${UNSET_TRACKING_URI:-http://localhost:5000}"})
        self.assertEqual(expanded["uri"], "http://localhost:5000")

    def test_cfg_get(self):
        cfg = {"train": {"method": "lora"}}
        self.assertEqual(cfg_get(cfg, "train", "method"), "lora")
        self.assertEqual(cfg_get(cfg, "train", "missing", default=8), 8)

    def test_cli_overrides_skip_none(self):
        cfg = {"train": {"lr": 2e-4}}
        out = apply_cli_overrides(cfg, {"train.lr": None, "train.batch_size": 2})
        self.assertEqual(out["train"]["lr"], 2e-4)
        self.assertEqual(out["train"]["batch_size"], 2)

    def test_load_default_config(self):
        cfg = load_config()
        self.assertEqual(cfg_get(cfg, "train", "method"), "lora")
        self.assertTrue(cfg["_project_root"])

    def test_load_experiment_overlay(self):
        cfg = load_config("configs/experiments/lora_multi.yaml")
        self.assertEqual(cfg_get(cfg, "data", "speaker_mode"), "multi")
        self.assertEqual(cfg_get(cfg, "train", "method"), "lora")
        self.assertIn("multi_lora", cfg_get(cfg, "model", "output_dir"))


if __name__ == "__main__":
    unittest.main()
