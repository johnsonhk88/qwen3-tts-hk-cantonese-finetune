"""MLflow helpers. Import is lazy so CPU unit tests do not need mlflow."""

from __future__ import annotations

from typing import Any

__all__ = ["setup_mlflow", "start_run"]


def __getattr__(name: str) -> Any:
    if name in {"setup_mlflow", "start_run"}:
        from qwen3_tts_ft.tracking.mlflow_utils import setup_mlflow, start_run

        return setup_mlflow if name == "setup_mlflow" else start_run
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
