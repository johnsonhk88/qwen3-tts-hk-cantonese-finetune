"""MLflow helpers used by train and eval stages."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping

import mlflow

from qwen3_tts_ft.config import cfg_get


def flatten_params(cfg: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in cfg.items():
        if key.startswith("_"):
            continue
        name = f"{prefix}{key}" if not prefix else f"{prefix}.{key}"
        if isinstance(value, Mapping):
            out.update(flatten_params(value, name))
        elif isinstance(value, (str, int, float, bool)) or value is None:
            out[name] = value
    return out


def setup_mlflow(cfg: Mapping[str, Any], default_experiment: str) -> str:
    tracking_uri = cfg_get(cfg, "run", "tracking_uri", default="http://localhost:5000")
    experiment = cfg_get(cfg, "run", "experiment", default=default_experiment)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    try:
        mlflow.config.enable_async_logging()
    except Exception:
        pass
    print(f"Using MLflow tracking URI: {tracking_uri} experiment={experiment}")
    return tracking_uri


@contextmanager
def start_run(run_name: str, params: Mapping[str, Any] | None = None, log: bool = True) -> Iterator[None]:
    with mlflow.start_run(run_name=run_name):
        if log and params:
            safe = {k: v for k, v in params.items() if v is not None and not str(k).startswith("_")}
            # MLflow param values must be short strings
            trimmed = {k: str(v)[:500] for k, v in list(safe.items())[:200]}
            mlflow.log_params(trimmed)
        yield


def log_metrics(metrics: Mapping[str, Any], step: int | None = None) -> None:
    numeric = {}
    for key, value in metrics.items():
        if isinstance(value, (int, float)):
            numeric[key] = float(value)
    if numeric:
        mlflow.log_metrics(numeric, step=step)


def log_artifact_dir(path: str | Path, artifact_path: str | None = None) -> None:
    target = Path(path)
    if target.exists():
        mlflow.log_artifacts(str(target), artifact_path=artifact_path)
