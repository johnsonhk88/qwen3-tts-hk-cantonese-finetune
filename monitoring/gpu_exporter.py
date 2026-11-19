#!/usr/bin/env python3
"""Export NVIDIA GPU metrics for Prometheus (NVML). Run on the GPU host."""

from __future__ import annotations

import argparse
import time

from prometheus_client import Gauge, start_http_server

try:
    import pynvml
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Missing NVML bindings. On the GPU machine run:\n"
        "  pip install -r monitoring/requirements.txt"
    ) from exc

UTIL = Gauge("gpu_utilization_percent", "GPU SM utilization percent", ["gpu", "name"])
MEM_USED = Gauge("gpu_memory_used_bytes", "Used framebuffer memory", ["gpu", "name"])
MEM_TOTAL = Gauge("gpu_memory_total_bytes", "Total framebuffer memory", ["gpu", "name"])
TEMP = Gauge("gpu_temperature_celsius", "GPU temperature", ["gpu", "name"])
POWER = Gauge("gpu_power_watts", "GPU power draw", ["gpu", "name"])


def _name(handle) -> str:
    raw = pynvml.nvmlDeviceGetName(handle)
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return str(raw)


def collect() -> None:
    pynvml.nvmlInit()
    try:
        count = pynvml.nvmlDeviceGetCount()
        for index in range(count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            name = _name(handle)
            labels = {"gpu": str(index), "name": name}
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            UTIL.labels(**labels).set(util.gpu)
            MEM_USED.labels(**labels).set(mem.used)
            MEM_TOTAL.labels(**labels).set(mem.total)
            try:
                TEMP.labels(**labels).set(
                    pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                )
            except pynvml.NVMLError:
                pass
            try:
                POWER.labels(**labels).set(pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0)
            except pynvml.NVMLError:
                pass
    finally:
        pynvml.nvmlShutdown()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prometheus NVIDIA GPU exporter (NVML)")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9401)
    parser.add_argument("--interval", type=float, default=2.0)
    args = parser.parse_args(argv)
    start_http_server(args.port, addr=args.host)
    print(f"GPU exporter listening on http://{args.host}:{args.port}/metrics")
    while True:
        try:
            collect()
        except pynvml.NVMLError as exc:
            print(f"NVML collect failed: {exc}")
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
