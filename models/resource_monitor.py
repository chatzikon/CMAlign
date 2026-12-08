"""Per-request resource monitoring for CMAlign.

Install: pip install psutil
Reports are saved locally; the public API response is not modified.
"""

import json
import os
import shutil
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import psutil
import torch


_GIB = 1024 ** 3


def _gib(value):
    return round(value / _GIB, 3)


def _directory_bytes(path):
    """Sum regular files, ignoring inaccessible paths and symlinks."""
    path = Path(path).expanduser()
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for root, dirs, files in os.walk(path, followlinks=False):
        for name in files:
            item = Path(root) / name
            try:
                if not item.is_symlink():
                    total += item.stat().st_size
            except OSError:
                pass
    return total


class ResourceMonitor:
    def __init__(self, temp_dir, report_dir="resource_reports", sample_seconds=0.5):
        self.temp_dir = Path(temp_dir)
        self.report_dir = Path(report_dir)
        self.sample_seconds = sample_seconds
        self.process = psutil.Process()
        self.started_at = None
        self.start_time = None
        self._stop = threading.Event()
        self._thread = None
        self.peak_rss_bytes = 0
        self.peak_temp_bytes = 0
        self.min_system_available_bytes = None
        self._last_disk_check = 0.0
        self.gpu_available = torch.cuda.is_available()
        self.gpu_name = torch.cuda.get_device_name(0) if self.gpu_available else None
        self.total_vram_bytes = (
            torch.cuda.get_device_properties(0).total_memory
            if self.gpu_available else None
        )

    def _sample(self, force_disk=False):
        try:
            self.peak_rss_bytes = max(self.peak_rss_bytes, self.process.memory_info().rss)
            available = psutil.virtual_memory().available
            if self.min_system_available_bytes is None:
                self.min_system_available_bytes = available
            else:
                self.min_system_available_bytes = min(self.min_system_available_bytes, available)
        except (psutil.Error, OSError):
            pass
        now = time.monotonic()
        if force_disk or now - self._last_disk_check >= 2.0:
            try:
                self.peak_temp_bytes = max(
                    self.peak_temp_bytes, _directory_bytes(self.temp_dir)
                )
            except OSError:
                pass
            self._last_disk_check = now

    def _run(self):
        while not self._stop.wait(self.sample_seconds):
            self._sample()

    def start(self):
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.start_time = time.perf_counter()
        if self.gpu_available:
            # PyTorch's peak counters track GPU memory allocations between samples.
            torch.cuda.reset_peak_memory_stats(0)
        self._sample(force_disk=True)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def finish(self, *, count=None, successful=None, failed=None, outcome="completed"):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
        self._sample(force_disk=True)  # Call before deleting temporary files.

        gpu_allocated = gpu_reserved = None
        if self.gpu_available:
            gpu_allocated = _gib(torch.cuda.max_memory_allocated(0))
            gpu_reserved = _gib(torch.cuda.max_memory_reserved(0))

        report = {
            "report_id": str(uuid.uuid4()),
            "started_at_utc": self.started_at,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "duration_seconds": round(time.perf_counter() - self.start_time, 3),
            "outcome": outcome,
            "images": {"count": count, "successful": successful, "failed": failed},
            "gpu": {
                "name": self.gpu_name,
                "total_vram_gib": _gib(self.total_vram_bytes) if self.total_vram_bytes else None,
                "peak_pytorch_allocated_gib": gpu_allocated,
                "peak_pytorch_reserved_gib": gpu_reserved,
            },
            "ram": {
                "peak_process_rss_gib": _gib(self.peak_rss_bytes),
                "total_system_ram_gib": _gib(psutil.virtual_memory().total),
                "minimum_system_available_gib": _gib(self.min_system_available_bytes)
                if self.min_system_available_bytes is not None else None,
            },
            "disk": {
                "checkpoint_files_gib": _gib(_directory_bytes("checkpoints")),
                "huggingface_cache_gib": _gib(
                    _directory_bytes(os.getenv("HF_HUB_CACHE", os.path.join(
                        os.getenv("HF_HOME", str(Path.home() / ".cache/huggingface")), "hub"
                    )))
                ),
                "peak_request_temp_gib": _gib(self.peak_temp_bytes),
                "available_disk_gib": _gib(shutil.disk_usage(self.report_dir.parent).free),
            },
            "notes": [
                "GPU peak is PyTorch memory on CUDA device 0, not other GPU processes.",
                "CPU RAM and temporary storage are sampled; brief peaks may be missed.",
                "GPU peak statistics are process-wide; avoid overlapping monitored requests.",
                "Checkpoint and Hugging Face cache measurements may omit custom paths.",
            ],
        }
        self.report_dir.mkdir(parents=True, exist_ok=True)
        file_path = self.report_dir / f"resource_{report['report_id']}.json"
        file_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return file_path