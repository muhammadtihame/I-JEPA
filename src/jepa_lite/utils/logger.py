"""Structured logging utilities (console, CSV, JSONL, optional TB/W&B)."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any


def get_logger(name: str = "jepa_lite", level: int = logging.INFO) -> logging.Logger:
    """Return a configured console logger without duplicating handlers."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


class MetricLogger:
    """Append-only CSV and JSONL metric writer with optional TB/W&B hooks."""

    def __init__(
        self,
        output_dir: str | Path,
        csv_enabled: bool = True,
        jsonl_enabled: bool = True,
        tensorboard: bool = False,
        wandb: bool = False,
        experiment_name: str = "jepa-lite",
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.output_dir / "metrics.csv"
        self.jsonl_path = self.output_dir / "metrics.jsonl"
        self.csv_enabled = csv_enabled
        self.jsonl_enabled = jsonl_enabled
        self._csv_fieldnames: list[str] | None = None
        self._tb_writer: Any = None
        self._wandb_run: Any = None

        if self.csv_path.exists() and self.csv_path.stat().st_size > 0:
            with self.csv_path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                if header:
                    self._csv_fieldnames = list(header)

        if tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self._tb_writer = SummaryWriter(log_dir=str(self.output_dir / "tb"))
            except ImportError:
                get_logger().warning("TensorBoard requested but not installed; skipping.")

        if wandb:
            try:
                import wandb as wb

                self._wandb_run = wb.init(project="jepa-lite", name=experiment_name)
            except ImportError:
                get_logger().warning("Weights & Biases requested but not installed; skipping.")

    def log(self, metrics: dict[str, Any], step: int | None = None) -> None:
        """Record a dictionary of scalar metrics."""
        clean: dict[str, Any] = {}
        for k, v in metrics.items():
            if hasattr(v, "item"):
                clean[k] = float(v.item())
            elif isinstance(v, (int, float, str, bool)) or v is None:
                clean[k] = v
            else:
                clean[k] = str(v)

        if self.jsonl_enabled:
            with self.jsonl_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(clean) + "\n")

        if self.csv_enabled:
            if self._csv_fieldnames is None:
                self._csv_fieldnames = list(clean.keys())
                with self.csv_path.open("w", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=self._csv_fieldnames)
                    writer.writeheader()
                    writer.writerow(clean)
            else:
                new_keys = [k for k in clean if k not in self._csv_fieldnames]
                if new_keys:
                    # Expand CSV header safely while preserving prior rows
                    existing_rows: list[dict[str, Any]] = []
                    if self.csv_path.exists():
                        with self.csv_path.open("r", encoding="utf-8", newline="") as f:
                            existing_rows = list(csv.DictReader(f))
                    self._csv_fieldnames.extend(new_keys)
                    with self.csv_path.open("w", encoding="utf-8", newline="") as f:
                        writer = csv.DictWriter(f, fieldnames=self._csv_fieldnames)
                        writer.writeheader()
                        writer.writerows(existing_rows)
                        writer.writerow(clean)
                else:
                    with self.csv_path.open("a", encoding="utf-8", newline="") as f:
                        writer = csv.DictWriter(f, fieldnames=self._csv_fieldnames)
                        writer.writerow(clean)

        if self._tb_writer is not None and step is not None:
            for k, v in clean.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    self._tb_writer.add_scalar(k, v, step)

        if self._wandb_run is not None:
            self._wandb_run.log(clean, step=step)

    def close(self) -> None:
        if self._tb_writer is not None:
            self._tb_writer.close()
        if self._wandb_run is not None:
            self._wandb_run.finish()
