import json

import numpy as np
import torch

from verl.utils.tracking import FileLogger


def test_file_logger_writes_tensor_metrics_each_step(tmp_path, monkeypatch):

    path = tmp_path / "metrics.jsonl"
    monkeypatch.setenv("VERL_FILE_LOGGER_PATH", str(path))
    logger = FileLogger("caprl", "image_grpo")

    try:
        logger.log({"loss": torch.tensor(1.5), "counts": np.array([2, 3])}, step=1)
        logger.log({"loss": np.float32(0.5)}, step=2)
        rows = [json.loads(line) for line in path.read_text().splitlines()]
    finally:
        logger.finish()

    assert rows == [
        {"step": 1, "data": {"loss": 1.5, "counts": [2, 3]}},
        {"step": 2, "data": {"loss": 0.5}},
    ]
