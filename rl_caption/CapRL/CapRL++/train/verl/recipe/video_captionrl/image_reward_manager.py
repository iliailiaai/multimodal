import os

import torch
from verl import DataProto
from verl.utils.groupwise import as_torch_index
from verl.workers.reward_manager.batch import BatchRewardManager

from .image_length_reward import DEFAULT_LENGTH_TAU, grouped_length_reward
from .reward_fn import _length_reward_weight


class ImageQALengthRewardManager(BatchRewardManager):
    """Score caption length relative to rollouts of the same image with equal QA."""

    def verify(self, data: DataProto) -> list[dict[str, float | int]]:

        rows = super().verify(data)
        qa_scores = torch.tensor([row["qa_reward"] for row in rows], dtype=torch.float64)
        lengths = torch.tensor([row["cap_tokens"] for row in rows], dtype=torch.long)
        image_ids = as_torch_index(data.non_tensor_batch["uid"], device=qa_scores.device)

        same_image = image_ids[:, None] == image_ids[None, :]
        same_qa = qa_scores[:, None] == qa_scores[None, :]

        coef = float(os.environ["REWARD_LENGTH_WEIGHT"])
        tau = int(os.environ.get("REWARD_LENGTH_TAU", DEFAULT_LENGTH_TAU))
        grouped_rewards = grouped_length_reward(lengths, qa_scores, same_image & same_qa, coef, tau)

        bonus_weight = _length_reward_weight()

        for row, grouped_reward in zip(rows, grouped_rewards.tolist(), strict=True):
            length_bonus = bonus_weight * row["length_reward"]
            row["baseline_score"] = row["score"]
            row["length_penalty"] = row["qa_reward"] - grouped_reward
            row["score"] = grouped_reward + length_bonus

        return rows
