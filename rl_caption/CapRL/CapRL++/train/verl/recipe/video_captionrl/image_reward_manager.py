import os

import torch
from verl import DataProto
from verl.utils.groupwise import as_torch_index
from verl.workers.reward_manager.batch import BatchRewardManager

from .image_length_reward import grouped_length_reward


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
        rewards = grouped_length_reward(lengths, qa_scores, same_image & same_qa, coef)

        for row, reward in zip(rows, rewards.tolist(), strict=True):
            row["baseline_score"] = row["score"]
            del row["length_reward"]  # This is the baseline's unweighted bonus.
            row["length_penalty"] = row["qa_reward"] - reward
            row["score"] = reward

        return rows
