import os
import unittest
from unittest.mock import Mock, patch

import torch
from recipe.video_captionrl.image_reward_manager import ImageQALengthRewardManager
from verl import DataProto
from verl.workers.reward_manager.batch import BatchRewardManager


class ImageRewardManagerTests(unittest.TestCase):
    def test_both_modes_score_the_same_interleaved_rollouts(self) -> None:

        uids = ["A", "B", "A", "B", "A", "A", "B"]
        qa_scores = [0.75, 0.75, 0.75, 0.75, 0.0, 0.0, 0.50]
        lengths = torch.tensor([2, 4, 4, 6, 6, 0, 1])
        coef = 0.4
        rows = [
            {"qa_reward": qa, "cap_tokens": length, "length_reward": 1.0, "score": qa + coef}
            for qa, length in zip(qa_scores, lengths.tolist(), strict=True)
        ]

        # Include EOS after the caption, even when the caption is empty.
        prompts = torch.ones(len(uids), 1, dtype=torch.long)
        response_mask = torch.arange(7) <= lengths[:, None]
        response_ids = response_mask.long()
        response_ids[torch.arange(len(uids)), lengths] = 2
        data = DataProto.from_dict(
            tensors={
                "prompts": prompts,
                "responses": response_ids,
                "attention_mask": torch.cat([prompts, response_mask], dim=1),
            },
            non_tensors={
                "uid": uids,
                "data_source": ["caprl_image"] * len(uids),
                "reward_model": [{"ground_truth": []} for _ in uids],
            },
        )

        scorer = Mock(side_effect=lambda **kwargs: [row.copy() for row in rows])
        tokenizer = Mock()
        baseline = BatchRewardManager(tokenizer, 0, scorer)(data, return_dict=True)

        with patch.dict(os.environ, {"REWARD_LENGTH_WEIGHT": str(coef)}):
            grouped = ImageQALengthRewardManager(tokenizer, 0, scorer)(data, return_dict=True)

        rewards = torch.tensor([0.75, 0.75, 0.35, 0.35, 0.0, 0.0, 0.50])
        expected = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        expected[torch.arange(len(uids)), lengths] = rewards
        torch.testing.assert_close(grouped["reward_tensor"], expected)

        info = grouped["reward_extra_info"]
        baseline_rewards = baseline["reward_tensor"].sum(dim=-1)
        torch.testing.assert_close(baseline_rewards, torch.tensor(qa_scores) + coef)
        torch.testing.assert_close(torch.tensor(info["baseline_score"]), baseline_rewards)
        torch.testing.assert_close(torch.tensor(info["length_penalty"]), torch.tensor(qa_scores) - rewards)
        self.assertEqual(info["qa_reward"], qa_scores)
        self.assertEqual(info["cap_tokens"], lengths.tolist())
        self.assertNotIn("baseline_score", baseline["reward_extra_info"])
        self.assertNotIn("length_reward", info)
        self.assertEqual(scorer.call_count, 2)
