"""Per-step monitoring for image caption GRPO."""

from collections import defaultdict, deque

import numpy as np


class ImageGRPOMetrics:
    def __init__(self):
        self.reward_history = deque(maxlen=50)
        self.qa_history = deque(maxlen=50)

    def update(self, image_ids, rewards, caption_lengths, step_metrics):
        """Group by rollout UID because batch balancing may reorder captions."""

        groups = defaultdict(list)
        for image_id, reward in zip(image_ids, rewards, strict=True):
            groups[image_id].append(reward)

        tied = [min(group) == max(group) for group in groups.values()]
        spreads = [np.std(group, ddof=1) if len(group) > 1 else 0.0 for group in groups.values()]
        lengths = np.asarray(caption_lengths, dtype=np.int64)
        self.reward_history.append(step_metrics["critic/rewards/mean"])
        self.qa_history.append(step_metrics["reward_decomp/qa_reward/mean"])

        return {
            "grpo/tied_group_fraction": float(np.mean(tied)),
            "grpo/group_reward_std_mean": float(np.mean(spreads)),
            "caption_tokens/mean": float(np.mean(lengths)),
            "caption_tokens/min": int(lengths.min()),
            "caption_tokens/max": int(lengths.max()),
            "caption_tokens/median": float(np.median(lengths)),
            "caption_tokens/p95": float(np.percentile(lengths, 95)),
            "caption_tokens/over_2048_fraction": float(np.mean(lengths > 2048)),
            "train/reward_mean_50_steps": float(np.mean(self.reward_history)),
            "train/qa_mean_50_steps": float(np.mean(self.qa_history)),
        }
