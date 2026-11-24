"""Per-step monitoring for image caption GRPO."""

from collections import Counter, defaultdict, deque

import numpy as np


def _length_stats(prefix: str, values: np.ndarray) -> dict[str, float | int]:
    return {
        f"{prefix}/mean": float(np.mean(values)),
        f"{prefix}/min": values.min().item(),
        f"{prefix}/max": values.max().item(),
        f"{prefix}/median": float(np.median(values)),
        f"{prefix}/p95": float(np.percentile(values, 95)),
    }


class ImageGRPOMetrics:
    def __init__(self):
        self.reward_history = deque(maxlen=50)
        self.qa_history = deque(maxlen=50)

    def update(self, image_ids, rewards, caption_lengths, image_lengths, step_metrics, *, qa_scores):
        """Group by rollout UID because batch balancing may reorder captions."""

        groups = defaultdict(list)
        qa_groups = defaultdict(Counter)
        for image_id, reward, qa_score in zip(image_ids, rewards, qa_scores, strict=True):
            groups[image_id].append(reward)
            qa_groups[image_id][float(qa_score)] += 1

        qa_fractions = dict.fromkeys((0.0, 0.25, 0.5, 0.75, 1.0), 0.0)
        for qa_counts in qa_groups.values():
            group_size = qa_counts.total()
            for score, count in qa_counts.items():
                qa_fractions[score] = qa_fractions.get(score, 0.0) + count / group_size

        qa_percentages = {
            f"grpo/qa_score_pct/{str(score).removesuffix('.0')}": 100 * fraction / len(qa_groups)
            for score, fraction in qa_fractions.items()
        }

        tied = [min(group) == max(group) for group in groups.values()]
        spreads = [np.std(group, ddof=1) if len(group) > 1 else 0.0 for group in groups.values()]
        caption_lengths = np.asarray(caption_lengths, dtype=np.int64)
        image_lengths = np.asarray(image_lengths, dtype=np.int64)

        if image_lengths.shape != caption_lengths.shape or image_lengths.shape != (len(image_ids),):
            raise ValueError("Expected one caption length and one image length per rollout")

        if np.any(image_lengths <= 0):
            raise ValueError("Each image prompt must contain visual tokens")

        _, first_per_image = np.unique(image_ids, return_index=True)
        ratios = caption_lengths / image_lengths
        self.reward_history.append(step_metrics["critic/rewards/mean"])
        self.qa_history.append(step_metrics["reward_decomp/qa_reward/mean"])

        return {
            "grpo/tied_group_fraction": float(np.mean(tied)),
            "grpo/group_reward_std_mean": float(np.mean(spreads)),
            **qa_percentages,
            **_length_stats("caption_tokens", caption_lengths),
            "caption_tokens/over_2048_fraction": float(np.mean(caption_lengths > 2048)),
            **_length_stats("image_tokens", image_lengths[first_per_image]),
            **_length_stats("caption_to_image_token_ratio", ratios),
            "train/reward_mean_50_steps": float(np.mean(self.reward_history)),
            "train/qa_mean_50_steps": float(np.mean(self.qa_history)),
        }
