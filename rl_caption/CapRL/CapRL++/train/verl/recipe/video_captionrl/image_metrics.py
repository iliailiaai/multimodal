"""Per-step monitoring for image caption GRPO."""

from collections import defaultdict, deque

import numpy as np


_QA_SCORES = (0, 0.25, 0.5, 0.75, 1)


def _length_stats(prefix: str, values: np.ndarray) -> dict[str, float | int]:
    return {
        f"{prefix}/mean": float(np.mean(values)),
        f"{prefix}/min": values.min().item(),
        f"{prefix}/max": values.max().item(),
        f"{prefix}/median": float(np.median(values)),
        f"{prefix}/p95": float(np.percentile(values, 95)),
    }


def _qa_span_metrics(scope: str, spans: list[int]) -> dict[str, float | int]:
    """Summarize the length spans of nonempty QA groups in one batch."""

    prefix = f"grpo/qa_group/{scope}"
    nonempty_spans = np.asarray(spans, dtype=np.int64)
    positive_spans = nonempty_spans[nonempty_spans > 0]
    metrics = {
        f"{prefix}/nonempty_groups": nonempty_spans.size,
        f"{prefix}/positive_span_groups": positive_spans.size,
    }

    for name, values in (("span", nonempty_spans), ("positive_span", positive_spans)):
        if not values.size:
            continue

        metrics[f"{prefix}/{name}_mean_tokens"] = float(values.mean())

        if scope == "all":
            for limit in (64, 128, 256):
                metrics[f"{prefix}/{name}_lt_{limit}_pct"] = 100 * np.count_nonzero(values < limit) / values.size

    return metrics


def _qa_metrics(lengths_by_image: dict[str, dict[float, list[int]]]) -> dict[str, float | int]:
    """Average QA fractions by image and collect length spans for the five four-question scores."""

    spans_by_score: dict[float, list[int]] = {score: [] for score in _QA_SCORES}
    qa_fractions = dict.fromkeys(_QA_SCORES, 0.0)

    for groups in lengths_by_image.values():
        image_size = sum(len(lengths) for lengths in groups.values())

        for score, lengths in groups.items():
            qa_fractions[score] = qa_fractions.get(score, 0.0) + len(lengths) / image_size

            if score in spans_by_score:
                spans_by_score[score].append(max(lengths) - min(lengths))

    metrics = {
        f"grpo/qa_score_pct/{str(score).removesuffix('.0')}": 100 * fraction / len(lengths_by_image)
        for score, fraction in qa_fractions.items()
    }
    all_spans = [span for spans in spans_by_score.values() for span in spans]
    metrics.update(_qa_span_metrics("all", all_spans))

    for score, spans in spans_by_score.items():
        metrics.update(_qa_span_metrics(str(score), spans))

    return metrics


class ImageGRPOMetrics:
    def __init__(self):
        self.reward_history = deque(maxlen=50)
        self.qa_history = deque(maxlen=50)

    def update(self, image_ids, rewards, caption_lengths, image_lengths, step_metrics, *, qa_scores):
        """Group by rollout UID because batch balancing may reorder captions."""

        caption_lengths = np.asarray(caption_lengths, dtype=np.int64)
        image_lengths = np.asarray(image_lengths, dtype=np.int64)

        if image_lengths.shape != caption_lengths.shape or image_lengths.shape != (len(image_ids),):
            raise ValueError("Expected one caption length and one image length per rollout")

        if np.any(image_lengths <= 0):
            raise ValueError("Each image prompt must contain visual tokens")

        rewards_by_image = defaultdict(list)
        lengths_by_image = defaultdict(dict)

        for image_id, reward, score, length in zip(image_ids, rewards, qa_scores, caption_lengths, strict=True):
            rewards_by_image[image_id].append(reward)
            lengths_by_image[image_id].setdefault(float(score), []).append(int(length))

        tied = [min(group) == max(group) for group in rewards_by_image.values()]
        spreads = [np.std(group, ddof=1) if len(group) > 1 else 0.0 for group in rewards_by_image.values()]
        _, first_per_image = np.unique(image_ids, return_index=True)
        ratios = caption_lengths / image_lengths

        self.reward_history.append(step_metrics["critic/rewards/mean"])
        self.qa_history.append(step_metrics["reward_decomp/qa_reward/mean"])

        return {
            "grpo/tied_group_fraction": float(np.mean(tied)),
            "grpo/group_reward_std_mean": float(np.mean(spreads)),
            **_qa_metrics(lengths_by_image),
            **_length_stats("caption_tokens", caption_lengths),
            "caption_tokens/over_2048_fraction": float(np.mean(caption_lengths > 2048)),
            **_length_stats("image_tokens", image_lengths[first_per_image]),
            **_length_stats("caption_to_image_token_ratio", ratios),
            "train/reward_mean_50_steps": float(np.mean(self.reward_history)),
            "train/qa_mean_50_steps": float(np.mean(self.qa_history)),
        }
