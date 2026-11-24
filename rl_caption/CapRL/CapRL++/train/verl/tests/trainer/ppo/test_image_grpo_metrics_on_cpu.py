import unittest

from recipe.video_captionrl.image_metrics import ImageGRPOMetrics


class TestImageGRPOMetrics(unittest.TestCase):
    def test_interleaved_groups_and_caption_lengths(self):

        metrics = ImageGRPOMetrics().update(
            ["one", "two", "two", "one"],
            [0.5, 0.0, 1.0, 0.5],
            [31, 32, 2048, 3000],
            [100, 200, 200, 100],
            {"critic/rewards/mean": 0.5, "reward_decomp/qa_reward/mean": 0.3},
            qa_scores=[0.25, 0, 0.75, 0.25],
        )

        self.assertEqual(metrics["grpo/tied_group_fraction"], 0.5)
        self.assertAlmostEqual(metrics["grpo/group_reward_std_mean"], 0.5**0.5 / 2)
        self.assertEqual(metrics["caption_tokens/over_2048_fraction"], 0.25)
        self.assertEqual(metrics["caption_tokens/median"], 1040)
        self.assertAlmostEqual(metrics["caption_tokens/p95"], 2857.2)
        self.assertEqual(metrics["caption_tokens/min"], 31)
        self.assertEqual(metrics["caption_tokens/max"], 3000)
        self.assertEqual(metrics["caption_tokens/mean"], 1277.75)

    def test_image_lengths_and_pairwise_ratios(self):

        metrics = ImageGRPOMetrics().update(
            ["large", "small", "large"],
            [0.5, 0.5, 0.5],
            [0, 100, 200],
            [400, 100, 400],
            {"critic/rewards/mean": 0.5, "reward_decomp/qa_reward/mean": 0.5},
            qa_scores=[0, 1, 0.5],
        )

        expected = {
            "image_tokens": [250, 100, 400, 250, 385],
            "caption_to_image_token_ratio": [0.5, 0, 1, 0.5, 0.95],
        }

        for prefix, values in expected.items():
            for stat, value in zip(["mean", "min", "max", "median", "p95"], values, strict=True):
                self.assertAlmostEqual(metrics[f"{prefix}/{stat}"], value)

    def test_rolling_window_drops_oldest_step(self):

        history = ImageGRPOMetrics()
        for step in range(51):
            reward = float(step == 0)
            metrics = history.update(
                ["a", "a"],
                [reward, reward],
                [8, 8],
                [100, 100],
                {"critic/rewards/mean": reward, "reward_decomp/qa_reward/mean": 1 - reward},
                qa_scores=[1 - reward, 1 - reward],
            )

        self.assertEqual(metrics["train/reward_mean_50_steps"], 0.0)
        self.assertEqual(metrics["train/qa_mean_50_steps"], 1.0)

    def test_qa_score_percentages_weight_each_image_equally(self):

        metrics = ImageGRPOMetrics().update(
            ["one", "two", "one", "one", "two", "one", "one", "one", "one", "one"],
            [0.6] * 10,
            [120] * 10,
            [100] * 10,
            {"critic/rewards/mean": 0.6, "reward_decomp/qa_reward/mean": 0.5},
            qa_scores=[0, 1, 0.25, 0.25, 1, 0.25, 0.5, 0.5, 0.75, 0.75],
        )

        expected = {"0": 6.25, "0.25": 18.75, "0.5": 12.5, "0.75": 12.5, "1": 50.0}
        actual = {
            name.removeprefix("grpo/qa_score_pct/"): value
            for name, value in metrics.items()
            if name.startswith("grpo/qa_score_pct/")
        }
        self.assertEqual(actual, expected)
        self.assertEqual(sum(actual.values()), 100.0)
