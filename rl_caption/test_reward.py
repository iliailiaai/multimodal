import unittest

import torch

from rl_caption.reward import qa_token_reward


def padded_tokens(lengths: torch.Tensor) -> torch.Tensor:
    """Build rollouts with nonzero token IDs followed by zero padding."""

    token_ids = torch.arange(1, lengths.max().item() + 1)

    return torch.where(token_ids <= lengths.unsqueeze(-1), token_ids, 0)


class QATokenRewardTests(unittest.TestCase):
    def test_two_images_have_separate_length_ranges_for_each_qa_score(self) -> None:

        tokens = torch.tensor([
            [
                [11, 12, 0, 0, 0, 0],
                [21, 22, 23, 24, 25, 0],
                [31, 32, 33, 34, 0, 0],
            ],
            [
                [41, 42, 43, 44, 45, 46],
                [51, 52, 53, 54, 55, 0],
                [61, 0, 0, 0, 0, 0],
            ],
        ]).unsqueeze(0)
        qa_scores = torch.tensor([
            [0.75, 0.50, 0.75],
            [0.75, 0.75, 0.50],
        ]).reshape(1, 2, 3, 1)

        rewards = qa_token_reward((tokens, qa_scores), tau=1)

        expected = torch.tensor([[[0.75, 0.50, 0.55], [0.55, 0.75, 0.50]]])
        torch.testing.assert_close(rewards, expected)

    def test_interleaved_qa_groups_use_their_own_minimum_and_maximum(self) -> None:

        tokens = padded_tokens(torch.tensor([[[2, 4, 4, 6, 6, 12]]]))
        qa_scores = torch.tensor([0.75, 1.0, 0.75, 1.0, 0.75, 1.0]).reshape(1, 1, 6, 1)

        rewards = qa_token_reward((tokens, qa_scores), tau=4)

        # A four-token rollout is the midpoint of the 0.75 group and the shortest in the 1.0 group.
        expected = torch.tensor([[[0.75, 1.0, 0.65, 0.95, 0.55, 0.80]]])
        torch.testing.assert_close(rewards, expected)

    def test_reordering_rollouts_reorders_their_rewards(self) -> None:

        tokens = padded_tokens(torch.tensor([[[1, 4, 3, 2]]]))
        qa_scores = torch.tensor([0.75, 0.50, 0.75, 0.50]).reshape(1, 1, 4, 1)

        order = [2, 0, 3, 1]
        reordered_tokens = tokens[:, :, order, :]
        reordered_qa_scores = qa_scores[:, :, order, :]

        rewards = qa_token_reward((tokens, qa_scores))
        reordered_rewards = qa_token_reward((reordered_tokens, reordered_qa_scores))

        torch.testing.assert_close(reordered_rewards, rewards[:, :, order])

    def test_penalty_scales_with_relative_length_and_coefficient(self) -> None:

        tokens = padded_tokens(torch.tensor([[[1, 2, 3, 5]]]))
        qa_scores = torch.full((1, 1, 4, 1), 0.75)
        cases = [
            (0.0, [0.75, 0.75, 0.75, 0.75]),
            (0.2, [0.75, 0.70, 0.65, 0.55]),
            (0.4, [0.75, 0.65, 0.55, 0.35]),
        ]

        for coefficient, expected_scores in cases:
            with self.subTest(coef=coefficient):
                rewards = qa_token_reward((tokens, qa_scores), coef=coefficient, tau=1)

                expected = torch.tensor([[expected_scores]])
                torch.testing.assert_close(rewards, expected)

    def test_equal_lengths_within_each_qa_group_have_no_penalty(self) -> None:

        tokens = padded_tokens(torch.tensor([[[2, 0, 2, 0]]]))
        qa_scores = torch.tensor([1.0, 0.5, 1.0, 0.5]).reshape(1, 1, 4, 1)

        rewards = qa_token_reward((tokens, qa_scores))

        torch.testing.assert_close(rewards, torch.tensor([[[1.0, 0.5, 1.0, 0.5]]]))

    def test_one_token_span_scales_down_the_penalty_for_tied_longest_rollouts(self) -> None:

        tokens = padded_tokens(torch.tensor([[[401, 400, 401, 400]]]))
        qa_scores = torch.full((1, 1, 4, 1), 0.75)

        rewards = qa_token_reward((tokens, qa_scores))

        torch.testing.assert_close(rewards, torch.tensor([[[0.746875, 0.75, 0.746875, 0.75]]]))

    def test_spans_below_at_and_above_the_default_tau(self) -> None:

        lengths = torch.tensor([[[500, 516, 532], [500, 532, 564], [500, 564, 628]]])
        tokens = padded_tokens(lengths)
        qa_scores = torch.full((1, 3, 3, 1), 0.5)

        rewards = qa_token_reward((tokens, qa_scores))

        expected = torch.tensor([[[0.5, 0.45, 0.4], [0.5, 0.4, 0.3], [0.5, 0.4, 0.3]]])
        torch.testing.assert_close(rewards, expected)

    def test_tau_must_be_at_least_one_token(self) -> None:

        tokens = padded_tokens(torch.tensor([[[1, 1]]]))
        qa_scores = torch.ones(1, 1, 2, 1)

        for tau in (0, -1):
            with self.subTest(tau=tau), self.assertRaisesRegex(ValueError, "tau"):
                qa_token_reward((tokens, qa_scores), tau=tau)

    def test_single_rollout_keeps_its_score_and_rollout_dimension(self) -> None:

        tokens = padded_tokens(torch.tensor([[[1], [3]]]))
        qa_scores = torch.full((1, 2, 1, 1), 0.75)

        rewards = qa_token_reward((tokens, qa_scores))

        torch.testing.assert_close(rewards, torch.tensor([[[0.75], [0.75]]]))

    def test_zero_qa_gives_zero_reward_for_every_length(self) -> None:

        tokens = padded_tokens(torch.tensor([[[0, 1, 2]]]))
        qa_scores = torch.zeros(1, 1, 3, 1)

        rewards = qa_token_reward((tokens, qa_scores))

        torch.testing.assert_close(rewards, torch.zeros(1, 1, 3), rtol=0, atol=0)

    def test_reward_stops_at_zero_when_the_penalty_reaches_or_exceeds_qa(self) -> None:

        tokens = padded_tokens(torch.tensor([[[100, 116, 132, 148, 164]]]))
        qa_scores = torch.full((1, 1, 5, 1), 0.25)

        rewards = qa_token_reward((tokens, qa_scores), coef=0.5)

        expected = torch.tensor([[[0.25, 0.125, 0.0, 0.0, 0.0]]])
        torch.testing.assert_close(rewards, expected, rtol=0, atol=0)

    def test_all_padding_image_keeps_qa_with_different_padding_widths(self) -> None:

        tokens = padded_tokens(torch.tensor([[[0, 0, 0], [1, 3, 2]]]))
        qa_scores = torch.full((1, 2, 3, 1), 0.5)
        expected = torch.tensor([[[0.5, 0.5, 0.5], [0.5, 0.49375, 0.496875]]])

        for extra_padding in (0, 7):
            with self.subTest(extra_padding=extra_padding):
                padded_input = torch.nn.functional.pad(tokens, (0, extra_padding))

                rewards = qa_token_reward((padded_input, qa_scores))

                torch.testing.assert_close(rewards, expected)

    def test_batches_with_32_rollouts_per_image_are_independent(self) -> None:

        # A three-token step gives each group a 93-token span and the full length penalty.
        lengths_by_batch = 3 * torch.stack([
            torch.arange(1, 33),
            torch.arange(64, 32, -1),
        ])
        lengths = lengths_by_batch.unsqueeze(1).expand(2, 4, 32)
        tokens = padded_tokens(lengths)
        qa_scores = torch.ones(2, 4, 32, 1)

        rewards = qa_token_reward((tokens, qa_scores))

        expected_by_batch = torch.stack([
            torch.linspace(1.0, 0.8, 32),
            torch.linspace(0.8, 1.0, 32),
        ])
        expected = expected_by_batch.unsqueeze(1).expand(2, 4, 32)
        torch.testing.assert_close(rewards, expected)


if __name__ == "__main__":
    unittest.main()
