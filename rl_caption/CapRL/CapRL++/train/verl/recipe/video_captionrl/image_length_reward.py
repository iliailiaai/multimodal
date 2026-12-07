import torch


def qa_token_reward(objects: tuple[torch.Tensor, torch.Tensor], coef: float = 0.2) -> torch.Tensor:
    """В учебном батче токены имеют форму [B, image, rollout, T], QA — [B, image, rollout, 1]."""

    tokens, qa_scores = objects
    lengths = (tokens != 0).sum(dim=3)
    qa_scores = qa_scores[:, :, :, 0]
    same_qa = qa_scores[:, :, :, None] == qa_scores[:, :, None, :]

    return grouped_length_reward(lengths, qa_scores, same_qa, coef)


def grouped_length_reward(
    lengths: torch.Tensor,
    qa_scores: torch.Tensor,
    same_group: torch.Tensor,
    coef: float,
) -> torch.Tensor:
    """same_group[..., r, k] связывает роллауты одного изображения с одинаковым QA."""

    # Каждый роллаут входит в свою группу. Его длиной можно заполнить позиции чужих роллаутов.
    own_lengths = lengths.unsqueeze(-1)
    candidate_lengths = lengths.unsqueeze(-2)
    group_lengths = torch.where(same_group, candidate_lengths, own_lengths)

    group_l_min = group_lengths.amin(dim=-1)
    group_l_max = group_lengths.amax(dim=-1)

    relative_length = (lengths - group_l_min) / (group_l_max - group_l_min).clamp_min(1)
    reward = qa_scores - coef * relative_length

    return reward.clamp_min(0)
