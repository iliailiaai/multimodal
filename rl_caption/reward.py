import torch


# приходят объекты батча, objects = (tokens, qa_scores)
# tokens (B,image,rollouts,T), (1, 4, 32, T)
# qa_scores (B,image,rollouts,qa_scores), (1, 4, 32, 1)

def qa_token_reward(objects, coef = 0.2):

    tokens, qa_scores = objects

    # тензорно взять min и max длину токенов для объектов у которых image и qa скор одинаковый
    pad_id = 0
    lengths = (tokens != pad_id).sum(dim=3)  # [1, 4, 32]
    qa_scores = qa_scores[:, :, :, 0]         # [1, 4, 32]

    # same_qa[b, image, r, k] — совпал ли QA у роллаутов r и k этого изображения
    same_qa = qa_scores[:, :, :, None] == qa_scores[:, :, None, :]
    candidate_lengths = lengths[:, :, None, :]

    min_candidates = torch.where(same_qa, candidate_lengths, tokens.shape[3])
    max_candidates = torch.where(same_qa, candidate_lengths, 0)

    group_l_min = min_candidates.amin(dim=3)  # [1, 4, 32]
    group_l_max = max_candidates.amax(dim=3)  # [1, 4, 32]

    # потом получается получить reward на основе
    reward = qa_scores - coef * ((lengths - group_l_min) / (group_l_max - group_l_min).clamp_min(1))
    # исключение - если l_max = l_min, то штрафа нет, поэтому clamp

    return torch.clamp(reward, min=0)