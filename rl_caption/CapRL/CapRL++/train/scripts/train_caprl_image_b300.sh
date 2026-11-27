#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${script_dir}/train_caprl_image.sh" \
    data.train_batch_size=4 \
    data.max_response_length=2048 \
    actor_rollout_ref.rollout.n=32 \
    actor_rollout_ref.rollout.max_num_seqs=128 \
    actor_rollout_ref.rollout.enforce_eager=false \
    +actor_rollout_ref.rollout.enforce_response_length=true \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=32 \
    "$@"
