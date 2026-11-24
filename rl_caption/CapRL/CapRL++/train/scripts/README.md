# CapRL++ Training Scripts

This directory contains the launch scripts for CapRL++ training with the bundled
verl source tree.

## Files

- `start_reward_serve_rm.sh`: starts the reward service and exposes
  `http://<host>:<port>/get_reward`.
- `train_caprl.sh`: launches single-node CapRL++ training with verl.
- `train_caprl_image.sh`: launches image GRPO with the CapRL++ length reward
  using the bundled verl.

The scripts locate `CapRL++/train/verl` relative to their own directory. The
examples below start from `CapRL++/train`.

## Prerequisites

Prepare a Python environment with the dependencies required by verl, vLLM, Ray,
PyTorch, and the model family you use. If you want the scripts to activate a
conda environment automatically, set `CONDA_ENV` before running them.

One possible setup is:

```bash
cd CapRL++/train

conda create -n caprl python=3.10 -y
conda activate caprl

pip install -r scripts/requirements.txt
pip install -e ./verl
```

You also need:

- a caption model, for example a local path or Hugging Face id for
  `Qwen3-VL-4B-Instruct`;
- a reward model, for example a local path or Hugging Face id for
  `Qwen3-4B-Instruct` when using `REWARD_SCORE_MODE=qa`;
- a training JSONL file compatible with the CapRL++ data loader (our training data **[CapRL-Video-QA-20K](https://huggingface.co/datasets/internlm/CapRL-Video-QA-20K)** has been released);
- writable output directories for checkpoints and optional W&B logs.

## 1. Start the reward service

Run this first. It can run on the same machine as training or on a separate
reward node.

```bash
cd CapRL++/train

REWARD_MODEL=/path/to/Qwen3-4B-Instruct \
CUDA_VISIBLE_DEVICES=0 \
REWARD_PORT=18889 \
REWARD_NUM_WORKERS=1 \
bash scripts/start_reward_serve_rm.sh
```

Important reward variables:

- `REWARD_MODEL`: required. Reward model path or Hugging Face model id.
- `REWARD_PORT`: master service port. Defaults to `18889`.
- `REWARD_WORKER_BASE`: first worker port. Defaults to `REWARD_PORT + 10`.
- `CUDA_VISIBLE_DEVICES`: GPUs used by the reward service. Defaults to `0`.
- `REWARD_NUM_WORKERS`: number of reward workers. Defaults to `1` in the wrapper
  script.
- `REWARD_SCORE_MODE`: defaults to `qa`. Use `vl_judge` for direct VLM judge
  scoring.
- `REWARD_TASK`: defaults to `video`; set to `image` for image caption training.
- `REWARD_QA_NUM` sets the number of questions sampled per caption. Image runs
  default to `4` and video runs to `8`.
- `FORMAT_REWARD_WEIGHT`: video timestamp format reward weight. Defaults to
  `0.2`. For video captions, the unweighted format reward is
  `0.5 * N_valid / max(N_all, 1) + 0.5 * I_chrono`, where `N_all` is the
  number of timestamp-like brackets matched by the regex, `N_valid` is the
  number that satisfy logical constraints such as valid seconds and
  `t_end >= t_start`, and `I_chrono` is `1` only when valid timestamp start
  times are monotonically non-decreasing.

For `REWARD_SCORE_MODE=qa`, the reward model can be a text LLM. For
`REWARD_SCORE_MODE=vl_judge`, use a multimodal VLM.

## 2. Start video caption RL training

Run this after the reward service is ready.

```bash
cd CapRL++/train

CAPTION_MODEL=/path/to/Qwen3-VL-4B-Instruct \
DATASET=/path/to/video_train.jsonl \
SAVE_DIR=/path/to/output/checkpoints \
REWARD_NODE_IP=127.0.0.1 \
REWARD_PORT=18889 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
bash scripts/train_caprl.sh
```

If the reward service runs on another node, set `REWARD_NODE_IP` to that node's
reachable IP address. You can also bypass `REWARD_NODE_IP` and `REWARD_PORT` by
setting the full URL directly:

```bash
REWARD_REMOTE_URL=http://reward-node.example.com:18889/get_reward \
bash scripts/train_caprl.sh
```

Required training variables:

- `CAPTION_MODEL`: initial caption model path or Hugging Face model id.
- `DATASET`: training JSONL file.
- `SAVE_DIR`: checkpoint output directory.

Common training variables:

- `BATCH_SIZE`: generation and PPO mini-batch size. Defaults to `128`.
- `ROLLOUT_N`: number of responses sampled per prompt. Defaults to `8`.
- `TOTAL_EPOCHS`: total training epochs. Defaults to `3`.
- `SAVE_FREQ`: checkpoint interval in training steps. Defaults to `50`.
- `ACTOR_LR`: actor learning rate. Defaults to `1e-5`.
- `MAX_PROMPT_LENGTH`: data prompt length. Defaults to `4096`.
- `MAX_RESPONSE_LENGTH`: data response length. Defaults to `4096`.
- `ROLLOUT_PROMPT_LENGTH`: vLLM rollout prompt length. Defaults to `13000`.
- `ROLLOUT_RESPONSE_LENGTH`: vLLM rollout response length. Defaults to `4096`.
- `ROLLOUT_MAX_MODEL_LEN`: vLLM max model length. Defaults to `18000`.
- `ROLLOUT_GPU_MEMORY_UTILIZATION`: vLLM GPU memory fraction. Defaults to
  `0.88`.
- `ROLLOUT_AGENT_NUM_WORKERS`: async rollout workers. Defaults to `8`.
- `SAVE_HF_MODEL`: set to `False` to skip saving Hugging Face model weights.
- `WANDB_MODE`: defaults to `offline`.
- `WANDB_PROJECT`: defaults to `CapRL_video`.
- `WANDB_DIR`: defaults to `CapRL++/train/logs/wandb`.
- `RUN_NAME`: defaults to `qwen3_vl_4b_video`.

Length reward variables:

- `REWARD_LENGTH_TOKENIZER_PATH`: defaults to `CAPTION_MODEL`.
- `REWARD_LENGTH_L1`: defaults to `2048`.
- `REWARD_LENGTH_L2`: defaults to `3072`.
- `REWARD_LENGTH_WEIGHT`: defaults to `0.2`.

## Image CapRL with GRPO

This recipe uses the [image CapRL objective](https://arxiv.org/html/2509.22647#S3.SS1)
with the [CapRL++ length reward](https://arxiv.org/html/2606.09393#S3.SS2).
It groups eight captions for the same image, subtracts the group's mean reward
and divides by the standard deviation of its rewards. It adds a separate k3 KL
loss to the policy update using a frozen copy of the starting caption model.
The initial coefficient of `0.001` comes from verl.

The training score is QA accuracy over four independently sampled, shuffled
questions plus a length bonus. The bonus is `0.2` through 2048 caption tokens,
falls linearly to zero at 3072 tokens and stays at zero for longer captions.
Token counts use the tokenizer of `CAPTION_MODEL` by default. Set
`REWARD_LENGTH_WEIGHT=0` for QA-only runs. With four questions, one correct
answer adds `0.25` to the score, more than the maximum length bonus of `0.2`.

### Prepare the server

- Use Linux with a matching CUDA stack. The requirements above pin PyTorch
  2.8 with CUDA 12.8, vLLM 0.11.0, FlashAttention and Transformers 4.57.3.
  Use the CUDA 12.8 PyTorch wheel index when installing the pinned requirements.
  For a FlashAttention source build, install the matching PyTorch first and
  use `pip install flash-attn==2.8.3 --no-build-isolation`. Test a BF16
  forward and backward on the target GPU before starting a long run. The
  reward launcher checks for `nvcc` and uses `ss` to detect the master
  process. [vLLM installation](https://docs.vllm.ai/en/v0.11.0/getting_started/installation/gpu.html), [FlashAttention installation](https://github.com/Dao-AILab/flash-attention#installation-and-features)
- Check `nvidia-smi` and available disk space before starting. Put the HF cache,
  data and checkpoint directories on a persistent disk. The full corpus is
  about 24 GB, and the loader also caches Arrow data. The image recipe keeps the
  latest complete checkpoint, including FSDP weights and AdamW state. The
  previous checkpoint is removed after the next one is published, so allow
  room for two full checkpoints during a save. Set
  `trainer.keep_latest_checkpoint_only=false` to retain earlier weights.
- GPU 0 runs the trainable VLM, its frozen reference and vLLM caption rollout.
  vLLM releases memory during the update, then receives the updated captioner
  weights for the next rollout. GPU 1 serves the fixed QA model and receives
  caption text and questions. The image recipe uses fused AdamW to reduce
  peak memory during the optimizer step. For a 40 GB training GPU, add
  `actor_rollout_ref.actor.fsdp_config.offload_policy=true` to the training
  command to use CPU RAM for the trainable model's stored parameters,
  gradients and optimizer state. This trades throughput for GPU memory.

One [CapRL-QA-75K shard](https://huggingface.co/datasets/internlm/CapRL-QA-75K/tree/main)
is enough for the smoke test. Run the downloads on the GPU server. The loader
reads the published Parquet files directly with their embedded images and
ground-truth QA.

```bash
hf download internlm/CapRL-QA-75K train-00000-of-00024.parquet \
    --repo-type dataset --local-dir /mnt/data/CapRL-QA-75K
hf download Qwen/Qwen2.5-VL-3B-Instruct \
    --local-dir /mnt/models/Qwen2.5-VL-3B-Instruct
hf download Qwen/Qwen2.5-3B-Instruct \
    --local-dir /mnt/models/Qwen2.5-3B-Instruct
```

### Start and probe the QA reward service

Run the reward launcher on the job's own host or container. Its cleanup
terminates reward workers and frees its configured ports. Keep it running in
a separate terminal.

```bash
CUDA_VISIBLE_DEVICES=1 \
REWARD_TASK=image \
REWARD_SCORE_MODE=qa \
REWARD_MODEL=/mnt/models/Qwen2.5-3B-Instruct \
REWARD_QA_NUM=4 \
REWARD_SHUFFLE_QA=1 \
bash scripts/start_reward_serve_rm.sh
```

After the vLLM worker has loaded, send a known caption and a contradictory
caption for the same question. Expect the red-cube caption to score higher,
with `rewards` and `qa_rewards` equal and within `[0, 1]`.

```bash
curl -fsS http://127.0.0.1:18889/get_reward -H 'Content-Type: application/json' -d @- <<'JSON'
{"prompts":[["A red cube is on the table.",[["What color is the cube?\n   - A) Red\n   - B) Blue\n   - C) Green\n   - D) Yellow","A"]]],["A blue cube is on the table.",[["What color is the cube?\n   - A) Red\n   - B) Blue\n   - C) Green\n   - D) Yellow","A"]]]]}
JSON
```

### Run two optimizer steps

This samples four images per step and eight captions per image. The smoke
test uses a 512-token response limit and skips learning-rate warmup so the
first step can update weights. Captions within the 2048-token threshold all
receive the same bonus, which cancels in the GRPO group centering. Use a fresh
`SAVE_DIR` for a new run. The trainer can resume automatically if it finds a
checkpoint there.

```bash
CUDA_VISIBLE_DEVICES=0 \
DATASET=/mnt/data/CapRL-QA-75K/train-00000-of-00024.parquet \
CAPTION_MODEL=/mnt/models/Qwen2.5-VL-3B-Instruct \
SAVE_DIR=/mnt/runs/caprl-image-smoke \
bash scripts/train_caprl_image.sh \
    data.train_max_samples=16 \
    data.max_response_length=512 \
    actor_rollout_ref.actor.optim.lr_warmup_steps=0 \
    trainer.total_training_steps=2 \
    trainer.rollout_data_dir=/mnt/runs/caprl-image-smoke/rollouts
```

Append `--cfg job --resolve` to inspect the effective Hydra config before
loading models. For a reward service on another host, set `REWARD_REMOTE_URL`
to its full `/get_reward` URL.

### Check the result before scaling up

- Verify that captions describe the pictured content and that scores vary
  within at least one group. In the rollout JSONL, you can identify captions
  from the same image by their shared `gts` (QA ground truth). Equal rewards
  give zero advantage in exact arithmetic. Float32 rounding can leave the same
  nonzero advantage for every caption in a tied group. If every group ties, inspect
  the captions and QA service output before increasing the workload.
- Look for a finite `actor/grad_norm` and `actor/kl_loss` in each completed
  step. KL can start near zero because the actor and frozen reference use
  the same weights. The final smoke checkpoint should be under
  `global_step_2/actor/`. Use the existing merger to export a selected
  checkpoint for inference when needed.

  ```bash
  python -m verl.model_merger merge --backend fsdp \
      --local_dir "$SAVE_DIR/global_step_2/actor" \
      --target_dir /mnt/runs/caprl-image-smoke/merged-hf
  ```
- Compare the rollout, reward, reference and update times after startup.
  Each training step issues `4 × 8 × 4 = 128` QA generations. If QA dominates,
  reducing caption batch size reduces the number of QA generations per step
  while retaining the four answers that determine each caption's score.
  If the actor update runs out of memory, enable FSDP2 CPU offload or lower the
  response limit for the smoke test. If rollout runs out of memory, inspect
  vLLM's memory allocation and reduce `rollout.max_num_seqs` under
  `actor_rollout_ref` before growing the batch.
- For a longer run, download all shards and use a quoted
  `DATASET='/mnt/data/CapRL-QA-75K/train-*.parquet'` glob. Remove the smoke
  overrides to use the configured 4096-token response limit and 20 warmup
  steps. Record the source revisions and effective config. For validation,
  pass a held-out `VAL_DATASET` excluded from training. The image launcher evaluates
  up to 256 images before training, every 50 steps and at the end. This scores each
  checkpoint at the default save interval. TensorBoard events are saved under
  `$SAVE_DIR/tensorboard`. Select a checkpoint interval and retention that fit the disk.
