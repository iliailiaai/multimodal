import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from omegaconf import OmegaConf

from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path


class TestCheckpointRetention(unittest.TestCase):
    def setUp(self):

        temporary_dir = TemporaryDirectory()
        self.addCleanup(temporary_dir.cleanup)
        self.root = Path(temporary_dir.name)
        self.tracker = self.root / "latest_checkpointed_iteration.txt"
        self.tracker.write_text("50")

        old_step = self.root / "global_step_50"
        self.old_optimizer = self.write_shard(old_step / "actor", "optim")
        self.old_model = self.write_shard(old_step / "actor", "model")
        self.critic_optimizer = self.write_shard(old_step / "critic", "optim")

        config = OmegaConf.create(
            {
                "trainer": {
                    "default_local_dir": str(self.root),
                    "default_hdfs_dir": None,
                    "keep_latest_actor_optimizer_only": True,
                },
                "actor_rollout_ref": {"actor": {"checkpoint": {"async_save": False}}},
            }
        )
        self.trainer = SimpleNamespace(
            config=config,
            global_steps=100,
            actor_rollout_wg=Mock(),
            train_dataloader=Mock(**{"state_dict.return_value": {"example": 400}}),
            use_critic=False,
        )
        self.trainer.actor_rollout_wg.save_checkpoint.side_effect = self.save_actor

    def write_shard(self, folder: Path, kind: str) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{kind}_world_size_1_rank_0.pt"
        path.write_bytes(b"checkpoint data")
        return path

    def save_actor(self, actor_path, remote_path, step, max_ckpt_to_keep):
        self.assertEqual(self.tracker.read_text(), "50")
        self.assertTrue(self.old_optimizer.exists())
        self.new_optimizer = self.write_shard(Path(actor_path), "optim")

    def test_prune_optimizer_after_new_checkpoint_is_published(self):

        RayPPOTrainer._save_checkpoint(self.trainer)

        latest = self.root / "global_step_100"
        self.assertEqual(find_latest_ckpt_path(self.root), str(latest))
        self.assertTrue((latest / "data.pt").exists())
        self.assertTrue(self.new_optimizer.exists())
        self.assertFalse(self.old_optimizer.exists())
        self.assertTrue(self.old_model.exists())
        self.assertTrue(self.critic_optimizer.exists())

    def test_dataloader_save_failure_preserves_previous_checkpoint(self):

        with patch("verl.trainer.ppo.ray_trainer.torch.save", side_effect=OSError("disk write failed")):
            with self.assertRaisesRegex(OSError, "disk write failed"):
                RayPPOTrainer._save_checkpoint(self.trainer)

        self.assertEqual(find_latest_ckpt_path(self.root), str(self.root / "global_step_50"))
        self.assertTrue(self.old_optimizer.exists())
