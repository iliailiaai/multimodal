"""Check that the memory-limit follow-up cannot overlap or duplicate the pair."""

import fcntl
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import queue_batch_four


class FollowUpTests(unittest.TestCase):
    def test_projection_requires_one_gib_reserve_under_32(self):

        observed = queue_batch_four.memory_decision(9.036, 19.658)
        self.assertTrue(observed['proceed'])
        self.assertEqual(observed['limit_gib'], 32)
        self.assertFalse(queue_batch_four.memory_decision(9, 20.01)['proceed'])

    def test_pair_lock_must_be_released_before_followup_acquires_it(self):

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / 'launch.json').write_text(json.dumps({'run_id': 'parent'}))
            case = directory / 'ordinal_34_35'
            case.mkdir()
            summary = {'return_code': 0, 'all_eos_finished': True}
            (case / 'summary.json').write_text(json.dumps(summary))

            with (directory / 'pipeline.lock').open('a') as parent_lock, (directory / 'pipeline.lock').open('a') as followup_lock:
                fcntl.flock(parent_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with patch.object(queue_batch_four, 'TRIALS', directory), patch.object(queue_batch_four.time, 'sleep') as sleep:
                    sleep.side_effect = lambda seconds: fcntl.flock(parent_lock, fcntl.LOCK_UN)
                    result = queue_batch_four.acquire_after_pair(followup_lock, 'parent')
                self.assertEqual(result, summary)
                sleep.assert_called_once_with(2)
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(parent_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_existing_batch_four_is_never_repeated(self):

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / 'launch.json').write_text(json.dumps({'run_id': 'parent'}))
            (directory / 'ordinal_34_35').mkdir()
            (directory / 'ordinal_34_35/summary.json').write_text('{}')
            (directory / 'ordinal_36_39/guard').mkdir(parents=True)
            with (directory / 'pipeline.lock').open('a') as lock, patch.object(queue_batch_four, 'TRIALS', directory):
                with self.assertRaisesRegex(RuntimeError, 'already exists'):
                    queue_batch_four.acquire_after_pair(lock, 'parent')

    def test_replaced_parent_does_not_trigger_old_followup(self):

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / 'launch.json').write_text(json.dumps({'run_id': 'replacement'}))
            with (directory / 'pipeline.lock').open('a') as lock, patch.object(queue_batch_four, 'TRIALS', directory):
                with self.assertRaisesRegex(RuntimeError, 'parent trial was replaced'):
                    queue_batch_four.acquire_after_pair(lock, 'parent')


if __name__ == '__main__':
    unittest.main()
