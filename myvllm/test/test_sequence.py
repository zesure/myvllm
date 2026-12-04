import unittest

from myvllm.engine.sequence import Sequence, SequenceStatus
from myvllm.sampling_params import SamplingParams


class TestSequence(unittest.TestCase):
    def test_initial_state(self):
        params = SamplingParams(temperature=0.7, max_tokens=10)
        seq = Sequence([10, 20, 30], params)

        self.assertEqual(seq.status, SequenceStatus.WAITING)
        self.assertEqual(seq.token_ids, [10, 20, 30])
        self.assertEqual(len(seq), 3)
        self.assertEqual(seq.num_tokens, 3)
        self.assertEqual(seq.num_prompt_tokens, 3)
        self.assertEqual(seq.num_completion_tokens, 0)
        self.assertEqual(seq.num_cached_tokens, 0)
        self.assertEqual(seq.last_token, 30)
        self.assertIs(seq.sampling_params, params)
        self.assertFalse(seq.is_finished)

    def test_sequences_have_unique_ids(self):
        seqs = [Sequence([1]) for _ in range(3)]
        self.assertEqual(len({seq.seq_id for seq in seqs}), 3)

    def test_input_tokens_are_copied(self):
        tokens = [10, 20]
        seq = Sequence(tokens)
        tokens.append(30)
        seq.append_token(40)

        self.assertEqual(tokens, [10, 20, 30])
        self.assertEqual(seq.token_ids, [10, 20, 40])

    def test_defaults_are_independent(self):
        first = Sequence([1])
        second = Sequence([2])
        self.assertEqual(first.sampling_params, SamplingParams())

        first.sampling_params.max_tokens = 5
        self.assertEqual(second.sampling_params.max_tokens, 64)

    def test_append_token_updates_counts(self):
        seq = Sequence(list(range(16)))
        seq.append_token(100)

        self.assertEqual(seq.num_tokens, 17)
        self.assertEqual(seq.num_prompt_tokens, 16)
        self.assertEqual(seq.num_completion_tokens, 1)
        self.assertEqual(seq.num_cached_tokens, 0)
        self.assertEqual(seq.last_token, 100)

    def test_finished_status(self):
        seq = Sequence([1])
        seq.status = SequenceStatus.RUNNING
        self.assertFalse(seq.is_finished)
        seq.status = SequenceStatus.FINISHED
        self.assertTrue(seq.is_finished)

    def test_empty_prompt_is_rejected(self):
        with self.assertRaises(ValueError):
            Sequence([])


if __name__ == "__main__":
    unittest.main()
