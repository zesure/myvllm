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
        self.assertEqual(seq.block_table, [])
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
        first.block_table.append(7)
        self.assertEqual(second.sampling_params.max_tokens, 64)
        self.assertEqual(second.block_table, [])

    def test_block_boundaries(self):
        # 整块填满时末块长度应为 16，而不是 0。
        cases = [(1, 1, 1), (15, 1, 15), (16, 1, 16),
                 (17, 2, 1), (32, 2, 16), (33, 3, 1)]
        for length, expected_blocks, expected_last_size in cases:
            with self.subTest(length=length):
                seq = Sequence(list(range(length)), block_size=16)
                self.assertEqual(seq.num_blocks, expected_blocks)
                self.assertEqual(seq.last_block_num_tokens, expected_last_size)
                blocks = [seq.block(i) for i in range(seq.num_blocks)]
                self.assertEqual([token for block in blocks for token in block],
                                 list(range(length)))
                self.assertTrue(all(len(block) == 16 for block in blocks[:-1]))
                self.assertEqual(len(blocks[-1]), expected_last_size)

    def test_append_crosses_block_boundary(self):
        seq = Sequence(list(range(16)), block_size=16)
        seq.append_token(100)

        self.assertEqual(seq.num_tokens, 17)
        self.assertEqual(seq.num_prompt_tokens, 16)
        self.assertEqual(seq.num_completion_tokens, 1)
        self.assertEqual(seq.num_blocks, 2)
        self.assertEqual(seq.last_block_num_tokens, 1)
        self.assertEqual(seq.last_token, 100)
        self.assertEqual(seq.block(0), list(range(16)))
        self.assertEqual(seq.block(1), [100])
        # 分配物理块是 BlockManager 的职责。
        self.assertEqual(seq.block_table, [])

    def test_custom_block_size(self):
        seq = Sequence([10, 20, 30, 40, 50], block_size=2)
        self.assertEqual(seq.num_blocks, 3)
        self.assertEqual(seq.last_block_num_tokens, 1)
        self.assertEqual([seq.block(i) for i in range(3)],
                         [[10, 20], [30, 40], [50]])

    def test_finished_status(self):
        seq = Sequence([1])
        seq.status = SequenceStatus.RUNNING
        self.assertFalse(seq.is_finished)
        seq.status = SequenceStatus.FINISHED
        self.assertTrue(seq.is_finished)

    def test_empty_prompt_is_rejected(self):
        with self.assertRaises(ValueError):
            Sequence([])

    def test_invalid_block_size_is_rejected(self):
        for block_size in (0, -1):
            with self.subTest(block_size=block_size):
                with self.assertRaises(ValueError):
                    Sequence([1], block_size=block_size)

    def test_invalid_block_index_is_rejected(self):
        seq = Sequence(list(range(17)), block_size=16)
        for index in (-1, 2, 3):
            with self.subTest(index=index):
                with self.assertRaises(IndexError):
                    seq.block(index)


if __name__ == "__main__":
    unittest.main()
