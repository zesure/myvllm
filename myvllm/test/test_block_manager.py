import unittest

from myvllm.config import EngineConfig
from myvllm.engine.block_manager import BlockManager
from myvllm.engine.sequence import Sequence


class TestBlockManager(unittest.TestCase):
    def test_initial_state(self):
        manager = BlockManager(num_blocks=3, block_size=16)
        self.assertEqual(manager.num_free_blocks, 3)
        self.assertEqual(list(manager.free_block_ids), [0, 1, 2])
        self.assertEqual([block.block_id for block in manager.blocks], [0, 1, 2])
        self.assertTrue(all(block.ref_count == 0 for block in manager.blocks))

    def test_invalid_capacity_is_rejected(self):
        for num_blocks, block_size in ((0, 16), (-1, 16), (3, 0), (3, -1)):
            with self.subTest(num_blocks=num_blocks, block_size=block_size):
                with self.assertRaises(ValueError):
                    BlockManager(num_blocks, block_size)

    def test_num_blocks_needed_boundaries(self):
        manager = BlockManager(num_blocks=10, block_size=16)
        cases = [(1, 1), (15, 1), (16, 1), (17, 2), (32, 2), (33, 3)]
        for length, expected_blocks in cases:
            with self.subTest(length=length):
                seq = Sequence(list(range(length)))
                self.assertEqual(manager.num_blocks_needed(seq), expected_blocks)

        small_manager = BlockManager(num_blocks=10, block_size=2)
        self.assertEqual(small_manager.num_blocks_needed(Sequence([10, 20, 30, 40, 50])), 3)

    def test_allocate_prompt_blocks(self):
        manager = BlockManager(5, 16)
        seq = Sequence(list(range(20)))
        self.assertTrue(manager.can_allocate(seq))
        # 查询不能改变空闲块或请求状态。
        self.assertEqual(manager.num_free_blocks, 5)
        self.assertEqual(manager.get_block_table(seq), ())
        manager.allocate(seq)
        table = manager.get_block_table(seq)
        self.assertIsInstance(table, tuple)
        self.assertEqual(table, (0, 1))
        self.assertEqual(manager.num_free_blocks, 3)
        self.assertEqual([b.ref_count for b in manager.blocks], [1, 1, 0, 0, 0])

    def test_allocation_failure_does_not_consume_blocks(self):
        manager = BlockManager(1, 16)
        seq = Sequence(list(range(17)))
        self.assertFalse(manager.can_allocate(seq))
        with self.assertRaises(RuntimeError):
            manager.allocate(seq)
        self.assertEqual(manager.get_block_table(seq), ())
        self.assertEqual(manager.num_free_blocks, 1)
        self.assertEqual(manager.blocks[0].ref_count, 0)

    def test_append_within_block_needs_no_free_blocks(self):
        manager = BlockManager(1, 16)
        seq = Sequence(list(range(15)))
        manager.allocate(seq)
        seq.append_token(100)
        self.assertTrue(manager.can_append(seq))
        manager.may_append(seq)
        self.assertEqual(manager.get_block_table(seq), (0,))
        self.assertEqual(manager.num_free_blocks, 0)

    def test_append_across_boundary_and_repeat(self):
        manager = BlockManager(3, 16)
        seq = Sequence(list(range(16)))
        manager.allocate(seq)
        seq.append_token(100)
        self.assertTrue(manager.can_append(seq))
        self.assertEqual(manager.num_free_blocks, 2)
        manager.may_append(seq)
        self.assertEqual(manager.get_block_table(seq), (0, 1))
        self.assertEqual(manager.num_free_blocks, 1)
        manager.may_append(seq)
        self.assertEqual(manager.get_block_table(seq), (0, 1))
        self.assertEqual(manager.num_free_blocks, 1)

    def test_append_failure_and_retry_after_release(self):
        manager = BlockManager(2, 16)
        first = Sequence(list(range(16)))
        second = Sequence([99])
        manager.allocate(first)
        manager.allocate(second)
        first.append_token(100)
        self.assertFalse(manager.can_append(first))
        with self.assertRaises(RuntimeError):
            manager.may_append(first)
        self.assertEqual(manager.get_block_table(first), (0,))
        self.assertEqual(manager.get_block_table(second), (1,))
        self.assertEqual(manager.num_free_blocks, 0)
        manager.deallocate(second)
        manager.may_append(first)
        self.assertEqual(manager.get_block_table(first), (0, 1))

    def test_multiple_requests_use_distinct_blocks(self):
        manager = BlockManager(5, 16)
        first = Sequence(list(range(20)))
        second = Sequence(list(range(16)))
        manager.allocate(first)
        manager.allocate(second)
        second.append_token(100)
        manager.may_append(second)
        first_table = manager.get_block_table(first)
        second_table = manager.get_block_table(second)
        self.assertEqual(first_table, (0, 1))
        self.assertEqual(second_table, (2, 3))
        self.assertTrue(set(first_table).isdisjoint(second_table))
        self.assertEqual(manager.num_free_blocks, 1)
        manager.deallocate(first)
        self.assertEqual(manager.get_block_table(first), ())
        self.assertEqual(manager.get_block_table(second), (2, 3))
        self.assertEqual(manager.blocks[2].ref_count, 1)

    def test_release_resets_cache_and_allows_reallocation(self):
        manager = BlockManager(2, 16)
        seq = Sequence(list(range(17)))
        manager.allocate(seq)
        seq.num_cached_tokens = 16
        manager.deallocate(seq)
        self.assertEqual(manager.get_block_table(seq), ())
        self.assertEqual(seq.num_cached_tokens, 0)
        self.assertEqual(seq.token_ids, list(range(17)))
        self.assertEqual(manager.num_free_blocks, 2)
        self.assertTrue(all(b.ref_count == 0 for b in manager.blocks))
        manager.deallocate(seq)
        self.assertEqual(manager.num_free_blocks, 2)
        manager.allocate(seq)
        self.assertEqual(len(manager.get_block_table(seq)), 2)
        self.assertEqual(manager.num_free_blocks, 0)

    def test_duplicate_allocation_is_rejected(self):
        manager = BlockManager(3, 16)
        seq = Sequence([1])
        manager.allocate(seq)
        with self.assertRaises(ValueError):
            manager.allocate(seq)
        self.assertEqual(manager.get_block_table(seq), (0,))
        self.assertEqual(manager.num_free_blocks, 2)

    def test_append_requires_allocation(self):
        manager = BlockManager(3, 16)
        with self.assertRaises(ValueError):
            manager.may_append(Sequence([1]))
        self.assertEqual(manager.num_free_blocks, 3)

    def test_foreign_manager_cannot_release_blocks(self):
        first = BlockManager(2, 16)
        second = BlockManager(2, 16)
        seq = Sequence([1])
        first.allocate(seq)
        seq.num_cached_tokens = 1
        second.deallocate(seq)
        self.assertEqual(first.get_block_table(seq), (0,))
        self.assertEqual(second.get_block_table(seq), ())
        self.assertEqual(first.num_free_blocks, 1)
        self.assertEqual(second.num_free_blocks, 2)
        self.assertEqual(seq.num_cached_tokens, 1)

    def test_nondefault_config_controls_manager(self):
        config = EngineConfig(model_path="/example/model",
                              kvcache_block_size=8, num_kvcache_blocks=3)
        manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        seq = Sequence(list(range(16)))
        manager.allocate(seq)
        self.assertEqual(manager.get_block_table(seq), (0, 1))
        self.assertEqual(manager.num_free_blocks, 1)
        seq.append_token(100)
        manager.may_append(seq)
        self.assertEqual(manager.get_block_table(seq), (0, 1, 2))
        self.assertEqual(manager.num_free_blocks, 0)
        manager.deallocate(seq)
        self.assertEqual(manager.num_free_blocks, 3)


if __name__ == "__main__":
    unittest.main()
