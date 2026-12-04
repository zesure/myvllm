import unittest

from myvllm.config import EngineConfig
from myvllm.engine.scheduler import Scheduler
from myvllm.engine.sequence import Sequence, SequenceStatus
from myvllm.sampling_params import SamplingParams


def make_config(**overrides) -> EngineConfig:
    defaults = {
        "model_path": "/example/model",
        "max_num_seqs": 4,
        "max_num_batched_tokens": 32,
        "max_model_len": 32,
        "kvcache_block_size": 4,
        "num_kvcache_blocks": 8,
        "eos_token_id": 999,
    }
    defaults.update(overrides)
    return EngineConfig(**defaults)


class TestScheduler(unittest.TestCase):
    def test_requires_positive_kvcache_blocks(self):
        config = make_config(num_kvcache_blocks=-1)
        with self.assertRaises(ValueError):
            Scheduler(config)

    def test_add_rejects_invalid_sequences(self):
        scheduler = Scheduler(
            make_config(
                max_model_len=10,
                max_num_batched_tokens=8,
                kvcache_block_size=4,
                num_kvcache_blocks=1,
            )
        )

        # 非 WAITING 状态拒绝入队
        running_seq = Sequence([1, 2])
        running_seq.status = SequenceStatus.RUNNING
        with self.assertRaises(ValueError):
            scheduler.add(running_seq)

        # 超出 max_model_len 拒绝入队
        with self.assertRaises(ValueError):
            scheduler.add(Sequence(list(range(11))))

        # 超出 max_num_batched_tokens 拒绝入队
        with self.assertRaises(ValueError):
            scheduler.add(Sequence(list(range(9))))

        # 超出物理块总容量拒绝入队
        with self.assertRaises(ValueError):
            scheduler.add(Sequence(list(range(5))))

        # 合法请求入队后不可重复入队（waiting 中或 running 中均拒绝）
        seq = Sequence([1, 2, 3])
        scheduler.add(seq)
        with self.assertRaises(ValueError):
            scheduler.add(seq)

        scheduler.schedule()
        self.assertIn(seq, scheduler.running)
        with self.assertRaises(ValueError):
            scheduler.add(seq)

    def test_is_finished_lifecycle(self):
        scheduler = Scheduler(make_config())
        self.assertTrue(scheduler.is_finished())

        seq = Sequence([1, 2], SamplingParams(max_tokens=1))
        scheduler.add(seq)
        self.assertFalse(scheduler.is_finished())

        scheduled, is_prefill = scheduler.schedule()
        self.assertTrue(is_prefill)
        self.assertEqual(scheduled, [seq])
        self.assertFalse(scheduler.is_finished())

        scheduler.postprocess(scheduled, [10])
        self.assertTrue(seq.is_finished)
        self.assertTrue(scheduler.is_finished())

    def test_prefill_respects_max_num_seqs_and_token_budget(self):
        scheduler = Scheduler(
            make_config(max_num_seqs=2, max_num_batched_tokens=6, num_kvcache_blocks=10)
        )
        s1 = Sequence([1, 2, 3])
        s2 = Sequence([4, 5])
        s3 = Sequence([6, 7])
        for s in (s1, s2, s3):
            scheduler.add(s)

        # s1 + s2 = 5 <= 6，但再加上 s3 = 7 > 6，因此本轮只接纳 s1、s2
        scheduled, is_prefill = scheduler.schedule()
        self.assertTrue(is_prefill)
        self.assertEqual(scheduled, [s1, s2])
        self.assertEqual(s1.status, SequenceStatus.RUNNING)
        self.assertEqual(s2.status, SequenceStatus.RUNNING)
        self.assertEqual(s3.status, SequenceStatus.WAITING)
        self.assertEqual(list(scheduler.running), [s1, s2])
        self.assertEqual(list(scheduler.waiting), [s3])

        # 已有 2 条在运行，达到 max_num_seqs=2，下轮即使 s3 很短也不再 prefill，转入 decode
        scheduler.postprocess(scheduled, [10, 20])
        decode_seqs, is_prefill = scheduler.schedule()
        self.assertFalse(is_prefill)
        self.assertEqual(decode_seqs, [s1, s2])

    def test_prefill_stops_when_blocks_insufficient(self):
        scheduler = Scheduler(make_config(kvcache_block_size=4, num_kvcache_blocks=2))
        s1 = Sequence(list(range(5)))  # 需要 2 块
        s2 = Sequence([99])            # 需要 1 块
        scheduler.add(s1)
        scheduler.add(s2)

        scheduled, is_prefill = scheduler.schedule()
        self.assertTrue(is_prefill)
        self.assertEqual(scheduled, [s1])
        self.assertEqual(scheduler.block_manager.num_free_blocks, 0)
        self.assertEqual(list(scheduler.waiting), [s2])

    def test_decode_allocates_block_on_boundary_and_preserves_order(self):
        scheduler = Scheduler(
            make_config(max_num_seqs=2, kvcache_block_size=4, num_kvcache_blocks=4)
        )
        s1 = Sequence([1, 2, 3, 4], SamplingParams(max_tokens=3))
        s2 = Sequence([5, 6], SamplingParams(max_tokens=3))
        scheduler.add(s1)
        scheduler.add(s2)

        scheduled, is_prefill = scheduler.schedule()
        self.assertTrue(is_prefill)
        self.assertEqual(scheduled, [s1, s2])
        self.assertEqual(scheduler.block_manager.num_free_blocks, 2)

        scheduler.postprocess(scheduled, [101, 201])
        self.assertEqual(s1.num_cached_tokens, 4)
        self.assertEqual(s2.num_cached_tokens, 2)

        # s1 现在 5 个 token，decode 调度时应通过 may_append 补分 1 块；s2 仍只需 1 块
        scheduled, is_prefill = scheduler.schedule()
        self.assertFalse(is_prefill)
        self.assertEqual(scheduled, [s1, s2])
        self.assertEqual(list(scheduler.running), [s1, s2])
        self.assertEqual(len(scheduler.block_manager.get_block_table(s1)), 2)
        self.assertEqual(len(scheduler.block_manager.get_block_table(s2)), 1)
        self.assertEqual(scheduler.block_manager.num_free_blocks, 1)

    def test_decode_preempts_tail_and_resumes_via_prefill(self):
        scheduler = Scheduler(
            make_config(
                max_num_seqs=4,
                max_num_batched_tokens=32,
                kvcache_block_size=4,
                num_kvcache_blocks=2,
            )
        )
        s1 = Sequence([1, 2, 3, 4], SamplingParams(max_tokens=2))
        s2 = Sequence([5, 6, 7, 8], SamplingParams(max_tokens=2))
        scheduler.add(s1)
        scheduler.add(s2)

        # Prefill：两请求各占 1 块，空闲块归 0
        scheduled, is_prefill = scheduler.schedule()
        self.assertTrue(is_prefill)
        self.assertEqual(scheduled, [s1, s2])
        self.assertEqual(scheduler.block_manager.num_free_blocks, 0)
        scheduler.postprocess(scheduled, [101, 201])

        # Decode：s1 需要第 2 块，没有空闲块 -> 抢占队尾 s2
        scheduled, is_prefill = scheduler.schedule()
        self.assertFalse(is_prefill)
        self.assertEqual(scheduled, [s1])
        self.assertEqual(s2.status, SequenceStatus.WAITING)
        self.assertEqual(s2.num_cached_tokens, 0)
        self.assertEqual(s2.token_ids, [5, 6, 7, 8, 201])
        self.assertEqual(scheduler.block_manager.get_block_table(s2), ())
        self.assertEqual(list(scheduler.waiting), [s2])
        self.assertEqual(list(scheduler.running), [s1])
        self.assertEqual(scheduler.block_manager.get_block_table(s1), (0, 1))

        # s1 再生成 1 个 token 后达到 max_tokens=2 结束并释放 2 块
        scheduler.postprocess(scheduled, [102])
        self.assertTrue(s1.is_finished)
        self.assertEqual(scheduler.block_manager.num_free_blocks, 2)

        # 下一轮 schedule 通过 prefill 重新接纳被抢占的 s2（已含 5 个 token，需要 2 块）
        scheduled, is_prefill = scheduler.schedule()
        self.assertTrue(is_prefill)
        self.assertEqual(scheduled, [s2])
        self.assertEqual(s2.status, SequenceStatus.RUNNING)
        self.assertEqual(len(scheduler.block_manager.get_block_table(s2)), 2)

    def test_self_preemption_when_single_sequence_cannot_append(self):
        scheduler = Scheduler(make_config(kvcache_block_size=4, num_kvcache_blocks=1))
        seq = Sequence([1, 2, 3, 4], SamplingParams(max_tokens=3))
        scheduler.add(seq)

        scheduled, is_prefill = scheduler.schedule()
        self.assertTrue(is_prefill)
        self.assertEqual(scheduled, [seq])
        scheduler.postprocess(scheduled, [10])

        # 仅剩这一条运行请求且需要第 2 块，但总块数只有 1：应自我抢占而不会死循环
        scheduled, is_prefill = scheduler.schedule()
        self.assertFalse(is_prefill)
        self.assertEqual(scheduled, [])
        self.assertEqual(seq.status, SequenceStatus.WAITING)
        self.assertEqual(list(scheduler.running), [])
        self.assertEqual(list(scheduler.waiting), [seq])
        self.assertEqual(scheduler.block_manager.num_free_blocks, 1)

    def test_postprocess_finish_conditions_and_validation(self):
        scheduler = Scheduler(make_config(max_model_len=5, eos_token_id=999))
        s_eos = Sequence([1, 2], SamplingParams(max_tokens=10, ignore_eos=False))
        s_ignore_eos = Sequence([3, 4], SamplingParams(max_tokens=10, ignore_eos=True))
        s_max_len = Sequence([5, 6, 7, 8], SamplingParams(max_tokens=10))
        for s in (s_eos, s_ignore_eos, s_max_len):
            scheduler.add(s)

        scheduled, _ = scheduler.schedule()
        self.assertEqual(scheduled, [s_eos, s_ignore_eos, s_max_len])

        with self.assertRaises(ValueError):
            scheduler.postprocess(scheduled, [999, 999])

        scheduler.postprocess(scheduled, [999, 999, 10])
        self.assertTrue(s_eos.is_finished)
        self.assertFalse(s_ignore_eos.is_finished)
        self.assertTrue(s_max_len.is_finished)

        self.assertEqual(list(scheduler.running), [s_ignore_eos])
        self.assertEqual(scheduler.block_manager.get_block_table(s_eos), ())
        self.assertEqual(scheduler.block_manager.get_block_table(s_max_len), ())
        self.assertNotEqual(scheduler.block_manager.get_block_table(s_ignore_eos), ())


if __name__ == "__main__":
    unittest.main()
