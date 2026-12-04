from collections import deque

from myvllm.config import EngineConfig
from myvllm.engine.block_manager import BlockManager
from myvllm.engine.sequence import Sequence, SequenceStatus

class Scheduler:
    def __init__(self, config: EngineConfig) -> None:
        self.config = config

        # 调度时必须知道实际有多少块。
        # 当前测试手动指定；后续由 ModelRunner 算好后传入。
        if config.num_kvcache_blocks <= 0:
            raise ValueError("Scheduler requires a positive KV block count")

        # 调度器持有块管理器，之后通过它查询、分配和回收块。
        self.block_manager = BlockManager(
            num_blocks=config.num_kvcache_blocks,
            block_size=config.kvcache_block_size,
        )

        # 每个队列存放的都是 Sequence 对象。
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def add(self, seq: Sequence) -> None:
        if seq.status != SequenceStatus.WAITING:
            raise ValueError("only WAITING sequences can be added")
        if any(s.seq_id == seq.seq_id for s in self.waiting) or any(
            s.seq_id == seq.seq_id for s in self.running
        ):
            raise ValueError(f"sequence {seq.seq_id} is already in scheduler")
        if seq.num_tokens > self.config.max_model_len:
            raise ValueError(
                f"sequence length ({seq.num_tokens}) exceeds max_model_len ({self.config.max_model_len})"
            )
        if seq.num_tokens > self.config.max_num_batched_tokens:
            raise ValueError(
                f"sequence length ({seq.num_tokens}) exceeds max_num_batched_tokens ({self.config.max_num_batched_tokens})"
            )
        blocks_needed = self.block_manager.num_blocks_needed(seq)
        if blocks_needed > self.config.num_kvcache_blocks:
            raise ValueError(
                f"sequence requires {blocks_needed} KV blocks, exceeding total capacity ({self.config.num_kvcache_blocks})"
            )

        self.waiting.append(seq)

    def is_finished(self) -> bool:
        # 两个队列都为空，才说明没有待处理的请求。
        return not self.waiting and not self.running

    def preempt(self, seq: Sequence) -> None:
        """抢占请求：回收物理块，保留已生成的 token 并退回等待队列队首。"""
        if seq in self.running:
            self.running.remove(seq)
        seq.status = SequenceStatus.WAITING
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def _schedule_prefill(self) -> list[Sequence]:
        scheduled: list[Sequence] = []   # 本轮选中的请求
        num_tokens = 0   # 本轮需要处理的 token 总数

        while self.waiting:
            # 已经运行的请求达到并发上限，就停止接收。
            if len(self.running) >= self.config.max_num_seqs:
                break

            # 先看队首请求，不急着从队列中删除。
            seq = self.waiting[0]

            # 加上这个请求后，是否超过本轮 token 预算？
            if num_tokens + seq.num_tokens > self.config.max_num_batched_tokens:
                break

            # 空闲物理块够不够？
            if not self.block_manager.can_allocate(seq):
                break

            # 条件满足，先分配物理块。
            self.block_manager.allocate(seq)

            # 分配成功后，将请求从等待队列移入运行队列。
            self.waiting.popleft()
            seq.status = SequenceStatus.RUNNING
            self.running.append(seq)

            # 记录本轮要执行的请求及 token 数量。
            scheduled.append(seq)
            num_tokens += seq.num_tokens

        return scheduled

    def _schedule_decode(self) -> list[Sequence]:
        scheduled: list[Sequence] = []
        # decode 阶段每条请求本轮只算 1 个 token，因此并发上限受两项预算共同约束。
        max_decode_seqs = min(
            self.config.max_num_seqs, self.config.max_num_batched_tokens
        )

        while self.running and len(scheduled) < max_decode_seqs:
            seq = self.running.popleft()
            preempted = False

            while not self.block_manager.can_append(seq):
                if self.running:
                    # 块不足时优先从 running 队尾抢占后进入的请求，为当前请求腾出块。
                    victim = self.running.pop()
                    self.preempt(victim)
                else:
                    # 连最后一条运行中的请求也无法补块时，只能抢占自己。
                    self.preempt(seq)
                    preempted = True
                    break

            if not preempted:
                self.block_manager.may_append(seq)
                scheduled.append(seq)

        # 按原顺序把本轮参与 decode 的请求放回 running 队首。
        self.running.extendleft(reversed(scheduled))
        return scheduled

    def schedule(self) -> tuple[list[Sequence], bool]:
        """优先调度 prefill；若本轮无法接纳新请求，则调度 decode。"""
        scheduled = self._schedule_prefill()
        if scheduled:
            return scheduled, True
        return self._schedule_decode(), False

    def postprocess(self, seqs: list[Sequence], token_ids: list[int]) -> None:
        """前向采样完成后，更新缓存进度、追加新 token 并回收已完成请求。"""
        if len(seqs) != len(token_ids):
            raise ValueError(
                f"seqs length ({len(seqs)}) must match token_ids length ({len(token_ids)})"
            )

        for seq, token_id in zip(seqs, token_ids):
            # 本轮送入模型的 token 已全部完成前向计算，KV Cache 有效。
            seq.num_cached_tokens = seq.num_tokens
            seq.append_token(token_id)

            hit_eos = (
                not seq.sampling_params.ignore_eos
                and self.config.eos_token_id >= 0
                and token_id == self.config.eos_token_id
            )
            reached_max_tokens = seq.num_completion_tokens >= seq.sampling_params.max_tokens
            reached_max_model_len = seq.num_tokens >= self.config.max_model_len

            if hit_eos or reached_max_tokens or reached_max_model_len:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                if seq in self.running:
                    self.running.remove(seq)