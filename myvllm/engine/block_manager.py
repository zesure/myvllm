from collections import deque
from dataclasses import dataclass

from myvllm.engine.sequence import Sequence


@dataclass
class Block:
    block_id: int
    ref_count: int = 0


class BlockManager:
    """管理物理 KV 块编号与请求块表；不分配 GPU 张量，不共享块。

    调用顺序：allocate(seq) -> seq.append_token(...) -> may_append(seq)。
    can_append 检查当前 token_ids 所需的容量，不预留下一个 token 的空间。
    块表完全由本管理器私有维护，对外通过 get_block_table 返回只读副本。
    """

    def __init__(self, num_blocks: int, block_size: int) -> None:
        # num_blocks：总共有多少个物理 KV 块。
        # block_size：每个块能存放多少个 token 的 KV。
        if num_blocks <= 0:
            raise ValueError("num_blocks must be > 0")
        if block_size <= 0:
            raise ValueError("block_size must be > 0")

        self.block_size = block_size

        # 所有物理块的元数据，列表下标就是 block_id。
        # 例如 num_blocks=3：
        # [Block(0, ref_count=0), Block(1, ref_count=0), Block(2, ref_count=0)]
        # 注意：这里只创建管理信息，没有分配真正的 KV 显存。
        self.blocks = [Block(i) for i in range(num_blocks)]

        # 空闲物理块编号队列，初始化时所有块都空闲。
        # 例如 deque([0, 1, 2])。
        # 分配时从左侧 popleft() 取出，回收时向右侧 append() 放回。
        # deque 是双端队列，两端取放的时间复杂度都是 O(1)。
        self.free_block_ids: deque[int] = deque(range(num_blocks))

        # 请求 ID -> 这个请求占用的物理块编号列表。
        # 例如 {10: [0, 1]}：
        # 表示 seq_id=10 的请求占用了物理块 0 和 1。
        #
        # 块表仅在此处集中维护，Sequence 不再持有 block_size 或 block_table。
        # 初始化时还没有请求获得分配，因此为空字典。
        self._allocations: dict[int, list[int]] = {}

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_block_ids)

    def num_blocks_needed(self, seq: Sequence) -> int:
        return (seq.num_tokens + self.block_size - 1) // self.block_size

    def get_block_table(self, seq: Sequence) -> tuple[int, ...]:
        return tuple(self._allocations.get(seq.seq_id, ()))

    def _check_allocation(self, seq: Sequence) -> None:
        if seq.seq_id not in self._allocations:
            raise ValueError("sequence is not allocated by this manager")

    def _take_blocks(self, count: int) -> list[int]:
        # 调用者先检查全部容量，避免分配一半后才失败。
        block_ids = []
        for _ in range(count):
            block_id = self.free_block_ids.popleft()
            self.blocks[block_id].ref_count = 1
            block_ids.append(block_id)
        return block_ids

    def can_allocate(self, seq: Sequence) -> bool:
        if seq.seq_id in self._allocations:
            raise ValueError("sequence already has an allocation")
        return self.num_blocks_needed(seq) <= self.num_free_blocks

    def allocate(self, seq: Sequence) -> None:
        if not self.can_allocate(seq):
            raise RuntimeError("not enough free KV blocks")
        block_ids = self._take_blocks(self.num_blocks_needed(seq))
        self._allocations[seq.seq_id] = block_ids

    def can_append(self, seq: Sequence) -> bool:
        self._check_allocation(seq)
        needed = max(0, self.num_blocks_needed(seq) - len(self._allocations[seq.seq_id]))
        return needed <= self.num_free_blocks

    def may_append(self, seq: Sequence) -> None:
        """补齐当前序列需要的块；容量足够时重复调用不会额外分配。"""
        if not self.can_append(seq):
            raise RuntimeError("not enough free KV blocks")
        needed = max(0, self.num_blocks_needed(seq) - len(self._allocations[seq.seq_id]))
        block_ids = self._take_blocks(needed)
        self._allocations[seq.seq_id].extend(block_ids)

    def deallocate(self, seq: Sequence) -> None:
        # 未分配、已释放或由其他管理器管理的序列直接忽略，保持幂等。
        if seq.seq_id not in self._allocations:
            return
        for block_id in self._allocations.pop(seq.seq_id):
            self.blocks[block_id].ref_count = 0
            self.free_block_ids.append(block_id)
        # KV 已失效；抢占后重新调度时必须重新计算，token_ids 保留。
        seq.num_cached_tokens = 0
