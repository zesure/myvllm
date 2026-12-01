from enum import Enum, auto
from itertools import count

from myvllm.sampling_params import SamplingParams


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    _counter = count()

    def __init__(
        self,
        token_ids: list[int],
        sampling_params: SamplingParams | None = None,
        block_size: int = 16,
    ) -> None:
        if not token_ids:
            raise ValueError("token_ids must not be empty")
        if block_size <= 0:
            raise ValueError(f"block_size must be > 0, got {block_size}")

        self.seq_id: int = next(self._counter)
        self.status: SequenceStatus = SequenceStatus.WAITING
        self.token_ids: list[int] = list(token_ids)
        self.num_prompt_tokens: int = len(self.token_ids)
        self.num_cached_tokens: int = 0
        self.block_size: int = block_size
        self.block_table: list[int] = []
        self.sampling_params: SamplingParams = sampling_params or SamplingParams()

    def __len__(self) -> int:
        return len(self.token_ids)

    @property
    def num_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def num_completion_tokens(self) -> int:
        return self.num_tokens - self.num_prompt_tokens

    @property
    def num_blocks(self) -> int:
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_token(self) -> int:
        return self.token_ids[-1]

    @property
    def last_block_num_tokens(self) -> int:
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    @property
    def is_finished(self) -> bool:
        return self.status == SequenceStatus.FINISHED

    def append_token(self, token_id: int) -> None:
        self.token_ids.append(token_id)

    def block(self, i: int) -> list[int]:
        if not (0 <= i < self.num_blocks):
            raise IndexError(f"block index {i} out of range [0, {self.num_blocks})")
        start = i * self.block_size
        return self.token_ids[start : start + self.block_size]