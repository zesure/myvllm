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
    ) -> None:
        if not token_ids:
            raise ValueError("token_ids must not be empty")

        # 给请求分配唯一编号。
        # _counter = count() 会依次产生 0、1、2……
        # next() 每调用一次就取出下一个编号。
        self.seq_id: int = next(self._counter)

        # 新请求先进入等待状态，之后由调度器安排运行。
        self.status: SequenceStatus = SequenceStatus.WAITING

        # 复制输入的 token 列表，作为这个请求自己的数据。
        # 后续生成的 token 也会追加到这里。
        # list(token_ids) 创建新列表，避免改动调用方传入的原列表。
        self.token_ids: list[int] = list(token_ids)

        # 记录最初的 prompt 长度，生成过程中保持不变。
        # 之后：生成 token 数 = 当前总长度 - prompt 长度。
        self.num_prompt_tokens: int = len(self.token_ids)

        # 已经完成计算、且 KV 仍有效的 token 数。
        # 刚创建请求时还没有计算过，所以为 0。
        # 这是为后续缓存逻辑准备的字段，追加 token 不会自动更新它。
        self.num_cached_tokens: int = 0

        # 如果调用方提供了采样参数，就使用它；
        # 否则创建一个使用默认值的 SamplingParams 对象。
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
    def last_token(self) -> int:
        return self.token_ids[-1]

    @property
    def is_finished(self) -> bool:
        return self.status == SequenceStatus.FINISHED

    def append_token(self, token_id: int) -> None:
        self.token_ids.append(token_id)
