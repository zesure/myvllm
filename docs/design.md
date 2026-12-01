# myvllm 架构与接口设计

本文档定义 `myvllm` 的模块划分与核心接口契约，目标是先高质量跑通单卡 Paged KV + Continuous Batching 推理闭环，同时为后续的多卡张量并行（Phase 2）和 Prefill/Decode 分离（Phase 3）预留清晰的扩展接缝。

## 目录结构

```text
myvllm/
├── myvllm/
│   ├── __init__.py              # 对外导出 LLMEngine, EngineConfig, SamplingParams
│   ├── config.py                # 引擎全局配置
│   ├── sampling_params.py       # 单个请求的采样参数
│   ├── engine/
│   │   ├── __init__.py
│   │   ├── sequence.py          # 请求生命周期与 block_table
│   │   ├── block_manager.py     # 物理 KV Block 分配器（纯 CPU 逻辑）
│   │   ├── scheduler.py         # Continuous Batching 调度器（waiting/running + 抢占）
│   │   ├── model_runner.py      # KV 显存分配、batch 打包、模型前向与采样
│   │   └── llm_engine.py        # 引擎总入口（Tokenizer + Scheduler + ModelRunner）
│   ├── layers/
│   │   ├── __init__.py
│   │   ├── layernorm.py         # RMSNorm
│   │   ├── activation.py        # SiluAndMul
│   │   ├── rotary_embedding.py  # RoPE
│   │   ├── linear.py            # Linear / ColumnParallel / RowParallel
│   │   ├── embed_head.py        # VocabParallelEmbedding / ParallelLMHead
│   │   ├── attention.py         # Paged KV 写入 + Prefill/Decode Attention
│   │   └── sampler.py           # Logits -> next_token_ids
│   ├── models/
│   │   ├── __init__.py
│   │   └── qwen3.py             # 手写 Qwen3ForCausalLM
│   └── utils/
│       ├── __init__.py
│       ├── context.py           # ForwardContext（透传 PagedAttention 元数据）
│       └── loader.py            # Safetensors 权重加载器
├── tests/
│   ├── test_sequence.py
│   ├── test_block_manager.py
│   ├── test_scheduler.py
│   └── test_qwen3_parity.py     # 与 HF 参考模型进行 logits 精度对拍
├── docs/
│   └── design.md
├── PROGRESS.md
├── pyproject.toml
└── README.md
```

### 基线参考说明

代码库从干净的 `caed655` 起步（无需迁移历史原型文件）；`tests/test_qwen3_parity.py` 将直接加载本地 Hugging Face `Qwen3-1.7B` checkpoint 作为精度对拍基准。

---

## 核心模块接口

### 1. 配置与采样参数（`config.py`、`sampling_params.py`）

```python
from dataclasses import dataclass


@dataclass
class EngineConfig:
    model_path: str
    max_num_seqs: int = 64
    max_num_batched_tokens: int = 4096
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.85
    kvcache_block_size: int = 16       # 每个 KV Block 存放的 token 数量
    num_kvcache_blocks: int = -1       # -1 表示由 ModelRunner 按显存自动计算；单测时可显式指定
    tensor_parallel_size: int = 1      # 为 Phase 2 预留
    eos_token_id: int = -1


@dataclass
class SamplingParams:
    temperature: float = 0.0           # 0.0 表示 greedy 解码
    max_tokens: int = 64
    ignore_eos: bool = False
```

### 2. 请求状态（`engine/sequence.py`）

串联 `Scheduler`、`BlockManager`、`ModelRunner` 和 `LLMEngine` 的核心状态对象：

```python
from enum import Enum, auto


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    seq_id: int
    status: SequenceStatus
    token_ids: list[int]
    num_prompt_tokens: int
    num_cached_tokens: int             # 为 Prefix Caching / Chunked Prefill 预留
    block_table: list[int]             # 逻辑 block 下标 -> 物理 block_id
    sampling_params: SamplingParams

    @property
    def num_tokens(self) -> int: ...
    @property
    def num_completion_tokens(self) -> int: ...
    @property
    def num_blocks(self) -> int: ...
    @property
    def last_token(self) -> int: ...
    @property
    def last_block_num_tokens(self) -> int: ...
    @property
    def is_finished(self) -> bool: ...

    def append_token(self, token_id: int) -> None: ...
    def block(self, i: int) -> list[int]: ...
```

### 3. 物理块管理器（`engine/block_manager.py`）

零 PyTorch / GPU 依赖的纯 Python 分配器：

```python
class Block:
    block_id: int
    ref_count: int = 0


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int) -> None: ...

    def can_allocate(self, seq: Sequence) -> bool: ...
    def allocate(self, seq: Sequence) -> None: ...
    def deallocate(self, seq: Sequence) -> None: ...

    def can_append(self, seq: Sequence) -> bool: ...
    def may_append(self, seq: Sequence) -> None: ...
```

### 4. 调度器（`engine/scheduler.py`）

管理 `waiting` 和 `running` 两个队列；每个调度步（step）调度一批 prefill 或一批 decode：

```python
class Scheduler:
    def __init__(self, config: EngineConfig) -> None: ...

    def add(self, seq: Sequence) -> None: ...
    def is_finished(self) -> bool: ...

    def schedule(self) -> tuple[list[Sequence], bool]: ...  # 返回 (本步序列列表, is_prefill)
    def preempt(self, seq: Sequence) -> None: ...
    def postprocess(self, seqs: list[Sequence], token_ids: list[int]) -> None: ...
```

### 5. 前向元数据上下文（`utils/context.py`）

用于透传 PagedAttention 所需的元数据，避免把大量调度参数层层塞进 `Qwen3Model.forward(input_ids, positions)`：

```python
from dataclasses import dataclass
import torch


@dataclass
class ForwardContext:
    is_prefill: bool = False
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: torch.Tensor | None = None   # 每个 token 写入 KV Cache 的扁平槽位索引
    context_lens: torch.Tensor | None = None   # decode 阶段每条序列当前总长度
    block_tables: torch.Tensor | None = None   # [batch, max_num_blocks]


def get_context() -> ForwardContext: ...
def set_context(**kwargs) -> None: ...
def reset_context() -> None: ...
```

### 6. 执行器与计算层（`layers/`、`engine/model_runner.py`）

```python
class Attention(nn.Module):
    k_cache: torch.Tensor  # 由 ModelRunner 统一分配并绑定；形状 [num_blocks, block_size, num_kv_heads, head_dim]
    v_cache: torch.Tensor

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor: ...


class Sampler(nn.Module):
    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor) -> torch.Tensor: ...


class ModelRunner:
    def __init__(self, config: EngineConfig) -> None: ...
    def allocate_kv_cache(self) -> int: ...    # 预分配 [2, num_layers, num_blocks, block_size, num_kv_heads, head_dim]
    def prepare_prefill(self, seqs: list[Sequence]) -> tuple[torch.Tensor, torch.Tensor]: ...
    def prepare_decode(self, seqs: list[Sequence]) -> tuple[torch.Tensor, torch.Tensor]: ...
    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]: ...
```

### 7. 引擎总入口（`engine/llm_engine.py`）

```python
class LLMEngine:
    def __init__(self, config: EngineConfig) -> None: ...
    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams) -> None: ...
    def step(self) -> tuple[list[tuple[int, list[int]]], int]: ...
    def generate(
        self,
        prompts: list[str],
        sampling_params: SamplingParams | list[SamplingParams],
    ) -> list[dict]: ...
```

---

## Phase 2 与 Phase 3 扩展接缝

- **Phase 2（张量并行 TP）**：`layers/linear.py` 和 `layers/embed_head.py` 按 `ColumnParallel` / `RowParallel` 边界设计，`models/qwen3.py` 结构无需大改；`Scheduler` 仍保持单进程运行，只需将 `ModelRunner.run(seqs, is_prefill)` 改为向各 TP rank 广播执行即可。
- **Phase 3（Prefill/Decode 分离）**：`Scheduler.schedule()` 通过 `is_prefill` 天然隔离 prefill 和 decode 步骤；预分配的 KV Cache 完全按 `block_id` 索引，后续可直接依据 `seq.block_table` 将 prefill 实例产生的 KV Block 传输给 decode 实例。
