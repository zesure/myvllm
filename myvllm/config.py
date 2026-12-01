from dataclasses import dataclass


@dataclass
class EngineConfig:
    model_path: str                     # 本地模型目录路径（含 config.json、safetensors、tokenizer）
    max_num_seqs: int = 64              # 单步最大并发请求数（batch 上限）
    max_num_batched_tokens: int = 4096  # 单步所有请求合并后的最大 token 总数
    max_model_len: int = 4096           # 单条序列允许的最大总长度（prompt + completion）
    gpu_memory_utilization: float = 0.85  # 允许占用的 GPU 显存上限比例（剩余部分用于 KV Cache）
    kvcache_block_size: int = 16        # 每个 KV Block 存放的 token 数（分页大小）
    num_kvcache_blocks: int = -1        # KV Block 总数；-1 表示按显存自动计算，单测可手动指定
    tensor_parallel_size: int = 1       # 张量并行卡数（Phase 1 单卡为 1）
    eos_token_id: int = -1              # 结束符 token ID；-1 表示启动时从 tokenizer 自动读取

    def __post_init__(self) -> None:
        if not self.model_path:
            raise ValueError("model_path must not be empty")
        if self.max_num_seqs <= 0:
            raise ValueError(f"max_num_seqs must be > 0, got {self.max_num_seqs}")
        if self.max_num_batched_tokens <= 0:
            raise ValueError(
                f"max_num_batched_tokens must be > 0, got {self.max_num_batched_tokens}"
            )
        if self.max_model_len <= 0:
            raise ValueError(f"max_model_len must be > 0, got {self.max_model_len}")
        if not (0.0 < self.gpu_memory_utilization <= 1.0):
            raise ValueError(
                f"gpu_memory_utilization must be in (0, 1], got {self.gpu_memory_utilization}"
            )
        if self.kvcache_block_size <= 0:
            raise ValueError(
                f"kvcache_block_size must be > 0, got {self.kvcache_block_size}"
            )
        if self.num_kvcache_blocks == 0 or self.num_kvcache_blocks < -1:
            raise ValueError(
                f"num_kvcache_blocks must be -1 (auto) or > 0, got {self.num_kvcache_blocks}"
            )
        if self.tensor_parallel_size <= 0:
            raise ValueError(
                f"tensor_parallel_size must be > 0, got {self.tensor_parallel_size}"
            )