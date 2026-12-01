# myvllm 项目进度

## 运行环境

- **Windows 仓库路径**：`E:\实验2\myvllm`
- **WSL 仓库路径**：`/mnt/e/实验2/myvllm`
- **GitHub 远程仓库**：`https://github.com/zesure/myvllm.git`
- **当前分支 / 基线提交**：`main`（`caed655 Initialize myvllm project`）
- **WSL 虚拟环境**：`/home/noctiluca/infra/venvs/llm-lab`
- **PyTorch / CUDA**：`2.15.0+cu132`（单卡 CUDA 已实测通过，`torch.cuda.is_available() == True`）
- **本地模型**：`/home/noctiluca/models/Qwen3-1.7B`（约 3.8 GB，位于 Git 仓库之外；包含 `config.json`、权重索引、两份 `.safetensors` 分片和 tokenizer 文件；加载形态为 `Qwen3ForCausalLM`、`cuda:0`、`torch.bfloat16`，词表大小 `151936`）

在 WSL 中进入项目环境：

```bash
cd '/mnt/e/实验2/myvllm'
source /home/noctiluca/infra/venvs/llm-lab/bin/activate
```

## 已验证基线

- [x] **HF 参考加载与前向（`use_cache=False`）**：
  - 使用 `AutoModelForCausalLM.from_pretrained(..., torch_dtype="auto", local_files_only=True).to("cuda").eval()` 加载本地 `Qwen3-1.7B` -> 输出为 `Qwen3ForCausalLM cuda:0 torch.bfloat16`。
  - 使用同目录 `AutoTokenizer` 编码 `"The capital of France is"` -> `input_ids` 形状为 `[1, 5]`。
  - 运行前向 `model(..., use_cache=False)` -> `logits` 形状为 `[1, 5, 151936]`。
  - 对最后一个位置取 `argmax` -> 得到 token ID `12095` -> 解码为 `' Paris'`。
- **工作区当前状态**：早期原型脚本（`myvllm/model_loader.py` 和 `myvllm/generation.py`）目前不在当前工作区或 Git 历史中；仓库从干净的 `caed655` 起步，后续在 `tests/test_qwen3_parity.py` 中直接加载本地 Hugging Face `AutoModelForCausalLM` 做 logits 精度对拍。

## 路线图与任务清单

### Phase 1：单卡 Paged KV Cache + Continuous Batching

- [ ] Step 1：`config.py`、`sampling_params.py`、`engine/sequence.py`（含单元测试）
- [ ] Step 2：`engine/block_manager.py`（含单元测试）
- [ ] Step 3：`engine/scheduler.py`（Continuous Batching + 抢占，使用 mock runner 验证）
- [ ] Step 4：`layers/*` + `models/qwen3.py` + `utils/loader.py`（与 HF 基线对拍 logits 精度）
- [ ] Step 5：`engine/model_runner.py` + `utils/context.py` + Paged KV 显存分配
- [ ] Step 6：`engine/llm_engine.py` 端到端生成（`"The capital of France is"` -> `12095` / `' Paris'` 回归检查）

### Phase 2：多卡张量并行（Tensor Parallelism）

- [ ] 张量并行线性层/词表层（`ColumnParallel` / `RowParallel`）与多 rank `ModelRunner`

### Phase 3：Prefill / Decode 分离（PD Disaggregation）

- [ ] 基于 `Sequence.block_table` 的跨实例 KV Block 传输

## 推进日志

- `caed655`：初始化 `myvllm` 仓库（`README.md`、`pyproject.toml`、`.gitignore`、`myvllm/__init__.py`）。
- 2026-12-01 前：验证 WSL CUDA 环境（`PyTorch 2.15.0+cu132`）与本地 `Qwen3-1.7B` HF 单步生成基线（`"The capital of France is"` -> token `12095` / `' Paris'`）；早期原型脚本（`model_loader.py`、`generation.py`）经测试后已从工作区移除。
- 2026-12-01：在 `docs/design.md` 中确定模块化目录结构与核心接口契约，并建立 `PROGRESS.md` 跟踪环境、基线与里程碑进度。
