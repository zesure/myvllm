# myvllm 项目进度

## 运行环境

- **Windows 仓库路径**：`E:\实验2\myvllm`
- **WSL 仓库路径**：`/mnt/e/实验2/myvllm`
- **GitHub 远程仓库**：`https://github.com/zesure/myvllm.git`
- **当前分支 / 已提交版本**：`main`（远程最近确认版本 `3d8bd50`）；初始化基线为 `caed655`。Step 2、Step 3 及边界重构在本地提交后，需在 Windows PowerShell 推送。
- **WSL 虚拟环境**：`/home/noctiluca/infra/venvs/llm-lab`
- **PyTorch / CUDA**：`2.15.0+cu132`（单卡 CUDA 已实测通过，`torch.cuda.is_available() == True`）
- **本地模型**：`/home/noctiluca/models/Qwen3-1.7B`（约 3.8 GB，位于 Git 仓库之外；包含 `config.json`、权重索引、两份 `.safetensors` 分片和 tokenizer 文件；加载形态为 `Qwen3ForCausalLM`、`cuda:0`、`torch.bfloat16`，词表大小 `151936`）

在 WSL 中进入项目环境：

```bash
cd '/mnt/e/实验2/myvllm'
source /home/noctiluca/infra/venvs/llm-lab/bin/activate
```

### GitHub 推送提醒：WSL 超时，改用 Windows PowerShell

- **已遇到的现象（2026-12-01）**：WSL 中 `gh auth login --web` 连接 `github.com/login/device/code` 超时，日志出现 `198.18.0.145:443`；WSL 中 `git push` 也曾等待约 135 秒后连接失败。
- **已验证的办法**：在 Windows PowerShell 中使用 Git Credential Manager 推送成功，远程 `main` 从 `caed655` 更新到 `3d8bd50`。
- **操作建议**：当前在 WSL 中运行代码和测试，在 Windows PowerShell 中推送。两边访问的是同一个仓库，无需重新执行 `git add` 或 `git commit`。

推送命令必须在 **Windows PowerShell（提示符以 `PS` 开头）** 中执行；若仍显示 `(llm-lab) noctiluca@...$`，说明还在 WSL，可新开 PowerShell 窗口：

```powershell
cd 'E:\实验2\myvllm'
git -c credential.helper= -c credential.helper=manager push origin main
```

如出现登录窗口，按提示通过浏览器授权。上述 `-c` 参数仅对本次命令生效，不修改全局 Git 配置。

**原因边界**：当前只确认了 WSL 连接失败、Windows 推送成功；疑似与两边的代理或 DNS 设置差异有关，尚未完成根因排查。GitHub 不支持用账号密码进行 HTTPS Git 认证；此前的密码认证失败与这里的网络超时是两个问题。

## 已验证基线

- [x] **HF 参考加载与前向（`use_cache=False`）**：
  - 使用 `AutoModelForCausalLM.from_pretrained(..., torch_dtype="auto", local_files_only=True).to("cuda").eval()` 加载本地 `Qwen3-1.7B` -> 输出为 `Qwen3ForCausalLM cuda:0 torch.bfloat16`。
  - 使用同目录 `AutoTokenizer` 编码 `"The capital of France is"` -> `input_ids` 形状为 `[1, 5]`。
  - 运行前向 `model(..., use_cache=False)` -> `logits` 形状为 `[1, 5, 151936]`。
  - 对最后一个位置取 `argmax` -> 得到 token ID `12095` -> 解码为 `' Paris'`。
- **工作区当前状态**：早期原型脚本（`myvllm/model_loader.py` 和 `myvllm/generation.py`）目前不在当前工作区或 Git 历史中；仓库从干净的 `caed655` 起步。当前已完成 Step 1~3（纯 CPU 控制面：`Sequence`、`BlockManager`、`Scheduler`）；`layers/`、`models/`、`utils/` 仅有空的 `__init__.py` 占位。测试统一位于 `myvllm/test/`，后续在尚未实现的 `myvllm/test/test_qwen3_parity.py` 中直接加载本地 Hugging Face `AutoModelForCausalLM` 做 logits 精度对拍。
- **单元测试证据**：2026-12-04 在 Windows Python 与 WSL `llm-lab` 环境下均为 41 项测试全部通过（配置/采样参数 11 项、Sequence 7 项、BlockManager 14 项、Scheduler 9 项）。

在仓库根目录运行全部单元测试：

```bash
python -B -m unittest discover -s myvllm/test -p 'test_*.py' -v
```

## 路线图与任务清单

### Phase 1：单卡 Paged KV Cache + Continuous Batching

- [x] Step 1：`config.py`、`sampling_params.py`、`engine/sequence.py`（含单元测试；`Sequence` 仅保存请求数据，不再持有块大小或块表）
- [x] Step 2：`engine/block_manager.py`（含单元测试；集中管理分块计算与块表，纯 Python 块管理，尚无实际 GPU KV 张量）
- [x] Step 3：`engine/scheduler.py`（Continuous Batching + Recompute 抢占 + postprocess；纯 CPU 单元测试验证）
- [ ] Step 4：`layers/*` + `models/qwen3.py` + `utils/loader.py`（与 HF 基线对拍 logits 精度）
- [ ] Step 5：`engine/model_runner.py` + `utils/context.py` + Paged KV 显存分配
- [ ] Step 6：`engine/llm_engine.py` 端到端生成（`"The capital of France is"` -> `12095` / `' Paris'` 回归检查）

### Phase 2：多卡张量并行（Tensor Parallelism）

- [ ] 张量并行线性层/词表层（`ColumnParallel` / `RowParallel`）与多 rank `ModelRunner`

### Phase 3：Prefill / Decode 分离（PD Disaggregation）

- [ ] 基于 `BlockManager` 块表的跨实例 KV Block 传输

## 推进日志

- `caed655`：初始化 `myvllm` 仓库（`README.md`、`pyproject.toml`、`.gitignore`、`myvllm/__init__.py`）。
- 2026-12-01 前：验证 WSL CUDA 环境（`PyTorch 2.15.0+cu132`）与本地 `Qwen3-1.7B` HF 单步生成基线（`"The capital of France is"` -> token `12095` / `' Paris'`）；早期原型脚本（`model_loader.py`、`generation.py`）经测试后已从工作区移除。
- 2026-12-01：在 `docs/design.md` 中确定模块化目录结构与核心接口契约，并建立 `PROGRESS.md` 跟踪环境、基线与里程碑进度。
- 2026-12-02：完成基础块管理器与测试，修正类缩进；取消 `Sequence` 的独立块大小默认值，统一要求显式传入；同步实际测试目录和 Step 1/2 完成状态。Windows Python 下 38 项测试通过。
- 2026-12-02~03：边界重构——`Sequence` 移除 `block_size`、`block_table` 及分块方法；分块计算（`num_blocks_needed`）与块表（`_allocations`，对外 `get_block_table` 返回只读元组）集中到 `BlockManager`，`deallocate` 保持幂等。
- 2026-12-03：完成 `Scheduler`（`add` 合法性校验、prefill 优先调度、decode 补块与队尾抢占、`postprocess` 更新缓存进度与结束判断），新增 9 项调度器测试。
- 2026-12-04：Windows 与 WSL 下 41 项测试全部通过，Step 1~3 收尾。
