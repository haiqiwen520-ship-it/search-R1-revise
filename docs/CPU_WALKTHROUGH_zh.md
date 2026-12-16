# TraceCredit CPU 辅助教材：信用分配与微型更新

> 这是辅助教材。真实部署主线见 [DEPLOYMENT_zh.md](DEPLOYMENT_zh.md)。人工树和微型策略不算已经运行了 Baseline Agent。
>
> 所有 PowerShell 操作之前，先在项目根目录执行 `. .\scripts\use_d_drive.ps1`，让临时文件和缓存落到 D 盘。环境已经创建时无须重复创建。

这份说明针对当前源码，不照搬其他项目的入口。原始压缩包没有附带启动脚本、训练数据、模型、检索索引或历史实验。本文配套的 `scripts/check_environment.py` 和 `scripts/cpu_walkthrough.py` 是本次新增的学习入口。

## 1. 先确定每一阶段的目标

| 阶段 | 在哪里运行 | 做什么 | 通过标准 |
|---|---|---|---|
| 一：核心算法 | 本机 Windows，CPU | 构造树，计算兄弟分支信用，对齐 token | 输出正负信用，观察文本和 padding 的信用为 0 |
| 二：微型更新 | 同一 CPU 环境 | 采样、合成 Advantage、计算策略损失、反向传播、保存/加载 | 更好动作的概率上升，Checkpoint 重载一致 |
| 三：小规模真实训练 | Linux + NVIDIA GPU | 小模型 + 少量真实 QA 数据 + 检索服务，运行 1～2 次更新 | 完成真实 rollout、参数更新、轨迹与权重保存 |
| 四：正式对照实验 | 配置验证过的 GPU 环境 | 同数据同预算比较普通 GRPO 和 branch credit | 多随机种子的独立评估及完整运行记录 |

前两阶段不下载模型、不调用收费 API。第三阶段才涉及真正的大模型 Agent 训练。微型实验不能证明完整训练已部署，也不能证明方法提高了问答准确率。

本机没有 NVIDIA GPU 时，安装 CUDA 或 WSL 不会凭空产生 GPU。当前训练代码使用 CUDA、NCCL、FSDP 和 vLLM；完整训练应另放在 Linux GPU 环境。[vLLM 0.8.5 的安装要求](https://docs.vllm.ai/en/v0.8.5/getting_started/installation/gpu.html)也列出了 Linux 和 Python 3.9～3.12。

## 2. 当前电脑已经核实的情况

2026-12-13 在这个工作区实际检查到：

- 源码位置：`D:\A.汇丰\M2\searchR1\TraceCredit\TraceCredit`。
- 已有 Anaconda：`D:\anaconda`，Python 3.12.7。
- Anaconda 已有 `torch 2.14.1+cpu`，`torch.cuda.is_available()` 为 `False`。
- 当前终端没有直接找到 `python`、`conda`；使用可执行文件的完整路径即可运行。
- 当前目录没有 `.git`，按解压后的源码使用即可。

CPU 学习入口只需 PyTorch。为此删除了 `tree_node.py` 中两项没有使用的导入，避免单独使用树算法时连带要求 Pydantic 和整套 `verl.DataProto` 依赖。信用计算方法没有改变。

CPU 使用现有的 PyTorch 2.14.1，GPU 训练另建环境，采用该训练源码对应的版本组合。两者不要求使用同一个 PyTorch 版本。

## 3. 第一步：打开正确的项目目录

在 VS Code 选择“文件 → 打开文件夹”，打开上面的源码目录。然后选择“终端 → 新建终端”，使用 PowerShell。

```powershell
Set-Location 'D:\A.汇丰\M2\searchR1\TraceCredit\TraceCredit'
Get-ChildItem
```

**做了什么：**把终端的工作目录设为项目根目录，之后相对路径都从这里计算。

**成功标志：**看到 `README.md`、`pyproject.toml`、`search_r1`、`verl`，以及本次新增的 `scripts`、`docs`。不需要再次 clone 其他 Search-R1 仓库。

## 4. 第二步：建立本项目的 CPU 环境

本次已经在项目内创建 `.venv-cpu`。下面的创建命令是记录，新使用这个工作区时无须重复创建。

```powershell
& 'D:\anaconda\python.exe' -m venv --system-site-packages .venv-cpu
```

**做了什么：**用已有 Python 3.12 创建项目环境，并通过 `--system-site-packages` 复用 Anaconda 已安装的 CPU PyTorch，避免重复下载。项目环境会继承基础环境中的包；它不是依赖完全隔离的环境，适合当前 CPU 学习阶段。没有修改 Anaconda 的包。

不要求激活环境，直接使用项目环境中的 Python：

```powershell
.\.venv-cpu\Scripts\python.exe scripts/check_environment.py
```

**成功标志：**Python 是 3.12，`torch` 有版本号，`CPU tensor check` 是 `[2, 3]`，末尾出现 `CPU walkthrough requirements: OK`。`CUDA available: False` 在本阶段完全正常。`ray`、`vllm` 未安装也正常。

如果换到一台没有 PyTorch 的电脑，可以创建干净环境后安装 CPU 版：

```powershell
py -3.12 -m venv .venv-cpu
.\.venv-cpu\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
```

这两行只适用于已安装 Python 3.12 且 `py` 可用的其他电脑；当前电脑使用前面的 Anaconda 路径。[PyTorch 官方历史版本页](https://pytorch.org/get-started/previous-versions/)提供了 2.6.0 的 CPU 安装源。

此时不要执行原始 `pip install -r requirements.txt` 或整套 GPU 安装命令，其中包含 `flash-attn` 等本阶段不需要的组件。

## 5. 第三步：让 VS Code / Jupyter 使用同一个 Python

在 VS Code 按 `Ctrl+Shift+P`，选择 `Python: Select Interpreter`，再选择“输入解释器路径”：

```text
D:\A.汇丰\M2\searchR1\TraceCredit\TraceCredit\.venv-cpu\Scripts\python.exe
```

**做了什么：**让编辑器的运行按钮、补全和调试指向本项目环境。终端里显式调用这个完整路径仍然最容易核对。

如果使用 `.ipynb`，在右上角“选择内核”中选同一个环境，然后运行：

```python
import sys
print(sys.executable)
```

**成功标志：**路径包含本项目的 `.venv-cpu`。当前基础环境已有 `ipykernel`；若其他电脑提示缺少它，在项目环境内安装 `python -m pip install ipykernel` 后重新选择内核。

可以在 notebook 中用以下方式运行演示，不必把脚本逐行拆开：

```python
from pathlib import Path
import subprocess
import sys

project = Path(r"D:\A.汇丰\M2\searchR1\TraceCredit\TraceCredit")
subprocess.run([sys.executable, "scripts/cpu_walkthrough.py", "--stage", "all"],
               cwd=project, check=True)
```

## 6. 第四步：运行 CPU 信用分配演示

在项目根目录的 PowerShell 中执行：

```powershell
.\.venv-cpu\Scripts\python.exe scripts/cpu_walkthrough.py --stage credit --output output/credit_only
```

**做了什么：**脚本手工建立一棵树，并实际调用仓库的 `TreeNode.calculate_branch_credit_from_root()` 和 `get_branch_credit_from_leaf()`：

```text
同一个问题
├── 检索决策 A：后续平均 Reward = 1.0
│   ├── A0：Reward = 1
│   └── A1：Reward = 1
└── 检索决策 B：后续平均 Reward = 0.5
    ├── B0：Reward = 0
    └── B1：Reward = 1
```

A 相对兄弟分支 B 的原始信用为 `1.0 - 0.5 = +0.5`，B 为 `-0.5`；使用默认兄弟标准差归一化后约为 `+2`、`-2`。

B1 虽然最终成功，其前面的 B 决策仍得到负的局部信用，最终回答决策得到正信用。它展示了局部信用和整条轨迹最终成败的区别。A0、A1 都成功，因此它们之间没有局部优劣信号，回答决策的局部信用为 0。

**成功标志：**末尾出现 `PASS: credit walkthrough`，并生成 `output/credit_only/trace.json`。其中记录 token 角色、Reward、全局/局部/合成 Advantage、掩码和分支统计。观察文本和 padding 的局部信用必须为 0。

这个演示的树、Reward 和 token ID 都是人工构造的，没有真实模型生成或真实检索。

## 7. 第五步：运行一次完整的微型策略更新

```powershell
.\.venv-cpu\Scripts\python.exe scripts/cpu_walkthrough.py --stage all
```

**做了什么：**先重复前面的信用计算，再对一个只有 3 个状态、每个状态 2 个动作的微型策略执行：

1. 从初始策略采样一个动作，演示采样操作；用于更新的四条轨迹仍是前面枚举的固定样例。
2. 用这一个问题的四个终局 Reward 计算全局 GRPO Advantage。
3. 以系数 1 把真实树代码算出的局部信用加到全局 Advantage 上。
4. 计算教学用的 PPO 裁剪策略损失，只对策略 token 计入损失。
5. 执行 `backward()` 和一次 SGD 参数更新。
6. 保存参数和优化器状态，再读回并比较输出。

**本机实测成功结果：**

```text
Global per leaf: [0.5, 0.5, -1.5, 0.5]
gradient norm=1.030773
P(A): 0.500000 -> 0.531209
P(correct answer | B): 0.500000 -> 0.518741
Checkpoint saved; parameter/optimizer reload verified.
PASS: all walkthrough
```

第一次损失显示为 0 也可能有非零梯度；这个对称样例的正负损失数值恰好抵消。这里同时检查了梯度非零、概率变化和权重重载，不能只看损失数值。

产物在 `output/cpu_walkthrough/`：

| 文件 | 内容 |
|---|---|
| `trace.json` | 四条人工轨迹的 Reward、token 掩码和 Advantage |
| `update.json` | 损失、梯度范数、更新前后动作概率、重载结果 |
| `toy_checkpoint.pt` | 微型策略参数与优化器状态 |

同一输出目录重复运行会覆盖这几个演示文件。需要保留一次结果时，使用不同的 `--output`。

这一步没有调用 Ray/FSDP/vLLM，也没有训练 Qwen。它验证的是信用分配逻辑和教学用的策略更新过程。

真实检索服务、Baseline Agent、可选 SFT 和 RL 的部署顺序请回到 [部署主线](DEPLOYMENT_zh.md)。
