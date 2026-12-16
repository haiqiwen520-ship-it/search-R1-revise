# TraceCredit 分层部署与调试

存储要求：本项目生成的环境、临时文件、下载、模型、索引、缓存、日志和检查点全部放 D 盘。当前使用 Windows、VS Code 和 CPU，真实推理与训练另接可用的 Linux GPU 环境。

## 一、把 Shopping Agent 路线迁移到 TraceCredit

| Shopping Agent | TraceCredit 对应部分 |
|---|---|
| ShopSimulator | 检索服务、语料和索引，以及维护上下文的交互循环 |
| 搜索商品、查看详情、选择规格 | 生成 `<search>` 查询、接收 `<information>`、生成 `<answer>` |
| Observation | 返回的文档，被插入 Agent 上下文 |
| Baseline Agent | 不更新模型参数的搜索问答 Agent |
| Teacher 轨迹与 SFT | 可选的 Teacher 搜索问答轨迹与 SFT |
| GRPO | 问答 rollout、终局 QA Reward、组内 Advantage、策略更新 |
| TraceCredit 改进 | 树形 rollout、同前缀兄弟分支比较、局部信用对应到决策 token |

这里没有必须启动的 ShopSimulator，也没有天然对应的 `reset/step` HTTP 接口。检索服务接收查询并返回文档；问题、历史和终止状态由 `generation.py` / `generation_ts.py` 的交互循环维护。新问题对应重建上下文，执行一步对应处理模型输出并在需要时调用检索。

上一轮的 CPU 人工树和微型策略是辅助教材，不计作真实 Baseline 部署。参见 [CPU_WALKTHROUGH_zh.md](CPU_WALKTHROUGH_zh.md)。

## 二、第一层：运行环境与源码入口（CPU）

**目标：知道代码如何组织、从哪里启动，并确认项目产物位于 D 盘。**

### 第 1 步：打开项目并设置 D 盘存储

在 VS Code 打开项目文件夹，新建 PowerShell 终端，执行：

```powershell
Set-Location 'D:\A.汇丰\M2\searchR1\TraceCredit\TraceCredit'
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
. .\scripts\use_d_drive.ps1
```

如果执行脚本时出现“在此系统上禁止运行脚本”，先运行上面的第二行。它只对当前 PowerShell 进程及其子进程临时生效，关闭终端后自动恢复，不修改系统级执行策略，也不需要管理员权限。第三行开头是“点、空格、点反斜杠”。每个新终端执行一次。

**做了什么：**设置当前终端及其子进程的 TEMP/TMP、pip、Hugging Face、Torch、Conda、Jupyter、Ray、WandB 和编译缓存路径。脚本要求项目位于 D 盘，只修改当前进程的环境变量。

| 内容 | 本项目内的位置（均在 D 盘） |
|---|---|
| 已有 Python 项目环境 | `.venv-cpu/` |
| 临时文件 | `.runtime/tmp/` |
| pip 缓存 | `.runtime/cache/pip/` |
| Hugging Face 模型和数据缓存 | `.runtime/cache/huggingface/` |
| Torch、编译与字节码缓存 | `.runtime/cache/` 下相应子目录 |
| Jupyter 配置、数据和运行文件 | `.runtime/jupyter/` |
| Ray / WandB 文件 | `.runtime/ray/`、`.runtime/logs/` |
| 检查报告 | `.runtime/reports/` |
| 以后显式下载的模型、数据和索引 | `models/`、`data/`、`indexes/` |
| 轨迹、日志和检查点 | `output/`、`checkpoints/` |

继续使用项目 Python，不使用 `pip install --user` 或用户主目录作为输出目录。这些设置覆盖本项目进程可配置的存储，不迁移 Windows、VS Code 或 Codex 自身的安装与内部应用数据。使用 Jupyter 时还需确认内核继承了这些设置，本轮先使用终端调试。

### 第 2 步：检查解释器、临时目录和缓存

```powershell
.\.venv-cpu\Scripts\python.exe scripts/check_environment.py
.\.venv-cpu\Scripts\python.exe -m pip cache dir
```

**做了什么：**确认 Python 能运行，读取它真正使用的临时目录和 pip 缓存路径。

**成功标志：**解释器在 D 盘；出现 `Project storage on D: OK`；Python 临时目录为 D 盘 `.runtime/tmp`；pip 缓存为 D 盘 `.runtime/cache/pip`。CPU 阶段 `CUDA available: False` 正常。

本机 `.venv-cpu` 已创建，Python 3.12.7，通过 `--system-site-packages` 复用 D 盘 Anaconda 的 `torch 2.14.1+cpu`。它不是完整 GPU 训练环境。当前目录没有 `.git`，按解压源码使用即可。

### 第 3 步：检查真实入口

```powershell
.\.venv-cpu\Scripts\python.exe scripts/inspect_project.py
```

**做了什么：**解析源码语法并核对入口，不导入整套训练依赖。

| 功能 | 文件 |
|---|---|
| 检索服务 | `search_r1/search/retrieval_server.py` |
| 普通搜索交互 | `search_r1/llm_agent/generation.py` |
| 树形搜索交互 | `search_r1/llm_agent/generation_ts.py` |
| 分支信用 | `search_r1/llm_agent/tree_node.py` |
| 普通 PPO/GRPO | `verl/trainer/main_ppo.py` |
| 树形训练 / TraceCredit | `verl/trainer/main_ppo_ts.py` |
| RL 配置 | `verl/trainer/config/ppo_trainer.yaml` |
| 可选 SFT | `verl/trainer/fsdp_sft_trainer.py` |
| SFT 配置 | `verl/trainer/config/sft_trainer.yaml` |
| QA 评分 | `verl/utils/reward_score/qa_em.py` |

**成功标志：**语法错误数为 0，入口均显示 `FOUND`，报告保存至 `.runtime/reports/project_inspection.json`。语法通过不等于依赖齐全或训练能运行。

原始包没有 Shell 启动脚本。现有 `test_fsdp_sft_validation_loss.py` 含 CPU 可计算的测试逻辑，但模块导入连带加载训练依赖，当前最小环境不能直接把它当作独立测试运行。不要为这一步安装整个 CUDA 训练栈。

**调试顺序：**路径错误先检查当前目录；Python 找不到就用项目解释器完整路径；存储检查失败先加载 D 盘脚本；再处理具体依赖，不先升级所有包。

## 三、第二层：运行检索环境（先尝试 CPU）

**目标：不接模型，先手动查询，真正看到返回文档。**

已新增 `scripts/cpu_retrieval_server.py` 和 `data/retrieval_demo/corpus.jsonl`。语料是本次编写的 5 篇项目说明文档，用于观察检索行为，不是问答基准数据集。服务只使用 Python 标准库，按查询与文档共有的不同关键词数量排序；同分时按语料顺序返回，零匹配的文档也可能作为低分补位。它不使用 embedding、训练模型或语义理解，不需要安装额外依赖。

### 第 1 步：查看语料

```powershell
Get-Content -Encoding UTF8 data/retrieval_demo/corpus.jsonl
```

**做了什么：**看到检索范围内的文档，每行是一个 JSON 对象，包含 `id`、`title`、`text` 和 `contents`。这里先用少量英文内容，使查询命中和排序容易核对。

### 第 2 步：在终端 A 启动服务

在已经加载 D 盘设置的当前终端运行：

```powershell
.\.venv-cpu\Scripts\python.exe scripts/cpu_retrieval_server.py --corpus data/retrieval_demo/corpus.jsonl --host 127.0.0.1 --port 8000 --topk 3
```

**做了什么：**读取 D 盘语料，在内存建立简单的关键词集合，启动本机 HTTP 检索服务。`--topk 3` 是请求没有指定数量时的默认值。

**成功标志：**

```text
CPU retriever ready: http://127.0.0.1:8000/retrieve
Corpus: data\retrieval_demo\corpus.jsonl (5 documents)
```

窗口会持续运行、不返回 `PS ...>` 提示符，这是服务等待请求的正常状态。保持终端 A 开着；需要停止时在该终端按 `Ctrl+C`。

### 第 3 步：在终端 B 查询

在 VS Code 新建第二个 PowerShell 终端，先初始化：

```powershell
Set-Location 'D:\A.汇丰\M2\searchR1\TraceCredit\TraceCredit'
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
. .\scripts\use_d_drive.ps1
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/healthz'
```

**做了什么：**给新终端同样配置 D 盘路径，检查服务是否就绪。预期 `status` 为 `ok`，`documents` 为 `5`。

再查询：

```powershell
$queryBody = @{queries=@('branch credit sibling'); topk=2; return_scores=$true} | ConvertTo-Json
$queryResult = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/retrieve' -Method Post -ContentType 'application/json' -Body $queryBody
$queryResult | ConvertTo-Json -Depth 8
```

**做了什么：**模拟 Agent 发出搜索请求，要求最多返回两篇文档，并包含匹配分数。预期第一篇 `id` 是 `credit-001`、标题为 `Branch credit`，分数为 `3.0`。这里分数是匹配关键词数，不是最终回答 Reward、置信概率或分支信用。

将查询改为 `NVIDIA GPU optimizer CUDA` 再执行，应看到第一篇变为 `gpu-001`、标题为 `GPU training`，分数为 `4.0`。

Agent 实际请求：

```json
{"queries": ["your question"], "topk": 3, "return_scores": true}
```

期望返回结构：

```json
{"result": [[{"document": {"contents": "Document title\nDocument text"}, "score": 1.0}]]}
```

### 第 4 步：自动检查并保存结果

```powershell
.\.venv-cpu\Scripts\python.exe scripts/test_cpu_retrieval.py
```

**做了什么：**检查健康状态、两个查询的首篇文档、返回数量、带分数/不带分数的结构、错误输入的 HTTP 400 响应，然后将请求和返回保存到 D 盘 `output/retrieval_demo/smoke_test.json`。出现 `PASS: CPU retrieval endpoint` 代表本层检查通过。

**源码限制：**原有 dense 编码器和输入直接调用 `.cuda()`，只安装 `faiss-cpu` 不会让整个服务在 CPU 上运行。原有 BM25 分支依赖 Pyserini/Lucene。本次标准库 CPU 服务是新增的入门检索入口，返回数据结构与 Agent 的 `/retrieve` 契约一致。模型推理、真实 Agent 交互和正式 dense 索引接入仍未运行。

**通过标准：**服务正常，查询返回相关实际文档，接口与 Agent 一致。小语料方案用于调通管线，不能替代正式实验指定的语料、编码器和索引。

**调试：**连接失败查进程和端口；HTTP 错误查请求字段；空结果查语料/索引；结果不相关查编码器与索引是否匹配。先修检索，再接模型。

若出现 `WinError 10048`，通常是 8000 端口已占用。先查看是否自己已经启动了服务；也可以改为 `--port 8001`，并把查询地址同步改成 8001，自动检查使用 `--url http://127.0.0.1:8001`。不要随意终止其他应用的进程。

## 四、第三层：Baseline 搜索问答 Agent（需要推理资源）

**目标：不更新参数，运行真实的“问题 → 搜索 → 文档 → 回答”轨迹。**

按用户的新方向，本层开始将模型下载、推理和后续训练放在云端，本机保留 D 盘代码与结果。平台、存储分工、显存起步目标和具体迁移顺序见 [CLOUD_PLAN_zh.md](CLOUD_PLAN_zh.md)。模型还没有下载，GPU 配置也没有实测。

1. 确定可用推理环境，先核对 Linux、Python、GPU、显存和版本，再下载模型。本机下载和结果仍在 D 盘；远端使用明确指定的数据盘目录。
2. 准备少量 QA 数据，包含 `prompt`、`data_source`、`reward_model.ground_truth.target`。自定义数据需要补评分映射，不能伪装成其他基准来源。
3. 确认模型能生成约定的 `<search>...</search>` 和 `<answer>...</answer>`。
4. 接通第二层的检索服务，运行一条真实模型轨迹。
5. 保存问题、查询、文档、回答和评分，再扩展到少量固定验证题。

源码有可复用的 Baseline 路径：`main_ppo_ts` 的 `+trainer.val_only=true` 配合 `+trainer.val_before_train=true`，验证结束后返回，不执行参数更新；可用 `+trainer.val_dump_dir=...` 保存轨迹。必须先准备数据、模型和 GPU 依赖，再按实际机器缩小批量、并行数和长度。该路径复用训练框架，仍可能初始化部分训练组件，不能按纯推理的显存占用估算。

`main_generation.py` 是按 Prompt 生成文本，不等同于接通检索的 Agent。仓库的 vLLM rollout 由内部 worker 管理，默认路线不要求先另开 `vllm serve`；外置推理服务则需要额外适配。

**通过标准：**至少一条真实模型生成的轨迹调用搜索、接收文档、产生答案并保存，且没有 optimizer 更新。

**评分调试：**当前 `qa_em.py` 在 Prompt + Response 中找至少两组 `<answer>...</answer>` 后取最后一组。因此要保留源码 Prompt 的答案格式示例，先核对正确回答确实能得 1 分。全零分时先查标签与答案提取。

## 五、第四层：可选 SFT（需要 GPU）

**目标：模型不能稳定使用搜索格式时，通过监督轨迹学习交互。已有合适模型时可跳过。**

1. 准备、审核 Teacher 搜索问答轨迹；当前源码包未提供这些轨迹和 Teacher 权重。
2. 转为 SFTDataset 接受的 chat `messages`，核对模型输出和外部 Observation 的监督掩码。
3. 检查截断，先人工核对一个样本。
4. 使用 `fsdp_sft_trainer.py` 和 `sft_trainer.yaml` 启动小规模训练。
5. 根据实际 GPU 选择全参数或 LoRA；默认 `model.lora_rank=0` 没有启用 LoRA，正数才走 PEFT 分支。
6. 保存和重载权重，重新运行第三层固定验证题。

**通过标准：**掩码正确，损失和梯度正常，Checkpoint 可重载，模型实际交互格式改善。损失下降本身不能证明搜索问答能力提高。

## 六、第五层：GRPO，再启用 TraceCredit（需要 Linux GPU）

**目标：先跑通真实 Agent RL，再核对本项目的局部信用。**

先固定模型、数据、检索和预算，使用普通搜索 rollout 与 `algorithm.adv_estimator=grpo`，仅做 1～2 次更新。普通线性入口是 `python -m verl.trainer.main_ppo`。

检查真实查询和文档、答案 Reward、每问题大于 1 的采样组、Advantage 分组、排除外部文档/padding 的损失掩码、有限的梯度、实际参数变化和权重保存。启动命令必须配置模型、数据、检索、采样数、批量、并行度、精度与输出路径。

然后使用树形入口 `python -m verl.trainer.main_ppo_ts`，配置：

```text
algorithm.adv_estimator=branch_credit
actor_rollout_ref.rollout.tree_search=true
algorithm.branch_credit_coef=1.0
algorithm.branch_credit_normalization=sibling_std
algorithm.branch_credit_clip=3.0
algorithm.branch_credit_no_sibling=zero
```

以上仅为关键开关，不是完整可执行命令，还需配置树预算等参数。保存树与选中轨迹，核对同前缀兄弟比较、局部信用对应的 token，以及真正执行的参数更新。全对、全错、没有兄弟分支时局部信用可能为零，需要查看树再判断。

先比较同树预算下 `branch_credit_coef=0` 与 `1`，隔离局部信用项的作用；与线性 GRPO 比较时再核对总 rollout 预算。

不能照搬 Shopping 项目的“96GB”要求。显存取决于模型、actor/ref/优化器、精度、并发、树预算、序列长度、KV Cache 以及检索器是否共享 GPU。当前默认是 8 卡、训练批量 1024，必须按目标机器改小后测量。

## 七、当前进度与逐步调试方式

每次推进一个小目标：给命令 → 说明用途 → 检查输出 → 定位首个失败点 → 修复 → 重试相关部分 → 再进入下一层。

已完成：用户终端的第一层检查，以及 CPU 小语料检索服务的手动查询与自动 HTTP 检查。上一轮 CPU 算法演示仍为辅助教材。请求和结果记录位于 D 盘 `output/retrieval_demo/smoke_test.json`。

未完成：正式语料/dense 检索、模型推理、真实 Baseline、SFT、真实 GRPO/TraceCredit 训练。

当前开始准备第三层云端环境，先选择可控的 Linux GPU 主机、存储和起步预算；模型直接在云端下载，检索服务一同迁移。先核对机器和目录，再安装依赖及下载模型。
