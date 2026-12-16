# 第一次真实模型轨迹：AutoDL 单卡推理

这次只运行一条真实模型问答，不训练。默认目标模型为 `Qwen/Qwen3-4B`，小语料是 5 篇说明文档。成功条件是模型自行输出查询，仓库搜索循环调用检索、追加文档，然后模型输出答案。答案是否正确还需人工对照文档。不要把接口测试或固定假输出当作真实 Qwen 成功。

当前准备了推理适配器、安装程序和有时限的运行程序，尚未创建 AutoDL 实例或完成 GPU 实测。浏览器控制模块在本次会话中不可用，需用户完成必要的网页点击和云端命令，助手逐步核对。

## 1. 页面选择

AutoDL 市场中选择按量、单张 RTX 3090/4090 24GB。地区可以切换到有余量的位置。先看最终小时价、CPU 内存、磁盘和镜像：初期推荐至少 16GB CPU 内存、能存放依赖和模型的数据盘，约 100GB 可用空间更宽裕；不要购买本次不需要的多卡或大显存配置。

镜像先寻找 Python 3.12，最好带与 Torch 2.6.0/CUDA 12.4 接近的基础环境。最终依赖会安装到数据盘上的独立环境，避免覆盖系统环境。若页面没有这一组合，先回报选项，按实际环境调整，不随意选最新版 GPU/镜像。

截图中的 84GB RTX 6000D 不是当前方案所需。优先看 3090/4090 的真实库存和最终租价后再创建。

## 2. 开机、时限和无卡准备

无卡模式适合轻量上传、下载，但只有 2GB 内存，大型依赖安装可能失败。创建/正常开机后先在 AutoDL 页面设置明确的定时关机截止时间并核对；装包较慢时不要在无人关注下无限延长。

关闭终端不等于平台关机。每日收尾要在 AutoDL 控制台确认实例“已关机”。目前助手没有账户控制通道，不能后台替用户执行或验证平台动作。

## 3. 云端终端先检查

在 AutoDL 的 JupyterLab 终端中执行，不在 Windows PowerShell 执行：

```bash
python --version
nvidia-smi
df -h
free -h
```

把结果用于核对 Python、GPU 驱动、磁盘挂载与内存。无卡模式没有 GPU 是预期现象。本机 `use_d_drive.ps1` 不在 Linux 中运行；这里使用云端数据盘。

## 4. 上传源码

本地源码包位于 D 盘 `output/cloud_bundle/tracecredit_source.zip`，不包含模型和 Windows 环境。用 JupyterLab 上传至实际数据盘，然后在该数据盘下建项目文件夹并解压。

以下假定检查确认的数据盘是 `/root/autodl-tmp`：

```bash
mkdir -p /root/autodl-tmp/tracecredit/source
unzip /root/autodl-tmp/tracecredit_source.zip -d /root/autodl-tmp/tracecredit/source
cd /root/autodl-tmp/tracecredit/source
python scripts/cloud/preflight.py --data-root /root/autodl-tmp --mode prepare
```

路径与上传位置不同时先调整。后续 `--root` 指向云端数据盘的项目目录，模型、虚拟环境和缓存都在其中。

## 5. 安装独立推理环境并直接在云端下载模型

确认 `python` 为 3.12，当前在 source 目录后运行：

```bash
python scripts/cloud/setup_baseline.py --root /root/autodl-tmp/tracecredit --model Qwen/Qwen3-4B
```

程序建立数据盘 `envs/baseline`，安装 `requirements-baseline.txt`，检查依赖，再下载模型到 `models/Qwen--Qwen3-4B`。下载会记录模型仓库与实际 commit。此步骤没有训练，也不自动关机；完成后若暂时不继续推理，立即在平台关机。

环境采用 vLLM 0.8.5.post1、Transformers 4.51.3 和仓库可用的协议依赖，不执行完整 `pip install -e .` 训练安装。Ray 仅因仓库 DataProto 的导入需要而安装，本次不会初始化 Ray 集群。

若网络、镜像源、包版本或空间出错，先保存报错并关机，核对后再重试，不让 GPU 无限制空等。准备阶段可用无卡模式的部分尽量在无卡模式处理；2GB 内存下失败的操作再转有卡环境执行。

## 6. 启动一次有时限的 Baseline

只在自己的 AutoDL 测试实例使用下面的关机选项，先保存其他任务，再核对平台的定时关机：

```bash
python scripts/cloud/run_baseline.py --root /root/autodl-tmp/tracecredit --model Qwen/Qwen3-4B --minutes 30 --shutdown
```

此命令启动 8000 端口的 CPU 检索服务和 8001 端口的 vLLM。vLLM 只加载一个推理模型，单并行、最多 4096 上下文、最多一个同时生成的序列、70% 显存预算，未开启训练 worker 或优化器。

模型输入通过 HTTP 适配为仓库 DataProto，再由原始 `LLMGenerationManager.run_llm_loop` 执行搜索和回答。默认关闭 Qwen3 thinking，先聚焦短轨迹与动作格式。模型必须自行产生 `<search>` 和 `<answer>`；程序不会替模型伪造查询或最终答案。

整个运行上限为 30 分钟，成功、失败或常规超时后都清理自己启动的子进程；`--shutdown` 会在收尾请求 `/usr/bin/shutdown`。平台定时关机用于在意外断线/进程被强制终止等情况下提供额外时限。请求返回或 SSH 断开仍不等同于已验证停机，最后必须到 AutoDL 确认“已关机”。

## 7. 查看轨迹

输出保存在云端数据盘 `output/baseline_<时间>_UTC/`：

| 文件 | 含义 |
|---|---|
| `vllm.log` | 模型加载、推理服务日志 |
| `retrieval.log` | 检索服务请求 |
| `agent.log` | Agent 执行和简要结果 |
| `run_status.json` | 程序返回、错误和关机请求记录，不代表控制台停机验证 |
| `trajectory/trajectory.md` | 按顺序记录模型输出、检索文档和观察的可读轨迹 |
| `trajectory/events.jsonl` | 可解析的逐事件记录 |
| `trajectory/response.txt` | 最终拼接的响应 |
| `trajectory/summary.json` | 查询数、最终答案、完成状态、更新次数（应为 0） |

若模型直接回答而未搜索，或一直输出无效标签，`completed_with_search=false`，程序返回非零状态，仍保存可检查的轨迹；这属于 Baseline 的实际表现，应据输出调试提示和模型。一次搜索成功也不能证明正式数据集效果或 TraceCredit 改进有效。

下载结果到本机时使用 D 盘。真正完整部署还需要正式检索数据、数据集、SFT/GRPO/TraceCredit 训练与评估，当前先把这一条真实轨迹走通。
