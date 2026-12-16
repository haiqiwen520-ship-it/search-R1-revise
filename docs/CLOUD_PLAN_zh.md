# TraceCredit 云端方案

本方案根据用户的新方向：模型直接在云端下载、加载和训练，本机不再安排模型下载。模型选型、GPU 和最终启动配置尚未在云端验证，当前未创建付费实例。

最新方向：用户选择 AutoDL，先了解价格和关机操作，再开展不更新参数的 Baseline；模型倾向 2B/4B，待明确具体系列。模型证据、参考价格、无卡模式与停机流程见 [AUTODL_BASELINE_zh.md](AUTODL_BASELINE_zh.md)。下文 0.5B / 3B 是早先的规模示例，不代表当前已选定模型。

## 1. 当前进度

本机已完成基础运行环境，以及小语料 CPU 检索服务的手动查询和自动 HTTP 检查。第三层的语言模型尚未加载。当前检索是 5 篇说明文档的关键词匹配，只验证接口。

第三层要观察真实模型自动生成搜索词、调用检索、读取返回文档和回答问题；仅让 Qwen 回答一句话，还不算搜索 Agent 跑通。第四层是可选的 SFT，第五层才是 GRPO / TraceCredit 参数更新。

## 2. 本地与云端的分工

| 本机 Windows | 云端 Linux GPU |
|---|---|
| 在 D 盘保存源码和操作说明 | 直接下载原始模型、tokenizer 和所需数据 |
| VS Code 编辑、终端连接 | 运行检索服务和模型推理 |
| 查看下载回来的轨迹、日志、图表 | 运行 Baseline、可选 SFT、GRPO 和 TraceCredit |
| 重要结果备份到 D 盘 | 模型、环境、缓存和检查点放在明确的数据盘目录 |

模型可以通过 Hugging Face 下载工具直接下载到运行命令的云主机，不需要经过个人电脑。后续训练加载云端同一份原始模型，更新后的权重另存为 Checkpoint；推理环境和训练环境是否合并，要以依赖检查结果决定。

云端检索服务也一起迁移。云主机的 `127.0.0.1:8000` 指向云主机自身，无法直接访问本机 Windows 上的同名地址。先把现有小服务与小语料一起上传，验证完整模型交互，再更换正式检索方案。

## 3. 平台选择

| 方案 | 定位 | 存储安排 |
|---|---|---|
| AutoDL 按量 Linux GPU 实例 | 默认起点，用于逐步调试和后续训练 | 使用实际挂载的数据盘，例如 `/root/autodl-tmp`，先检查再创建项目目录 |
| RunPod GPU Pod | 备选的可控 Linux GPU 主机 | 提前配置需要的持久卷；Network Volume 可独立于 Pod 保留 |
| Colab | 可做 notebook 推理学习 | 不作为本项目后续完整 Ray/FSDP 训练的默认环境 |

AutoDL 的实例停止与释放是不同操作；关机后的保存范围、保留期限和磁盘费用要在创建页面及当前文档核对。RunPod 的容器盘、Volume Disk 和 Network Volume 生命周期也不同。计算停止后仍可能有存储费用，重要结果同时备份到本机 D 盘。

Colab 的 GPU、使用时长不保证，免费层还限制分布式工作进程。这份项目使用 Ray 和分布式训练组件，因此不把一次 Colab 推理成功视为完整训练环境可用。

## 4. 分预算选起步机器

下面是待验证的起步目标，不是本仓库已经实测通过的显存最低要求。

| 目标 | GPU 起点 | 模型与工作量 |
|---|---|---|
| 优先降低调试成本 | 单张 RTX 4090 24GB 等兼容显卡 | 先用 Qwen2.5-0.5B 量级模型跑真实推理/搜索，再尝试极小的 RL 更新 |
| 从较大模型起步、保留训练余量 | 单张 A100/A800 80GB 等兼容显卡 | 可评估 Qwen2.5-3B 量级模型的原生 Baseline 与小规模训练 |

48GB 是两者之间的选择，但仍需要按目标模型和预算验证；不把显存档位当成训练保证。大模型、多棵树、更长上下文和正式检索索引可能需要更大或多卡配置。

建议先按小时使用，不先预付长周期。调试阶段关注是否完整执行一次搜索轨迹和一次参数更新，不用小模型的成绩评价 TraceCredit 方法优劣。基础 Instruct 模型是否稳定输出搜索标签也要观察；若不稳定，检查提示、模型或后续 SFT。

本项目默认 8 卡和大批量，以上单卡方案必须重新配置。训练显存包含 actor、参考模型、rollout 模型、梯度、优化器状态、激活值和 KV Cache，不能根据下载文件大小估计。

初期可为小模型和小数据安排约 100GB 可用数据盘空间，保存数量受控的 Checkpoint；这不是完整维基语料/索引的容量规划。配置 CPU 内存时也要考虑加载、offload 和检索，不能只看 GPU。

## 5. 云端的具体操作顺序

1. 选择平台、单卡型号、计费方式和数据盘；先明确每小时预算与存储费用。
2. 创建 Linux 环境并连接终端。基础镜像要与目标 Torch/CUDA 对齐，不选择仅提供模型 API 的产品来替代可训练的主机。
3. 只做环境检查：`nvidia-smi`、`python --version`、`df -h`、`free -h`，确认 GPU、驱动和真正的数据盘挂载点。
4. 在数据盘内规划源码、模型、缓存、数据、轨迹和 Checkpoint 目录；Linux 不执行本机的 `use_d_drive.ps1`，改用相应的 Linux 环境变量设置。
5. 上传源码和小语料，排除本机 `.venv-cpu`、`.runtime` 等目录。Windows 环境不能直接复制成 Linux Python 环境。
6. 在云端新建并核对 Python 3.12 / Torch 2.6.0 / vLLM 0.8.5.post1 训练栈；补齐实际依赖并检查，不直接覆盖镜像中所有包。
7. 确定目标 Qwen 版本后，由云主机直接下载到数据盘，先验证 tokenizer 和一次短文本生成。
8. 在同一云主机启动检索服务，接通模型与交互循环，保存一条完整轨迹。
9. 固定少量验证题得到 Baseline，再按需 SFT，之后跑 1～2 次真实 GRPO/TraceCredit 更新。
10. 保存成功时的依赖、模型版本、配置与结果，才扩大数据、树预算和训练步数。

## 6. 已核对的官方资料

- [AutoDL 新手指引](https://www.autodl.com/docs/quick_start/)
- [AutoDL 存储与环境说明](https://www.autodl.com/docs/env/)
- [RunPod 存储类型](https://docs.runpod.io/pods/storage/types)
- [RunPod Network Volume](https://docs.runpod.io/storage/network-volumes)
- [Colab FAQ](https://research.google.com/colaboratory/faq.html)
- [vLLM 0.8.5 GPU 环境要求](https://docs.vllm.ai/en/v0.8.5/getting_started/installation/gpu.html)
- [Hugging Face 下载工具](https://huggingface.co/docs/huggingface_hub/en/guides/download)

本方案没有锁定实时云主机价格、库存或某张卡一定能跑通的训练配置。下一步先结合平台的候选机器和预算选择，再生成对应的安装与启动命令。
