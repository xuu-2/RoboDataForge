# 批量处理

`batch.py` 提供目录级入口：递归发现 HDF5、逐条清洗并分流、生成 QC 清单，再将通过的数据合并为一个 LeRobot 数据集。当前默认顺序处理，优先控制内存和磁盘负载。

## 准备环境

先按[端到端说明](end-to-end.md#环境与固定版本源码)安装核心依赖，准备两套固定版本 LeRobot 源码与依赖。将 `configs/executors.example.json` 复制为 `configs/executors.local.json`，填写对应 Python 和源码路径。批次内数据应使用相同的 HDF5 布局及机器人配置，输入目录需完整可读。

## 一条命令运行

```bash
python batch.py run --input ./data/raw --config configs/zerith_h1_139.sample.json --output ./batches/job_001 --executors configs/executors.local.json
```

输入目录和输出目录应分开，输出不能放在输入内部。示例输入：

```text
data/raw/
├── task_a/
│   └── episode_001/
│       ├── episode.hdf5
│       ├── episode_meta.json
│       └── videos/rs/...
└── task_b/
    └── episode_002/
        └── episode.hdf5
```

程序递归处理 `.hdf5` / `.h5`，跳过符号链接、隐藏目录和 `failed_episodes`。默认等待文件最后修改时间超过 5 秒，并在哈希和清洗前后检查大小、修改时间及内容完整性；仍在写入或变化的文件暂缓处理。

只有 HDF5 也可以处理；缺少配套视频时，QC 可使用 HDF5 逐帧图像，视频时间轴检查会标记为不可用。

## 标签与去重

默认 `--task-mode metadata`，按顺序从每条 HDF5 的 `instruction`、`language_instruction`、`task_name` 属性读取任务文本，避免所有数据误用示例任务名。没有任务标签的文件记录为不合格，原文件保留。

如果确定整批都是同一任务，可以显式使用 `--task-mode config`，使用配置中的 `mapping.task`。不同机器人、特征顺序、动作约定或 FPS 不应混在同一次转换中。

相同内容按 SHA256 去重，即使文件改名或复制到不同目录也只处理一次。重复路径记录在批次状态中，不会增加训练样本权重。

## 清洗分流与转换时机

每条录制沿用[三路分流](cleaning-routing.md)：

- 自动通过：加入待转换集合，不为每条录制重复导出独立数据集。
- 待复核：加入 `qc_queue.json`。
- 剔除：保留原因，排除转换。

默认只有整批清洗和 QC 均已处理完，才合并转换。存在待复核、未完成扫描、暂缓文件或处理错误时，不会悄悄转换成“完整批次”。

若明确希望先转换已经通过的子集，可加 `--accepted-only`：

```bash
python batch.py convert --batch ./batches/job_001 --executors configs/executors.local.json --accepted-only
```

这会保留待处理清单，并把批次状态标为子集完成。后续通过更多数据后再次转换，会创建包含最新通过集合的新版本，不向旧数据集盲目追加。

## 批量 QC

先只执行清洗：

```bash
python batch.py process --input ./data/raw --config configs/zerith_h1_139.sample.json --output ./batches/job_001
```

查看 `qc_queue.json` 或 `records.csv`，使用完整 ID 或唯一前缀打开某条数据的 QC 工作台：

```bash
python batch.py serve-qc --batch ./batches/job_001 --id <record_id> --executors configs/executors.local.json --port 7892
```

访问方式与[单条工作台](end-to-end.md)相同：使用该 case 下 `.web-token` 的私有访问链接。复核通过后仅加入批次的待转换集合；不会立即为这一条单独转换。

实际完成复核后，也可以从命令行记录：

```bash
python batch.py review --batch ./batches/job_001 --id <record_id> --reviewer qc-01 --decision approved --note "已完成五项检查" --checklist video alignment events action_semantics task_outcome
```

不通过时使用 `--decision rejected` 并填写原因，不需要勾选通过检查。全部复核结束后：

```bash
python batch.py convert --batch ./batches/job_001 --executors configs/executors.local.json
```

## 真实数据联调结果

2026-12-08，在 Linux / RTX 3080 Ti 主机使用两条已有的零次方 SDK 1.3.9 录制验证：

| 项目 | 结果 |
|---|---|
| 输入 | 两条不同任务录制，395 + 301 帧；额外加入一个内容重复文件和一个明确标记的合成损坏文件 |
| 分流 | 两条真实录制自动通过，损坏文件拒绝，重复文件不重复计入 |
| 合并 | 696 帧、5 个切段、两条任务标签；state/action 各 21 维，排除底盘 |
| LeRobot v2.1 / v3.0 | 两套官方 writer 写入与 loader 读取均通过 |
| 数值与时间 | 每种格式逐帧核对 696 帧的 state/action、源记录、源帧号及整数纳秒时间 |
| 图像与边界 | 每种格式抽查 45 组 RGB；5 个 episode 末端的动作补齐检查通过 |
| 恢复检查 | 再次扫描与转换复用原 case、manifest、attempt 及导出；内容和 manifest 修改时间均未改变 |
| 软件检查 | 本机与处理主机 50 项测试通过 |

这些是处理与格式联调结果，尚未验证模型训练效果或所有任务上的清洗阈值。批次中没有需要人工批准的真实样本；人工通过/拒绝及转换门禁由合成工作流测试覆盖。

## 中断恢复

重复执行同一条 run / process 命令即可恢复：

- 已完成且来源未变的清洗结果直接复用，保留原 QC 决定。
- 新增文件继续处理；源内容改变后建立新的记录和处理版本。
- 处理中断或失败的 case 使用新 attempt，避免覆盖完整或不完整的旧结果。
- 成功转换的数据集经文件集合及 SHA256 检查后复用。
- 未完成的 LeRobot 导出会另建版本重做；恢复粒度不是 Parquet 文件内部的字节续写。

配置、任务标签模式或处理代码变更时，使用新的批次输出目录，防止旧检查结果被错误复用。同一批次使用文件锁，避免两个命令同时修改进度。

## 合并结果与来源追踪

一个通过的源 episode 可以因缺口被切成多个 LeRobot episode；合并时保留所有边界，不会拼接轨迹。每帧额外保存：

| 字段 | 含义 |
|---|---|
| `source_record_index` | 在本次合并数据集中对应的源记录索引 |
| `source_frame_index` | 原始录制的帧索引 |
| `source_timestamp_ns` | 原 episode 内的实际相对纳秒时间 |

`batch_export_receipt.json` 将源索引映射到源内容 ID、manifest、质量决定和各输出 episode；各条录制保留自己的任务文本。

官方 loader 验证覆盖每帧数值、来源索引和纳秒时间，抽查图像，并检查每个 episode 末端的动作补齐，避免 action chunk 跨录制或跨缺口。

```text
job_001/
├── batch_state.json             # 进度、去重、活动记录及导出版本
├── summary.json                 # 分流计数和最新结果
├── records.csv                  # 每条来源、标签、状态、原因
├── qc_queue.json                # 待复核清单
├── base_config.json
├── configs/                     # 每条录制的配置快照
├── cases/                       # 独立清洗及 QC 结果
├── selections/                  # 每次合并所选的通过集合
├── exports/                     # v2.1 / v3.0 的合并数据集
└── *.log                        # 导出和官方读取日志
```

当前提供批量 CLI 和逐条 QC 工作台，尚未提供网页端批量上传或多条 QC 队列导航。模型训练仍需相应的机器人映射及训练配置。

[返回项目首页](../README.md)
