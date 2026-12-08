# Robot Data Ops

**面向机器人示范数据的 HDF5 清洗、人工 QC 与 LeRobot 格式转换工具。**

组合清洗算子定位静止、抖动、跳变和无效数值，生成可追溯的候选轨迹片段，记录人工复核结论，再通过官方 LeRobot writer 导出数据。

适用于机器人遥操作示范的数据准备，以及 π0 / π0.5、LingBot-VLA 等模型训练前的数据处理。

> **项目状态：早期原型。** 当前提供 Python 库与 CLI，50 项测试已通过；零次方 SDK 1.3.9 / 硬件 1.2.6 的真实样本已完成清洗、时间审计、QC 工作台及 LeRobot v2.1 / v3.0 写入与官方重载联调。清洗后自动通过、待复核、剔除三路分流已实现，当前采用不含底盘的 21 维特征；模型训练尚未验证，在线设备管理仍在规划。

当前源码包为 **v0.4.0 Alpha**。从零安装导出环境、任务标签及批量目录权限等已知问题见[发布说明](docs/release-notes-v0.4.0-alpha.md)；上传仓库的命令见[发布指南](PUBLISHING.md)。

## 工作流程

```mermaid
flowchart LR
    A[原始 HDF5] --> B[清洗与检查]
    B -->|正常或问题已处理| C[自动通过]
    B -->|仍有疑点| D[人工 QC]
    B -->|不可用| E[剔除]
    D -->|通过| F[QC 通过]
    D -->|不通过| E
    C --> G[21 维 LeRobot 转换]
    F --> G
    G --> H[官方 loader 验证]
```

源文件保持不变。每次处理创建新目录，记录输入哈希、完整配置、异常区间和输出片段；人工批准绑定到具体处理版本。

## 功能

| 能力 | 说明 | 状态 |
|---|---|---|
| HDF5 检查 | 列出 dataset 路径、形状和数据类型 | 已实现 |
| 信号质量检查 | 无效数值、时间缺口、范围越界、跳变、静止与抖动检测 | 已实现 |
| JPEG 图像接入 | 逐帧解码、尺寸与编码检查、坏图排除并切段 | 已实现 |
| 轨迹处理 | 异常切段、可选首尾裁剪、指定连续动作维度平滑 | 已实现 |
| 人工返工 | 按原始帧区间剔除，保留原因与来源索引 | 已实现 |
| 清洗分流与 QC | 自动通过直转，疑点进入 QC，不通过排除；哈希校验与门禁 | 已实现 |
| 目录批处理 | 递归扫描、去重、断点恢复、QC 清单、多任务合并 | 已实现 |
| LeRobot 导出 | v2.1 / v3.0 官方 writer 与 loader、逐帧及边界检查 | 真实样本联调通过 |
| QC 工作台 | 三视角视频、逐帧对照、信号曲线、人工决定与自动导出 | 单 episode 已实现 |
| 零次方接入 | 已完成录制的索引、原始文件读取与字段适配 | 设计中 |
| 高级数据筛选 | DemInf / DataMIL 等数据集级筛选方法 | 后续方向 |

## 处理原则

- **保留有效静止。** 夹持、接触和等待都可能表现为静止。默认先标记疑点；只有显式启用才裁剪首尾，中间静止交由人工判断。
- **在异常处切段。** 删除坏帧或发现时间缺口后保留边界，避免把两段轨迹直接拼成新的动作跳变。
- **有选择地平滑。** 仅对明确指定的连续动作维度操作，保护事件邻域；夹爪开关和离散事件需要独立处理。
- **处理结果可追溯。** 候选片段保留原始帧索引，报告记录配置、异常原因、输入与输出 SHA256。
- **先分流，再转换。** 自动通过直接转换，待复核只在 QC 通过后转换，拒绝数据排除。数据或配置变化会使旧通过记录失效。

## 快速开始

### 1. 安装

使用 Python 3.10 或以上版本。在仓库目录创建虚拟环境：

```bash
python -m venv .venv
```

激活环境：

```bash
# Linux / macOS
source .venv/bin/activate
```

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

安装核心依赖：

```bash
python -m pip install -r requirements.txt
```

核心处理依赖 NumPy、SciPy、h5py 和 Pillow。导出 LeRobot 时，需要另外准备与目标训练代码匹配的版本环境，见[训练格式与模型适配](docs/training-formats.md)。

### 2. 检查数据结构

```bash
python robot_data_ops.py inspect ./data/episode_001.hdf5
```

根据实际输出修改 [example.json](example.json)：填写时间戳、状态、动作、相机路径，以及动作语义、任务文本、维度名称和阈值。

**示例配置不是零次方的预设。** 其中三维信号与阈值用于展示配置语法，必须根据实际机器人数据调整。

零次方已核对样本可参考 [SDK 1.3.9 样本配置](configs/zerith_h1_139.sample.json)：显式拼接机械臂 14、夹爪 2、腰部 3、头部 2，共 21 维，排除底盘，解码三路 JPEG，并使用实际时间戳进行局部多项式趋势拟合。该配置的检测阈值仍为实验值，不能视为所有 H1 数据的标定参数。

### 3. 运行清洗

```bash
python robot_data_ops.py process ./data/episode_001.hdf5 --config example.json --output ./runs/episode_001_v1
```

首次处理建议保留 `trim_edges: false`，先查看检测结果，再决定裁剪或平滑策略。

输出示例：

```text
runs/episode_001_v1/
├── manifest.json          # 输入哈希、配置、异常事件、指标与片段清单
├── segment_0000.h5        # 连续候选片段，包含源帧索引
└── segment_0001.h5
```

### 4. 按清洗结果分流

推荐使用 workflow.py 运行整条流程：正常样本自动通过，疑点样本进入 QC，不通过的排除。只有待复核样本需要检查视频、时间对齐、异常、动作含义和任务结果，可通过 QC 工作台回放并提交决定。下列 CLI 供人工复核使用。

**实际完成五项检查后**，记录批准：

```bash
python robot_data_ops.py review ./runs/episode_001_v1/manifest.json --output ./runs/episode_001_v1.review.json --reviewer operator-01 --decision approved --note "已完成视频、同步、事件、动作语义与任务结果检查" --checklist video alignment events action_semantics task_outcome
```

不通过使用 `rejected`，直接排除转换。需要重新加工时将剔除区间写入配置，从原文件生成新的 case。字段定义和示例见[人工 QC 协议](docs/qc-protocol.md)。

### 5. 导出训练数据

在匹配的 LeRobot 环境中，选择一个导出目标：

```bash
# OpenPI 锁定依赖对应的 LeRobot v2.1
python robot_data_ops.py export ./runs/episode_001_v1/manifest.json --decision-file ./runs/episode_001_v1.review.json --output ./exports/episode_001_v21 --repo-id local/my_robot --profile openpi-v21
```

```bash
# LingBot-VLA 对应的 LeRobot v3.0
python robot_data_ops.py export ./runs/episode_001_v1/manifest.json --decision-file ./runs/episode_001_v1.review.json --output ./exports/episode_001_v30 --repo-id local/my_robot --profile lingbot-v30
```

导出会检查 QC 结论、文件哈希和目标 FPS 时间网格。全部写入完成后生成 `qc_export_receipt.json`。当前使用图像存储，不编码 MP4；不会自动上传数据或启动训练。

**格式转换之后仍需配置模型侧的机器人字段映射、相机名称、动作约定和归一化统计。** LeRobot 是工具链与数据格式，π0 和 LingBot 是模型，具体兼容性取决于所用训练代码版本。

## 运行整条链路

已提供 `workflow.py run`，串联预处理、时间审计、三路分流及转换。自动通过直接输出；待复核进入页面，QC 通过后输出；拒绝数据不转换。两种格式均由官方 loader 读回验证。完整环境、命令及结果结构见[端到端使用说明](docs/end-to-end.md)。

## 批量处理

将多条已完成的录制放入输入目录，即可递归清洗、分流并合并转换：

```bash
python batch.py run --input ./data/raw --config configs/zerith_h1_139.sample.json --output ./batches/job_001 --executors configs/executors.local.json
```

正常数据自动通过，疑点进入 QC，拒绝数据排除；默认等整批 QC 完成后再转换。重复运行同一命令可恢复进度，内容相同的文件按 SHA256 去重。每条录制从自身 HDF5 属性读取任务标签，合并时保留录制与切段边界、源帧索引和时间。输入目录与输出目录必须分开。已用两条不同任务的真实录制验证：696 帧合并为 5 个 episode，两种格式均通过官方 loader 检查。环境配置、QC 操作、恢复范围与输出说明见[批量处理指南](docs/batch.md)。

## 算子一览

| 算子 | 用途 | 默认处理 |
|---|---|---|
| `finite` | NaN、Inf 和 float32 无法表示的数值 | 排除坏帧并分段 |
| `image_valid` | JPEG 编码、图像尺寸与可解码性 | 排除坏图所在帧并分段 |
| `time_gap` | 相邻时间戳之间的缺口 | 在缺口处切段 |
| `time_grid` | 相对目标 FPS 的累计时间偏差 | 超过容差前切段，保留原始帧与时间 |
| `limits` | 状态或动作超出配置范围 | 排除越界帧并分段 |
| `jump` | 状态或动作逐维变化率异常 | 在异常边上切段 |
| `idle` | 状态和动作指令变化都很小 | 标记复核，可选首尾裁剪 |
| `jitter` | 动作或状态相对局部趋势的高频残差 | 标记复核并输出残差指标 |
| `smooth` | 指定连续动作维度的离线平滑 | 可选修正，限制最大修改量 |
| `manual_exclude` | 人工指定源帧区间与剔除原因 | 排除指定区间并分段 |

算子按配置顺序执行，`finite` 必须第一步运行，`smooth` 必须位于检测和排除之后。完整参数、输入契约及扩展方式见[算子参考](docs/operators.md)。

## Web 工作台与零次方接入

建议提供“数据源 → 数据列表 → 数据加工 → 人工 QC → 导出”工作台。浏览器通过后端访问数据；后端适配零次方 SDK、文件服务或已挂载的数据目录，并将长时间处理交给独立 worker。

优先接入已完成的录制：选择 episode、读取原始 HDF5、核对字段后运行算子。机器人本机部署可使用授权的本地数据目录；独立处理机部署可按需获取文件。SDK 版本、文件发现方式和 HDF5 字段需结合实际设备确认。

当前首个目标设备的接入基线为 **软件 / SDK 1.3.9、硬件 1.2.6**。该版本信息用于限定适配范围，尚不代表真机兼容性验收通过。接口核对与待验证项见[零次方 H1 接入基线](docs/zerith-h1-139.md)。

页面布局、任务状态、建议 API、部署方式和分阶段验收标准见 [Web 工作台与零次方接入设计](docs/web-workbench.md)。当前已实现单 episode 的 QC 页面与导出联动；目录批量加工已提供 CLI；网页数据源列表、批量操作页面及在线设备适配仍待实现。

## 文档

- [清洗分流与 21 维特征](docs/cleaning-routing.md)
- [批量处理、QC 与恢复](docs/batch.md)
- [端到端使用与时间对齐结论](docs/end-to-end.md)
- [算子参考与输入契约](docs/operators.md)
- [人工 QC 协议](docs/qc-protocol.md)
- [训练数据格式与模型适配](docs/training-formats.md)
- [论文与方法依据](docs/research.md)
- [Web 工作台与零次方接入设计](docs/web-workbench.md)
- [零次方 H1：SDK 1.3.9 / 硬件 1.2.6 接入基线](docs/zerith-h1-139.md)

## 开发与验证

```bash
python -m unittest -v test_robot_data_ops.py test_workflow.py test_time_alignment.py test_batch.py
```

50 项测试覆盖合成 HDF5 的无效帧、缺口、跳变、静止保护、抖动、平滑、人工剔除、时间精度、输入约束、源文件不变、QC 失效，以及 JPEG 坏帧、多字段顺序、夹爪事件保护、不均匀采样拟合和时间网格切段。批处理测试覆盖多任务、去重、损坏输入隔离、QC 门禁、来源变化、中断恢复和导出完整性检查。

真实样本验证说明见[零次方样本预处理验证](docs/real-sample-validation.md)。处理结果可用 `python scripts/validate_sample.py <manifest.json>` 核对源文件哈希、帧索引、信号值、图像样本和未复核导出门禁；每次验证使用新结果目录。

真实数据验收应补充字段核对、阈值校准、误删与漏检评估、官方 LeRobot 重新加载，以及模型训练验证。训练/验证应按源 episode 或采集 session 分组，同一录制的切段应留在同一组；归一化统计仅从训练集计算。

## 当前限制

- 单条清洗以一个源 episode 为单位；批量入口可汇总多个 episode。state、action 和相机流必须已经完成时间对齐。
- 相机输入支持 `uint8 RGB` 数组和显式声明的 JPEG 帧序列；暂不支持外部视频文件或深度 zlib 流的处理输出。
- 尚未实现异步对齐、重采样、旋转几何处理、自动视觉质量和任务语义检查。
- QC 使用本地 JSON 协议，尚无账号体系、多角色审批或数字签名。
- 双格式导出提供官方重载验证；QC 仅对待复核数据执行，实际训练效果仍待验证。当前 QC 页面面向单 episode，在线数据源管理和批量工作台尚未实现。
- 公共帧时间戳只能证明帧级对应；严格物理同步需要各传感器独立采样时间与时钟域信息。

## 贡献

欢迎提交问题和改进，优先关注真实 HDF5 布局适配、脱敏测试样本、时间同步、导出兼容性和 QC 体验。报告问题时请提供运行版本、字段结构、动作含义和可复现步骤；示例数据应移除现场凭据与个人信息。
