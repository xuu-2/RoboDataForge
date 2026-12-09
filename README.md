# RoboDataForge

**机器人 HDF5 数据清洗、左右手分类、人工 QC 与 LeRobot 转换工具。**

将机器人采集的 HDF5 录制，经过清洗、左右手分类和质量分流，整理为可供训练工具链读取的 LeRobot 数据集。支持在学校已配好环境的 3080 主机上直接运行，也提供其他 Linux 服务器的部署说明。可按批次加工、查看异常并保留来源记录。

当前版本：**v0.5.0 Alpha**。已在 Linux / RTX 3080 Ti 上完成真实零次方数据联调；核心处理在 Windows 全新环境也通过测试。本文主要介绍 **Linux 服务器上的操作**。3080 Ti 是当前验证平台，不是硬件型号限制：核心清洗、分类使用 CPU；其他服务器仍需准备软件依赖、内存、磁盘与合适的数据配置。程序不会自动连接机器人或拉取录制文件。

## 先选择适合自己的入口

| 你使用的机器 | 从哪里开始 |
|---|---|
| 学校已配好环境的 3080 | [直接运行](#configured-3080)：确认项目位置、选自己的输入和输出目录，然后运行命令 |
| 其他服务器，或一台尚未配环境的新机器 | [安装与配置](#other-servers)：准备 Python、依赖、LeRobot 和执行配置，再回到运行流程 |

> 仓库不含学校现场录制、机器密码、QC token、本地执行配置或 Python 环境。其他用户使用自己的数据即可，数据布局不同需调整配置。校内服务器地址、账号和访问权限请向维护同学确认，不在公开文档中提供。

## 能做什么

| 功能 | 当前行为 |
|---|---|
| 批量发现 | 递归查找 `.hdf5` / `.h5`，逐条处理，按内容 SHA256 去重 |
| 数据清洗 | 检查无效数值、坏 JPEG、时间缺口、跳变、静止、抖动；按配置排除坏帧或切段 |
| 轨迹保护 | 保留有效静止；平滑为可选操作，保护夹爪事件，不跨故障边界处理 |
| 左右手分类 | 输出 `left`、`right`、`bimanual`、`unknown` 及判断依据 |
| 质量分流 | 自动通过、待人工 QC、拒绝三条路径 |
| 人工 QC | 逐条查看三视角、源帧、信号曲线、异常和时间审计，记录复核决定 |
| 格式转换 | 使用固定版本的官方 writer 生成 LeRobot v2.1 / v3.0，再用官方 loader 校验 |
| 结果追踪 | 保留源帧、原始相对时间、配置、哈希和处理记录；原始录制保留 |

```mermaid
flowchart TD
    A[已采集的 HDF5] --> B[清洗与时间检查]
    B --> C[左右手分类]
    C --> D[质量分流]
    D -->|自动通过| E[通过集合]
    D -->|待复核| F[人工 QC]
    D -->|拒绝| G[记录原因并排除转换]
    F -->|通过| E
    F -->|不通过| G
    E --> H[整批处理完毕后合并转换]
    H --> I[官方 LeRobot loader 验证]
```

**用手标签和质量状态分别记录。** 一条右手录制仍然可能需要 QC；`unknown` 表示用手证据不足，不等于数据质量不合格。分类不会替代人工批准。

## 支持的数据与 21 维含义

当前提供的 H1 配置适配已核对的 **零次方 SDK 1.3.9 / 硬件 1.2.6 录制布局**。机械臂、夹爪、腰部、头部按以下顺序拼接，state/action 各 21 维：

| 分量 | 维数 | 索引（从 0 开始） |
|---|---:|---|
| 机械臂 | 14 | 0–13 |
| 夹爪 | 2 | 14–15 |
| 腰部 | 3 | 16–18 |
| 头部 | 2 | 19–20 |

底盘不进入本次训练特征；深度及其他辅助记录仍保存在原始文件中。21 维是当前机器人的特征选择，其他机器人需要自己的配置。

H1 配置读取 `/timestamp/t` 毫秒时间戳，以及 action、observation/state 下的 arm、effector、waist、head position；彩色图像为三路 JPEG：`cam_high`、`cam_left_wrist`、`cam_right_wrist`。它要求图像、状态和动作已按源帧对应。公共时间轴和相同帧数不能证明物理采样严格同步。

完整字段见 [H1 配置](configs/zerith_h1_139.sample.json)。不同设备、SDK 或字段布局，先用 `inspect` 检查，再调整映射、单位、动作语义和阈值，避免直接套用配置。

<a id="configured-3080"></a>

## 快速运行：已配好环境的 3080

本节面向使用学校已部署 3080 的同学。其他服务器安装完成后，也可按同样流程运行。

示例假设项目在 `~/robot-data-ops`，且已有 `.venv-runtime`、两套 `.vendor` 源码和根目录的 `executors.local.json`。`~` 是当前登录账号的主目录；如果你使用独立账号或共享安装目录，请向维护同学确认实际项目位置，替换后面的 `cd` 路径。不同账号不会自动拥有相同的环境或数据目录。

**处理命令在服务器的 Linux 终端执行。** 可以在服务器桌面打开终端，也可在自己电脑的终端先通过 SSH 登录：

```bash
ssh 用户名@服务器IP
```

将用户名和 IP 替换为实际信息，登录成功后再执行下面的 Linux 命令。不要把服务器路径当成自己 Windows 电脑上的路径。

### 1. 进入项目，检查环境和磁盘

```bash
cd "$HOME/robot-data-ops"
PY="$PWD/.venv-runtime/bin/python"
CONFIG="$PWD/configs/zerith_h1_139.sample.json"
EXEC="$PWD/executors.local.json"

"$PY" --version
"$PY" batch.py --help
df -h "$HOME/data"
```

若 `cd` 或 Python 路径不存在，说明当前账号或项目位置不同，先换成实际路径。若环境未安装，按后文安装，不要只创建一个同名空目录。

候选 HDF5 会保存解码后的 RGB 图像，双格式导出也会产生新文件，输出大小取决于录制内容。**先用 1–2 条录制试跑，再评估整批所需空间**；原始数据 100 GB 不代表 100 GB 空闲空间足够加工。

### 2. 先做左右手分类（可选，输出较小）

若想先了解原始数据的用手分布，运行：

```bash
RAW="$HOME/data/zerith_data"
LABELS="$HOME/data/hand_labels_v1"

"$PY" hand_usage.py --input "$RAW" --config "$CONFIG" --output "$LABELS"
cat "$LABELS/summary.json"
```

输出包含 `records.csv`、各条 `record_*.json` 和汇总 `summary.json`。目录必须是新的；第二次独立分类可改成 `hand_labels_v2`。

| 标签 | 含义 |
|---|---|
| `left` | 左手主操作 |
| `right` | 右手主操作 |
| `bimanual` | 两侧夹爪都有明显开合，可能同时或先后参与 |
| `unknown` | 静止、映射未确认、信号不足或证据冲突 |

这是**轻量信号分类**：不做图像 QC，不生成候选轨迹或 LeRobot 数据，也不产生训练批准。坏文件会写入汇总错误列表；有错误时命令返回非零状态，已完成的分类报告仍保留。它不执行内容去重或旧任务恢复。

目前 H1 分类依据夹爪第 14、15 维，左右关系已用左右腕抓取画面分别核对。机械臂 14 维的左右索引尚未独立标定，默认未用于分类。保持闭合的手仍可能在支撑物体，因此用手标签属于规则推断；详见[分类规则、参数和局限](docs/hand-usage.md)。

### 3. 准备一批录制

输入目录可以有多层子目录，程序递归发现录制，例如：

```text
~/data/batch_inputs/batch_001/
├── task_a/
│   └── episode_001/
│       ├── episode.hdf5
│       ├── episode_meta.json
│       └── videos/rs/...
└── task_b/
    └── episode_002/
        ├── episode.hdf5
        └── videos/rs/...
```

把要处理的少量录制放入该目录，保留 HDF5 和配套文件的相对位置。只有 HDF5 也可处理其中的图像，配套 MP4 时间审计会显示不可用。不要把采集过程中仍在写入的文件当成完整录制。

```bash
INPUT="$HOME/data/batch_inputs/batch_001"
BATCH="$HOME/data/batches/batch_001"
```

**校内已部署的验证主机**还可用已经准备好的两条真实录制目录试跑：

```bash
INPUT="$HOME/data/hand_usage_validation_v050/input"
```

这个目录只存在于已部署的验证主机及相应账号下，不随 GitHub 仓库提供。其他服务器上的用户按前面的目录结构放入自己的数据，不需要下载学校的录制。输入和输出分开，输出不能位于输入目录内部。

多人共用服务器或账号时，请使用自己的输出目录名称，例如 `姓名缩写_日期_batch_001`，避免多个同学操作同一个批次。输入目录应是自己有权限读取的数据，输出目录应可写。

### 4. 运行整批流程

```bash
"$PY" batch.py run --input "$INPUT" --config "$CONFIG" --output "$BATCH" --executors "$EXEC"
```

这条命令会清洗、生成用手标签、进行质量分流，然后在允许转换时运行两种格式的导出。首次处理大量数据可能较慢；命令前台运行，请保留终端。如果中断，可用相同命令恢复已完成的清洗进度。

想先清洗、查看报告，再决定什么时候转换，可用下面的命令代替上面的 `run`：

```bash
"$PY" batch.py process --input "$INPUT" --config "$CONFIG" --output "$BATCH"
```

`process` 不需要 LeRobot 导出环境。它仍会写候选 HDF5 和图像，因此也需要足够磁盘空间。

### 5. 看结果，不用靠猜是否成功

```bash
cat "$BATCH/summary.json"
cat "$BATCH/qc_queue.json"
```

也可以用文本编辑器或表格工具打开 `records.csv`。

| 位置或状态 | 怎么看 |
|---|---|
| `counts.auto_pass` | 自动通过的录制数量 |
| `counts.needs_review` | 等待人工 QC 的数量 |
| `counts.rejected` | 被排除的数量，原因在各条记录中 |
| `hand_usage_counts` | 左手、右手、双手参与、未知或未分类的数量 |
| `status: complete` | 本批次转换及官方读取校验完成 |
| `status: cleaning_complete` | 清洗完成，尚未代表已经转换 |
| `status: awaiting_qc_or_retry` / `awaiting_qc` | 有待复核或待重试项，按清单处理 |
| `qc_queue.json` 为 `[]` | 当前记录的队列为空；同时检查错误、暂缓和批次状态 |

已准备的两条验证录制此前得到一条自动通过、一条待 QC，同时分别带 left / right 标签。**等待 QC 时暂停整批转换属于预期行为。**

### 6. 打开待复核数据的 QC 页面

以下命令打开队列中的第一条记录，在 **运行处理程序的服务器本机浏览器**使用。先确认第 1、3 步的变量仍在当前终端中；新开终端需重新设置。

```bash
"$PY" - "$BATCH" "$EXEC" <<'PY'
import json
import sys
from pathlib import Path
import workflow

batch = Path(sys.argv[1])
queue = json.loads((batch / "qc_queue.json").read_text())
if not queue:
    raise SystemExit("当前队列没有待复核项，请检查 summary.json")
case = queue[0]["case"]
app = workflow.Workbench(case, sys.argv[2])
print("当前复核记录：", queue[0]["id"], flush=True)
print("在服务器本机浏览器打开：", flush=True)
print("http://127.0.0.1:7892/?token=" + app.token, flush=True)
workflow.serve(case, sys.argv[2], "127.0.0.1", 7892)
PY
```

终端会打印完整访问链接，复制到该服务器的浏览器即可。访问 token 只留在自己机器上，不要放进截图、公开 issue 或共享文档。

服务器没有桌面，或你正在自己的电脑上远程操作时，可在自己电脑另开终端建立 SSH 转发：

```bash
ssh -L 7892:127.0.0.1:7892 用户名@服务器IP
```

把用户名和 IP 换成自己的。保留连接，再用该电脑浏览器打开刚才打印的 `127.0.0.1:7892` 链接。端口被占用时需同时调整服务端口、转发端口和链接。

页面上检查视频、时间关系、异常切段、动作语义、任务结果，填写复核人及说明，再提交通过或拒绝。**实际完成检查后才勾选通过项目。** 用手标签可以辅助查看，不能替代这些检查。

此页面一次打开一条录制；批次中的人工通过只加入通过集合，不立即单独导出。处理完当前记录，按 `Ctrl+C` 停止页面服务，继续下一步。

### 7. 刷新队列，复核完再转换

```bash
"$PY" batch.py convert --batch "$BATCH" --executors "$EXEC"
cat "$BATCH/summary.json"
cat "$BATCH/qc_queue.json"
```

`convert` 会刷新各条人工决定。若仍有待复核项，它会更新队列并暂停转换；返回第 6 步查看下一条。等整批 QC 和待重试项处理完毕，它会将通过的数据合并导出，拒绝数据排除。

如确实希望先转换已通过子集，可显式添加 `--accepted-only`。这会标为子集结果；后续通过集合变化时会生成新版本，详见[批量处理](docs/batch.md)。

### 8. 找到输出数据

```text
batch_001/
├── summary.json              # 总体状态、质量与用手计数
├── records.csv               # 每条录制的来源、标签、质量状态及原因
├── qc_queue.json              # 待人工复核清单
├── batch_state.json           # 处理进度、去重与恢复信息
├── cases/                     # 各条录制的清洗、分类、审计和质量决定
├── selections/                # 每次转换选择的通过集合
├── exports/
│   ├── openpi-v21-.../         # LeRobot v2.1
│   └── lingbot-v30-.../        # LeRobot v3.0
└── *.log                      # 转换过程日志
```

各 case 的 `candidates/hand_usage.json` 保存用手判断依据。合并数据集的 `batch_export_receipt.json` 也保留来源记录的分类；标签是录制级元数据，不追加到 21 维 state/action。

每个正式输出应有状态为 `passed` 的 `loader_verification.json`。转换完成之后，模型训练还需要机器人字段映射、相机名称、动作约定、训练配置与归一化统计。本工具不会启动训练或上传数据集。

<a id="other-servers"></a>

## 首次安装：其他服务器

**本节适用于其他 Linux 服务器或尚未部署环境的新机器，不要求是 3080。学校已配好环境的 3080 请使用前面的运行入口，并保留现成配置。** 核心清洗依赖较少，完整导出还需要 PyTorch、datasets 和对应 LeRobot 版本。

已验证的完整导出平台为 Linux、Python 3.10.16、PyTorch 2.6.0 / torchvision 0.21.0 等，版本记录见[端到端说明](docs/end-to-end.md)。下面的独立导出环境安装步骤是参考路径，尚未完成全新机器从安装到双格式导出的验收；其他服务器上的完整导出兼容性需按实际安装结果验证，不能只凭 GPU 型号判断环境是否就绪。

### 1. 下载项目，安装核心依赖

先准备 Python 3.10。已使用 Conda 的用户可建立一个独立 Python 环境：

```bash
conda create -n robodataforge python=3.10 -y
conda activate robodataforge
```

有可用 Python 3.10 时可跳过 Conda。随后执行：

```bash
git clone https://github.com/xuu-2/RoboDataForge.git "$HOME/robot-data-ops"
cd "$HOME/robot-data-ops"

python -m venv .venv-runtime
.venv-runtime/bin/python -m pip install -r requirements.txt
.venv-runtime/bin/python -m unittest -q test_robot_data_ops.py test_workflow.py test_time_alignment.py test_batch.py test_hand_usage.py
```

预期测试结果为 `Ran 64 tests` 和 `OK`。核心依赖为 NumPy、SciPy、h5py、Pillow。未克隆真实录制属于正常情况，测试使用临时合成数据。

如需审计配套 MP4 的时间轴，系统还需安装 `ffprobe`（通常由 FFmpeg 提供），用 `ffprobe -version` 检查。缺少该工具时视频审计显示不可用，不能当成已经核对通过。

### 2. 准备两套官方 LeRobot 源码与环境

```bash
.venv-runtime/bin/python scripts/setup_lerobot_sources.py
```

脚本将固定源码放到 `.vendor`，不会替你安装其全部 Python 依赖。当前采用：

| Profile | 数据版本 | 固定源码 |
|---|---|---|
| `openpi-v21` | v2.1 | 提交 `0cf864870cf29f4738d3ade893e6fd13fbd7cdb5` |
| `lingbot-v30` | v3.0 | LeRobot `v0.4.2` |

用独立环境准备依赖的参考命令：

```bash
python -m venv .venv-v21
.venv-v21/bin/python -m pip install -r requirements.txt
.venv-v21/bin/python -m pip install "lerobot @ git+https://github.com/huggingface/lerobot.git@0cf864870cf29f4738d3ade893e6fd13fbd7cdb5"

python -m venv .venv-v30
.venv-v30/bin/python -m pip install -r requirements.txt
.venv-v30/bin/python -m pip install "lerobot==0.4.2"
```

这一步会下载较大的依赖。依赖解析、网络或构建失败时，保留完整错误信息，解决后再进入转换，不要忽略错误继续运行。配置好的已有环境也可使用，需能导入对应官方 writer。

创建根目录 `executors.local.json`，告诉工具每种格式使用哪个 Python 和源码目录：

```bash
.venv-runtime/bin/python - <<'PY'
import json
from pathlib import Path

root = Path.cwd()
config = {
    "openpi-v21": {
        "python": str(root / ".venv-v21/bin/python"),
        "pythonpath": str(root / ".vendor/lerobot_v21"),
    },
    "lingbot-v30": {
        "python": str(root / ".venv-v30/bin/python"),
        "pythonpath": str(root / ".vendor/lerobot_v30/src"),
    },
}
with (root / "executors.local.json").open("x") as f:
    json.dump(config, f, indent=2)
print("执行环境配置已创建")
PY
```

若提示文件已存在，先检查已有配置，不要直接覆盖。这个文件含本机绝对路径，不随仓库分发；示例见 [executors.example.json](configs/executors.example.json)，其相对路径以配置文件所在目录为基准。

整体批处理目前固定运行两个 profile，因此两套环境都要准备。若只想先清洗或分类，可以直接使用前面的 `process` / `hand_usage.py`，暂不执行转换。

### 3. 检查自己的数据

```bash
.venv-runtime/bin/python robot_data_ops.py inspect /你的录制目录/episode.hdf5
```

将路径换成真实文件位置。检查是否符合 H1 配置；其他布局以 [example.json](example.json) 为语法参考建立自己的配置。`mapping.task` 是单条流程使用的任务文本，不应保留错误的示例名称。批量流程默认从各 HDF5 的 `instruction`、`language_instruction` 或 `task_name` 属性读取标签；没有标签的录制会被记录为不合格，原文件保留。

完成后回到前面的快速运行步骤，使用自己的输入目录，从少量录制开始。

## 中断恢复、换批次和参数调整

- 相同输入目录、配置和代码，重复同一条 `batch.py run` / `process` 命令，可复用完整且来源未变的结果和 QC 决定。
- 仍在写入、刚修改或处理时变化的文件会暂缓；录制完成后再运行相同命令检查。
- 不完整的清洗会建立新的 attempt；未完成的 LeRobot 导出会创建新目录重做，并非 Parquet 内部字节续写。
- 修改阈值、左右手映射、数据字段或升级处理代码后，使用新的输出目录，例如 `batch_002`。不要手改旧 manifest 或把旧人工决定套到新结果。
- 配置需要记录实际单位和动作语义。保存有效静止，跳变处切段；夹爪开关不应按连续关节滤波。

## 常见问题

| 情况 | 处理方式 |
|---|---|
| `No such file or directory` | 检查 `cd` 目录、`PY`、输入路径；新终端需重新定义变量 |
| 输出目录已存在 | 轻量分类用新目录；批处理同配置可恢复，配置或代码变化用新批次目录 |
| `ModuleNotFoundError` | 确认使用的是哪个 Python；核心环境和导出环境需要分别有各自依赖 |
| `Batch configuration/tool version differs` | 使用新输出目录，不覆盖旧处理记录 |
| 页面显示 Unauthorized | 使用终端打印的带 token 完整链接，核对端口与 SSH 转发 |
| QC 页面退出后还有待复核 | 运行一次 `convert` 刷新队列，再打开下一条 |
| `conversion_failed` | 查看批次目录下对应 profile 的 `.log`，检查依赖、磁盘、FPS 和执行路径 |
| 程序无输出、正在处理 | JPEG 解码、写候选图像和官方读取都需要时间；查看进程及磁盘活动 |
| 想按左右手取数据 | 先查看 `records.csv` 标签和依据；当前没有按手别自动拆分导出目录的命令 |

## 验证范围与当前限制

- 64 项测试通过，覆盖清洗、时间、质量门禁、批量恢复和用手分类；核心环境在全新 Windows / Python 3.13 上安装测试通过。
- 早期双格式联调：两条真实录制共 696 帧、5 个切段，两种官方 loader 的数值、时间、图像抽查与动作补齐检查通过。
- v0.5.0 用手分类：真实左手、右手、未知样本核对通过；两条左右手录制经过正式预处理，分类正确进入批量报告与 QC 状态接口。右手样本仍保持待复核，没有绕过门禁。
- 双手参与规则已用合成数据验证，尚无真实双手任务的大规模准确率评估。信号开合不能单独证明实际抓取、静态支撑或任务成功。
- 阈值仍为实验配置；不支持任意 HDF5 自动适配，也不自动修复传感器时钟或控制延迟。
- 批量清洗扫描尚未显式捕获子目录权限错误，需保证输入完整可读，并核对预期录制数；单独用手分类入口会对目录遍历错误报错。
- 当前提供 CLI 批处理和逐条 QC 页面；网页批量上传、队列导航、在线 SDK 管理、多用户账号体系尚未提供。
- 图像输出暂用图片存储，不编码 MP4；不处理深度 zlib 流、不执行学习式示范评分或自动任务语义检查。
- 尚未验收模型训练与上机效果。完整导出环境的全新机器安装仍需进一步验证。

## 进一步阅读

| 文档 | 内容 |
|---|---|
| [左右手分类](docs/hand-usage.md) | 算法、映射、阈值、轻量模式与证据边界 |
| [批量处理](docs/batch.md) | 去重、恢复、质量队列和结果追踪 |
| [清洗分流与 21 维特征](docs/cleaning-routing.md) | 自动通过 / 待 QC / 拒绝规则 |
| [算子参考](docs/operators.md) | 参数、顺序与扩展接口 |
| [QC 协议](docs/qc-protocol.md) | 复核项目、决定及返工 |
| [端到端验证](docs/end-to-end.md) | 固定环境与时间对齐实测 |
| [训练格式适配](docs/training-formats.md) | OpenPI / LingBot profile 的适配边界 |
| [论文与方法](docs/research.md) | 当前规则与后续数据筛选方向 |

欢迎通过 issue 提供脱敏的字段结构、完整错误和复现步骤。共享样本前移除现场凭据和个人信息。
