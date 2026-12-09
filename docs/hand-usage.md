# 左右手分类算子

`hand_usage` 是 v0.5.0 新增的信号规则算子，推断一条示范主要使用哪只机器人手。它不运行视觉模型，也不判断抓取或任务是否成功。

| 标签 | 含义 |
|---|---|
| `left` | 左手主操作 |
| `right` | 右手主操作 |
| `bimanual` | 两侧夹爪都存在明显开合；可能同时操作，也可能先后使用两只手 |
| `unknown` | 静止、证据不足、左右映射未确认，或存在冲突 |

输出是规则推断，不是经过标定的概率。`evidence_strength` 为证据强弱描述，报告同时记录原因、映射来源、各侧活动时长与稳健幅度。

## 3080 上先做轻量分类

```bash
cd /home/so100/robot-data-ops
.venv-runtime/bin/python hand_usage.py --input /home/so100/data/zerith_data --config configs/zerith_h1_139.sample.json --output /home/so100/data/hand_labels_v1
```

输入可为单个 HDF5 或目录。目录扫描跳过隐藏目录、符号链接及 `failed_episodes`，遍历权限错误直接报错。输出必须使用新的目录。每个文件生成独立 JSON，另有 `records.csv` 与 `summary.json`；坏文件单独记录，命令以非零状态退出。此入口不去重、不恢复旧分类结果。

轻量模式读取信号，执行配置中的数值清洗规则，排除过短片段，再分类。为减少磁盘和图像解码负担，它跳过图像检查，不生成候选 HDF5 或 LeRobot 数据。结果明确标记 `signals_only_no_image_qc`、`training_approved=false`，不提供质量批准；来源绑定到路径、大小和修改时间，不包含完整源文件 SHA256。

## 接入清洗、QC 与转换

H1 样本配置已启用此算子，继续运行 `workflow.py` / `batch.py` 即可。

- 单条：候选目录下的 `hand_usage.json` 和 `manifest.json → metrics.hand_usage`。
- 批量：`batch_state.json` 的各条记录、`records.csv` 的 `hand_usage` 列、`summary.json` 的 `hand_usage_counts`。
- QC 页面：展示用手分类及依据；旧 case 没有该项时显示未启用。
- 转换：单条 `qc_export_receipt.json` 和合并数据集 `batch_export_receipt.json` 的来源记录保留分类。它是源录制级标签，不追加到 21 维 state/action，也不写成每帧训练特征。

`unknown` 与质量分流中的 `needs_review` 是不同概念。用手未知不会自动拒绝数据；用手标签也不会让不合格数据获得转换批准。

更新了处理代码和配置后，需使用新的 batch 输出目录。旧结果、人工决定和数据集保持原样，不修改旧 manifest 以追加标签。

## 参数与判定

算子必须放在清洗、裁剪和平滑之后，作为最后一个算子；程序在排除过短片段之后计算标签。必须显式映射两侧的 `arm_columns` 和/或 `gripper_columns`，同一维不能重复归属。索引对应拼接后的 `field`，支持 `action` 或 `state`。

```json
{
  "name": "hand_usage",
  "field": "action",
  "mapping_evidence": "填写 SDK 定义或已核对的单侧动作证据",
  "left": {"arm_columns": [0, 1], "arm_excursion": 0.15, "arm_rate": 0.02, "gripper_columns": [4], "gripper_excursion": 0.1},
  "right": {"arm_columns": [2, 3], "arm_excursion": 0.15, "arm_rate": 0.02, "gripper_columns": [5], "gripper_excursion": 0.1},
  "min_active_s": 0.2,
  "dominance_ratio": 3.0,
  "max_gap_s": 0.1
}
```

以上仅展示参数语法。幅度、变化率沿用配置字段的物理单位；需按机器人校准。幅度取各连续有效片段内 95% 与 5% 分位数之差，不跨坏帧、切段或大于 `max_gap_s` 的时间缺口计算变化。手臂还需达到最小活动时长；离散夹爪开合采用观察时长要求，不要求开关过程持续 0.2 秒。

两侧夹爪均活跃判为双手参与；仅一侧夹爪活跃、另一侧映射的手臂不活跃时判为该侧。另一侧手臂也明显运动时保留 unknown。没有夹爪证据时，单侧手臂活跃可给出中等证据标签；两侧都活跃时仅在活动时长达到支配比例时给出弱证据标签，其余 unknown。

## 当前 H1 的映射与局限

21 维配置中夹爪为第 14、15 维（从 0 开始）。已分别用一条左腕实际抓取和一条右腕实际抓取的画面，交叉核对原始 effector[0] 对应左夹爪、effector[1] 对应右夹爪。此核对限定于当前 SDK 1.3.9 录制布局，尚无大规模标注准确率评估。

机械臂前后各 7 维的左右顺序尚未独立核实，因此默认配置只启用夹爪证据，并在报告中说明。保持闭合的手也可能在拿着物体；不动的夹爪不等于没有参与任务。只开合一侧夹爪时标签证据为 moderate，不能据此排除另一只手的静态支撑。遇到这类任务，应配置已核实的手臂映射并结合视频复核。

本算子不删除、移动或重排轨迹，也不按任务名称猜测左右手。

## 本次验证

本机和 3080 主机的 64 项测试通过，覆盖左右单侧、双侧夹爪先后参与、静止/抖动、左右证据冲突、缺失映射、坏帧/缺口/短片段隔离、轻量 CLI 及批量报告恢复。双侧参与使用合成样本验证，尚未进行真实双手任务准确率评估。

真实信号样本分别输出 left、right、unknown；两条左右手真实录制完成正式预处理，批量报告为 left=1、right=1，QC 状态接口正确携带标签，state/action 仍为 21 维。其中右手样本保持 needs_review，没有因分类结果而绕过人工 QC。

[返回首页](../README.md)
