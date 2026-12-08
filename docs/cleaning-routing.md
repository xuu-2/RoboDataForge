# 清洗、QC 分流与 21 维转换

从 v0.3 开始，默认流程为：先清洗与检查，再按结果分流，最后只转换符合条件的数据。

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
    G --> H[官方 loader 重新读取与验证]
```

“剔除”表示从待转换及训练数据集合中排除，保留原始文件和原因记录。它不执行原文件删除。

## 三种分流

| 分流 | 默认条件 | 后续行为 |
|---|---|---|
| `auto_pass` | 输出完整性、时间网格和来源检查通过，清洗后无待复核事件，剔除比例不超过自动阈值 | 直接转换，无需人工勾选 QC |
| `needs_review` | 存在跳变疑点、抖动/静止待判断、修正幅度过大等事件，或剔除比例超出自动阈值 | 进入人工 QC，复核通过前不转换 |
| `rejected` | 输入或输出不可用、完整性检查失败、没有保留片段、剔除比例超过拒绝阈值，或人工 QC 不通过 | 排除转换，保存原因 |

时间缺口已成功切段、每段均满足配置的 FPS 容差时，属于已处理问题，不会仅因为出现过缺口就强制人工 QC。真正的动作跳变即便已切段，默认仍送人工判断。

默认比例阈值是项目可配置的工程规则：剔除不超过 5% 可自动通过，超过 5% 进入复核，超过 50% 拒绝。它们不是论文或厂商标准，应根据实际任务调整。

```json
"routing": {
  "max_auto_drop_fraction": 0.05,
  "reject_drop_fraction": 0.5,
  "review_operators": ["jump"],
  "review_dispositions": ["review", "skipped_large_correction"],
  "require_independent_sensor_timestamps": false
}
```

当前 H1 文件只有公共帧时间戳。默认保留“严格物理同步未证实”的审计提示，不因此将每条录制都强制送 QC。若项目要求独立传感器时间戳证据，可将最后一项设为 true；缺少证据时就会进入复核。自动通过不表示程序证明了物理同步或任务成功。

## H1 的 21 维特征

本项目当前采用以下顺序，state 和 action 一致：

| 索引区间 `[start, stop)` | 内容 | 维数 | 源字段后缀 |
|---|---|---|---|
| `[0,14)` | 机械臂 | 14 | `arm/position` |
| `[14,16)` | 夹爪 | 2 | `effector/position` |
| `[16,19)` | 腰部 | 3 | `waist/position` |
| `[19,21)` | 头部 | 2 | `head/position` |

state 前缀为 `/observation/state/`，action 前缀为 `/action/`。`base/velocity` 的 2 维明确排除；末端位姿等其他辅助量也不重复拼入这份向量。原始 HDF5 完整保留。

21 维是本机器人当前任务的特征选择，不是 LeRobot 格式的固定要求。切换模型或机器人时仍需核对字段、单位及关节含义。配置见 [zerith_h1_139.sample.json](../configs/zerith_h1_139.sample.json)。

## 决定记录与转换门禁

自动通过写入 `decisions/automatic-pass.json`，采用 `robot-qc-auto/1`：记录规则版本、策略哈希和 manifest 哈希，明确 `human_reviewed=false`、`reviewer=null`。它不会生成五项人工检查已完成的假记录。

人工 QC 使用 `robot-qc-decision/1`，只有待复核数据需要完成检查并记录复核人、说明与结论。不通过后状态为 rejected，不会继续转换。

每次转换前重新核对输入、候选片段、策略和决定记录。修改数据或配置、使用被替代的决定、拒绝后重用旧批准都会被拦截。正式导出回执记录 `approval_mode=automatic` 或 `human`，便于区分来源。

## 运行

```bash
python workflow.py run ./data/episode.hdf5 --config configs/zerith_h1_139.sample.json --case ./runs/episode_001 --executors configs/executors.local.json
```

- 自动通过：转换为两种 LeRobot 格式并由官方 loader 验证，然后启动结果工作台。
- 待复核：只启动 QC 工作台，不提前转换；人工通过后自动转换。
- 剔除：保存拒绝原因并结束，不启动转换。

分步操作：

```bash
python workflow.py prepare ./data/episode.hdf5 --config configs/zerith_h1_139.sample.json --case ./runs/episode_001
python workflow.py convert --case ./runs/episode_001 --executors configs/executors.local.json
python workflow.py serve --case ./runs/episode_001 --executors configs/executors.local.json
```

第二条命令只接受自动通过或人工 QC 通过的数据。人工复核也可使用 `robot_data_ops.py review`；它会同步更新所属工作流的当前决定，随后运行 convert。

## 本次验收

真实样本清洗后保留 301 帧，时间缺口切成 244 + 57 帧，无剩余待复核事件，分流为 auto_pass。两种输出均为正式转换路径，由自动规则放行：

- LeRobot v2.1：301 帧、2 个 episode、state/action 各 21 维，官方读取验证通过。
- LeRobot v3.0：同样为 301 帧、2 个 episode、各 21 维，官方读取验证通过。
- 两种格式均核对全部数值帧、精确来源纳秒时间、18 组 RGB 及动作 chunk 的 episode 边界。
- 50 项测试覆盖三类分流、人工通过/拒绝、源文件变更、转换门禁以及 21 维字段顺序和底盘排除。

[端到端环境与时间审计说明](end-to-end.md) · [返回项目首页](../README.md)
