# 人工 QC 协议 v1

QC（Quality Control）是人工质量复核。本项目以 JSON 文件记录处理结果和复核结论，供 CLI 及后续复核界面使用。协议版本为 v1，是项目约定。

当前先执行 `auto_pass / needs_review / rejected` 分流。自动通过直接转换，拒绝直接排除；仅 needs_review 进入人工 QC，其状态为 `pending_review → approved / rejected`。自动规则不会伪装成人工批准，详见[分流说明](cleaning-routing.md)。返工或重采建议写进 note；返工应修改配置后生成新目录、新 manifest，再复核。

处理目录包含：

```text
clean_run_001/
  manifest.json          # 源文件哈希、配置、事件、指标、每段输出哈希
  segment_0000.h5        # 连续候选片段，保留源帧索引
  segment_0001.h5
review_001.json          # 人工决定；放在另一个新文件，不修改 manifest
```

复核人应使用自己的 HDF5/视频回放工具，结合源帧坐标和时间轴，完成以下五项。现在可通过 workflow.py 启动单 episode QC 工作台，查看三路视频、源帧图像、信号曲线和时间审计，并提交人工决定。详见[端到端说明](end-to-end.md)。

| checklist 字段 | 复核内容 |
|---|---|
| `video` | 多路视频可解码，视角正确，无冻结/黑帧/严重模糊，关键操作可见。 |
| `alignment` | state、action、图像的物理时间对齐，抽查快速动作和夹爪事件，不只看帧数。 |
| `events` | 检查全部静止、跳变、抖动、删帧、切段和平滑记录；有效等待/接触未被误删。 |
| `action_semantics` | 单位、关节顺序、左右手、参考系、绝对/相对动作、夹爪方向和数值范围正确。 |
| `task_outcome` | 指令符合实际操作；检查任务成功与候选片段语义。切段后不能把无效恢复/复位片段标成完整成功示范。 |

决定示例：

```json
{
  "schema": "robot-qc-decision/1",
  "manifest_sha256": "实际 manifest 文件的 SHA256",
  "reviewer": "operator-01",
  "decision": "approved",
  "note": "已逐段复核视频、事件和动作含义",
  "checklist": ["video", "alignment", "events", "action_semantics", "task_outcome"],
  "reviewed_at": "由程序生成的 UTC 时间"
}
```

正式转换接受有效自动通过记录，或人工 approved 记录；两者都必须与当前 manifest 和片段哈希匹配；修改配置、任务文本或片段会使旧复核失效。所有报告/决定/输出拒绝覆盖。该机制用于本地流程一致性，不具备登录鉴权、数字签名、多角色审批或防恶意伪造能力。源文件哈希记录的是处理时的原始版本，长期应在只读数据仓库存放并校验。

人工剔除例子，添加到配置 operators 后，重新从原始数据处理：

```json
{"name": "manual_exclude", "ranges": [
  {"start": 120, "stop": 160, "reason": "人工复核：遥操失误并复位"}
]}
```

[返回项目首页](../README.md)
