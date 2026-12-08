# 从零次方 HDF5 到 QC 与 LeRobot

当前已实现以下链路，并在 SDK 1.3.9 / 硬件 1.2.6 的一条真实录制上完成技术联调：

```mermaid
flowchart LR
    A[原始 HDF5] --> B[清洗与时间检查]
    B -->|正常或问题已处理| C[自动通过]
    B -->|仍有疑点| D[人工 QC]
    B -->|不可用| E[剔除]
    D -->|通过| F[QC 通过]
    D -->|不通过| E
    C --> G[21 维 LeRobot 转换]
    F --> G
    G --> H[官方 loader 重载验证]
```

## 已验证结果

| 检查 | 本次实测 |
|---|---|
| 真实录制 | 301 帧，三路相机，state/action 各 21 维（机械臂14、夹爪2、腰部3、头部2，排除底盘） |
| 清洗输出 | 244 + 57 帧，未删除有效源帧，原文件 SHA256 不变 |
| 技术 QC | 输入/输出完整性、维度、来源索引、时间网格检查通过 |
| OpenPI profile | 固定 LeRobot 提交 `0cf864870cf29f4738d3ade893e6fd13fbd7cdb5`，v2.1 写入与官方 loader 读回通过 |
| LingBot profile | LeRobot v0.4.2 源码，v3.0 写入与官方 loader 读回通过 |
| 数值 | 两种格式各逐帧核对 301 帧，包含精确来源帧号及整数纳秒时间 |
| 图像 | 每种格式抽查 18 组 RGB，逐像素与候选 HDF5 一致 |
| 动作序列 | 两个 episode 末端均检查补齐标记，动作 chunk 不跨缺口取下一段数据 |
| 软件检查 | 50 项单元与工作流测试通过；QC HTTP 鉴权、图像及视频 Range 读取已验证 |

这些结果证明格式与处理链路可运行。当前已采用自动通过 / 待复核 / 剔除分流。该真实样本自动通过，并完成 21 维正式转换；批准来源为自动规则，不冒充人工复核。模型训练及上机效果仍不属于已验证范围。详见[当前分流流程](cleaning-routing.md)。

## 时间对齐结论

本样本的所有动作、状态、彩色及深度记录均按 301 个源帧对应。公共时间轴为 `/timestamp/t`，单位按本样本记录核对为毫秒，中位周期约 33.340 毫秒。在源帧 244 前有 66.680 毫秒间隔。

三路配套 MP4 各有 301 帧，编码 PTS 相互一致，固定为 30 FPS。它们相对 HDF5 时间轴的最大偏差约 35.443 毫秒。因此加工使用 HDF5 时间戳，视频只用于回放；LeRobot 的标准帧时间使用目标 FPS 网格，同时额外保存 `source_frame_index`、`source_timestamp_ns` 及来源报告。

切段后的两段与 30 Hz 网格最大偏差分别约 1.711 毫秒和 0.386 毫秒，小于本次配置的 2 毫秒容差。没有跨缺口插值或补出不存在的图像。

关节速度互相关的最优响应滞后为 1–3 帧，多数维度为 1–2 帧；这混合了控制器/执行器动态与采集延迟，并不能直接当作时钟偏移修正。程序保留原始观测与指令配对，不自动移动动作标签。

原文件只提供公共帧时间，没有各相机曝光、关节采样及指令下发的独立时间戳。**帧级对应已核对，物理采样严格同步尚不能证明。** 若要进一步校准，需要采集端记录这些时间戳及序号，再估计时钟偏移、匹配误差与陈旧数据年龄。

metadata 的起止时间是任务事件标记，与首尾帧约有几十毫秒差异；不能用它们替换帧时间轴。空的尾部 step 标记会在时间审计中忽略。

## 环境与固定版本源码

核心依赖使用 [requirements.txt](../requirements.txt)。导出环境还必须满足官方 LeRobot 的依赖。本次已验证环境使用 Python 3.10.16、PyTorch 2.6.0、torchvision 0.21.0、datasets 3.6.0、pyarrow 20.0.0、pandas 2.2.3、huggingface_hub 0.31.2、NumPy 2.2.6、SciPy 1.15.3、h5py 3.13.0 和 Pillow 11.2.1。

拉取两套源码到项目的 `.vendor`，保留官方许可证，并通过各子进程的 PYTHONPATH 隔离。该脚本只准备源码，不会替换已有安装，也不会自动安装所有官方依赖：

```bash
python scripts/setup_lerobot_sources.py
```

复制 [executors.example.json](../configs/executors.example.json) 为 `configs/executors.local.json`，填写两套导出所用 Python 和源码路径。相对路径以该配置文件所在目录为基准。可以使用不同 Python 环境，也可以像本次验证一样复用满足依赖的运行环境，仅隔离源码。

## 一条命令启动链路

```bash
python workflow.py run ./data/episode.hdf5 --config configs/zerith_h1_139.sample.json --case ./runs/episode_001 --executors configs/executors.local.json --host 127.0.0.1 --port 7891
```

该命令依次完成候选生成、时间审计与质量分流。自动通过的数据直接转换并官方重载；待复核的先启动 QC，批准后再转换；剔除的数据停止处理。输入文件应是已经结束录制的稳定文件；替换真实任务文本并核对本机字段配置后再使用。

服务私有访问链接为 `http://127.0.0.1:7891/?token=<case/.web-token 中的值>`。访问令牌保存在 case 的 `.web-token` 中，文件权限受限；局域网访问可显式指定实际绑定地址。项目不修改防火墙、路由或机器人控制状态。

也可分步执行：

```bash
python workflow.py prepare ./data/episode.hdf5 --config configs/zerith_h1_139.sample.json --case ./runs/episode_001
python workflow.py convert --case ./runs/episode_001 --executors configs/executors.local.json
python workflow.py serve --case ./runs/episode_001 --executors configs/executors.local.json
```

单独审计时间：

```bash
python time_alignment.py ./data/episode.hdf5 --config configs/zerith_h1_139.sample.json --output ./runs/time-audit.json
```

## QC 工作台

页面提供三路视频、按源帧定位的原始/候选图像、状态/指令曲线、异常切段记录、时间对齐报告、导出状态及日志。录制视频必须位于源 episode 目录的 `videos/rs/<camera>.mp4`；没有视频时仍可通过逐帧模式读取 HDF5 图像。

只对 needs_review 样本执行人工 QC。复核人需要检查视频质量、物理时间关系、异常处理、动作语义和任务结果，填写姓名与说明后提交。

- `approved`：保存绑定 manifest 哈希的不可覆盖决定，自动执行两种格式的正式导出和官方 loader 验证。
- `needs_rework` / `rejected`：保留决定，不生成正式训练数据。返工时把剔除区间写入 `manual_exclude` 配置，使用新的 case 重新加工与复核。

自动通过记录采用 robot-qc-auto/1，包含策略和数据哈希，明确 human_reviewed=false；人工记录继续使用 robot-qc-decision/1。当前 QC 工作台面向单个 episode。目录级清洗、去重与多文件合并见[批量处理指南](batch.md)；网页批量加工页面和在线 SDK 数据源管理仍需扩展。

## 结果与联调隔离

```text
episode_001/
├── candidates/                 # 清洗后的 HDF5 与 manifest
├── timestamp_audit.json        # 帧时间、视频 PTS、响应滞后与证据范围
├── technical_qc.json           # 技术 QC，不批准人工检查
├── workflow_state.json         # 当前状态与输出清单
├── quarantine/                 # 仅用于诊断的联调导出
│   └── <profile>-<run>/
│       ├── NOT_APPROVED_FOR_TRAINING.txt
│       ├── qc_export_receipt.json
│       └── loader_verification.json
├── reviews/                    # 人工决定
├── exports/                    # 人工通过后生成的正式数据
└── *.log                       # 各版本 writer / loader 的执行日志
```

联调导出明确记录 `purpose=integration_test`、`training_approved=false`，不能据此宣称完成了人工 QC。所有转换都先验证质量决定；正式导出接受自动通过记录或人工批准，数据或配置改变会使旧决定失效。官方 loader 会将部分浮点列转为 float32，因此额外使用 int64 纳秒时间核对精确来源；该时间为源 episode 内的相对时间，不是新的传感器采样时间。

每份 `loader_verification.json` 记录官方格式版本、loader 源码路径、帧数、episode 数、图像抽查数和边界检查结果。数据转换完成后，模型侧仍需机器人特征映射、动作约定与归一化配置，不会自动启动训练。

[返回项目首页](../README.md)
