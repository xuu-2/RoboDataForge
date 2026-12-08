# 训练数据格式与模型适配

LeRobot 是工具链及数据格式，π0和 LingBot-VLA 是模型。HDF5 可以先转换成统一中间数据，再交给不同版本的官方 LeRobot writer。

| 目标 | 核对到的官方要求 | 本工具 profile |
|---|---|---|
| Physical Intelligence OpenPI 的 π0/π0.5 | [依赖文件](https://github.com/Physical-Intelligence/openpi/blob/main/pyproject.toml)固定 LeRobot 提交 `0cf864870cf29f4738d3ade893e6fd13fbd7cdb5`，其 `CODEBASE_VERSION` 为 `v2.1`；[转换示例](https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/convert_libero_data_to_lerobot.py)使用 `state`、`actions` 等字段。 | `openpi-v21`：数值字段输出 `state`、`actions`。 |
| LingBot-VLA 1 当前主分支 | [自定义数据说明](https://github.com/Robbyant/lingbot-vla/blob/main/lingbotvla/data/vla_data/README.md)要求 LeRobot v3.0，另配机器人字段映射及归一化统计。 | `lingbot-v30`：输出 `observation.state`、`action`。 |
| LingBot-VLA 2.0 当前主分支 | [数据说明](https://github.com/Robbyant/lingbot-vla-v2/blob/main/lingbotvla/data/vla_data/README.md)支持 v2.1 和 v3.0，仍须匹配 robot config。 | 可使用 v3.0 输出，然后配置机器人映射。 |

这些判断针对上述仓库版本，不能外推到所有 π0 实现。比如 Hugging Face LeRobot 自身的 π0 policy 与 OpenPI 的依赖环境不同。生产时应固定模型仓库提交、LeRobot 提交和数据格式版本。

两套导出环境分别使用：

- OpenPI：使用它自己的锁定环境；或在独立环境安装 `lerobot @ git+https://github.com/huggingface/lerobot.git@0cf864870cf29f4738d3ade893e6fd13fbd7cdb5`。
- v3.0：本适配器按 `lerobot==0.4.2` 的官方 writer API 编写。不要直接用不断变化的 main 替代固定依赖。

验证状态：两套固定源码的导出适配器已在真实样本上通过写入、官方 loader 重载、逐帧数值及 episode 边界验证。详见[端到端说明](end-to-end.md)。人工 QC 和模型训练尚未验收。转换成功也还需要 OpenPI 的 repack/data transforms、相机键映射、动作约定和 norm stats，或 LingBot 的 robot config、训练配置与 norm stats。工具不伪造这些机器人专属信息。

[返回项目首页](../README.md)
