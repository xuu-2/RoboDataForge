# 论文与方法依据

| 资料 | 方法及适用场景 | 本工具采用情况 |
|---|---|---|
| [Statistical Data Cleaning for Deep Learning of Automation Tasks from Demonstrations](https://royf.org/pub/pdf/Chuck2017Cleaning.pdf)，2017 | 用交叉验证误差定位需人工修正的动作；用 Butterworth 低通减少遥操抖动。实验任务为二维零件分离，不能把该实验的滤波参数或收益直接推广到所有机器人。 | 采用“定位疑点、可选修正、再复核”的思想；当前平滑采用 Savitzky–Golay，不是该论文算法的完整复现。 |
| [DemInf: Robot Data Curation with Mutual Information Estimators](https://arxiv.org/abs/2502.08623)，2025 | 在状态和动作的 VAE 表征上用近邻互信息估计评价整条示范，同时考虑多样性与动作可预测性。 | 建议作为第二阶段整条 episode 排序插件。尚未实现；需要表征训练和数据集级统计。 |
| [DataMIL: Selecting Data for Robot Imitation Learning with Datamodels](https://arxiv.org/abs/2505.09603)，2025，后有修订 | 根据数据对下游任务表现的作用选择训练样本，而不只依赖人的“看起来流畅”。 | 建议在规则 QC 稳定后做数据选择实验。尚未实现；需要策略训练、目标任务评估及相应计算预算。 |
| [Awomo-0.5 Technical Report §3.2.3](https://awomo-westlakedi.github.io/Awomo-0.5-page/assets/awomo-0.5-report.pdf)，2026 | 组合视觉质量、状态动作物理一致性、任务语义检查；按机器人校准运动阈值。 | 参考其分层检查思路。当前只实现数值信号层与人工检查协议；自动视觉/语义检查未实现。 |

工程建议是先做可解释的信号清洗，再做整条示范筛选。不要把规则检测、自动修复、学习式评分混成一个“质量总分”直接删数据。下列阈值、切段规则、QC 字段是本工具的工程设计，不是论文给出的统一标准。

[返回项目首页](../README.md)
