# 实验进度与验证边界

[返回首页](../README.md) · [复核命令](START.md) · [模型清单](ARTIFACTS.md)

## 训练里程碑

| 归档日期 | 结果 | 依据 |
| --- | --- | --- |
| 2026-10-16 | MiniArena 完成两次 50 代验证，保留策略与逐代评估 | [第一轮](../honorai/evidence/verification-50-generations/progress.json) · [第二轮](../honorai/evidence/verification-v2-50-generations/progress.json) |
| 2026-10-24 | 观战候选处理 1,611,632 条样本，其中观战样本 1,020,149 条。训练、验证、测试窗口分别为 850,664、66,207、125,442 | [旁路学习报告](../honorai/evidence/professional-shadow-gpu-20261024-175245/latest-training.json) |
| 2026-10-24 | 五角色共享 GRU 和集中式价值网络完成离线更新，方向预测与独立场次验证仍需改进 | [协同候选评估](../honorai/evidence/offline-cooperative-training-20261024/gpu-continuation/candidate/evaluation.json) |

两轮 50 代实验每代评估两局，候选均未替换初始策略。另有三次单代流程验证。训练统计只能说明各自的实验条件，不能据此推断实战胜率。观测记录可能为片段，不能把 124 条记录当成 124 场完整比赛。

## 如何核验

从项目根目录执行 `python start.py verify`，检查五份配置与逐代记录、分数范围、入选策略摘要和历史看板记录。另可通过[模型清单](ARTIFACTS.md)校验下载文件。核验命令不发起训练或控制设备。

## 后续工作

- 扩大独立场次验证，区分可观测动作、预测目标和实际执行结果。
- 继续验证五角色协同策略的跨阵容泛化表现。
- 为胜率服务准备正式维度、训练数据和独立校准集。当前默认模型不输出胜率。
