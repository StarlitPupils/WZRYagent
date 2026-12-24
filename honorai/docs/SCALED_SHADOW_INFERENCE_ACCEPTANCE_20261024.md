# 大网络十人影子推理验收

完成 `native-observer-temporal-policy-v4` interaction-large 在 `hok_ai.neural_shadow` 的加载与 CUDA 推理兼容，旧版 v3 仍可加载。加载前后核对检查点哈希；不匹配的架构或 schema 拒绝使用。CUDA 计时同步设备，包含实际内核完成时间。

候选权重：`D:/honorAI/runs/professional-shadow-gpu-20261024-011023/latest-candidate.pt`，SHA256 `f29c196ec92f9656a8a0ca2c58d6aad9f0d8eb109c06812a66542a8b1e5c7335`。

## 修复与等价性

精选数据的示范／玩家跃迁日志压缩拼接后，字节位置已变化；保留的比赛索引仍指向原始日志。影子读取现依据 `curated_from` 到原始权威日志读取对应范围，观测帧仍取本地原样保存的观测日志。范围短读立即报错，不把读取失败当成无操作。训练加载不使用这些字节索引，原训练结果不受此问题影响。

将每英雄各建一次的技能效果索引合并为整批建一次；每个时序窗口仍单独重置运动历史。回归测试逐字段比较包含同阵营、多个英雄、同英雄多个窗口及技能效果的特征；真实归档十人前后预测的全部输出字段也完全相等。未跳过核验、未知屏蔽、自己角色排除或连续历史要求。

## 性能证据

同一冻结归档前缀、同一权重、RTX 4070 SUPER、十人批量预测，各 20 次稳定测量；不是新比赛或新增训练样本。

| 指标 | 优化前 | 优化后 |
| --- | ---: | ---: |
| 网络稳定推理中位数 | 3.70 ms | 3.33 ms |
| 网络稳定推理 P95 | 7.44 ms | 3.95 ms |
| 完整归档准备及推理中位数 | 119.91 ms | 18.29 ms |
| 完整归档准备及推理 P95 | 153.68 ms | 19.86 ms |

归档准备及推理 P95 降低约 **87.1%**。优化后进程首次调用耗时约 **2.92 秒**，其中第一次网络推理约 **184 ms**，首次调用包含模型加载、CUDA 初始化与归档读取，不能隐藏为稳定延迟。CUDA 峰值已分配约 **129.1 MiB**，缓存保留约 **202 MiB**，不含其他进程和驱动开销。

这是重复读取固定历史输入的计算基准，不含实时采集、真实动态增量处理或 ADB 输入。**尚未证明实时全链路低于 150 ms，也未证明模型实战提升。** 未发送游戏输入、连接采集端口或自动晋级控制策略。

原始数据：`runs/scaled-observer-inference-prefix-20261024-verified/benchmark.json`、`benchmark-batched.json`；等价性结论与检查点绑定：同目录 `acceptance.json`。验收前缀保留原比赛 ID、原分组和来源，不计入新的独立验证集。

可复现命令：

```powershell
& D:\honorAI\.venv-gpu\Scripts\python.exe D:\honorAI\scripts\verify-observer-inference.py --source D:\honorAI\runs\scaled-observer-acceptance-prefix-20261024 --training D:\honorAI\runs\professional-shadow-gpu-20261024-011023 --device cuda --output D:\honorAI\runs\scaled-observer-inference-prefix-20261024-verified\benchmark-repeat.json --repeats 20
```

全量测试运行 **1,006 项，跳过 2 项，无失败或错误**：`runs/scaled-observer-inference-20261024-final-tests.log`。下一阶段先补齐固定阵容分路数据覆盖、独立比赛对照和实际控制器接入；五实例的规则控制结果须与新观测网络的预测表现分开报告。
