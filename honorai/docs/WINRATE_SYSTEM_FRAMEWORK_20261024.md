# 独立多维实时胜率评估系统框架交付

2026-10-24，按“维度细节后续由用户指导，先完成可独立系统框架”实现。

项目位于 `D:/honorAI/systems/winrate_evaluator`，详细协议、扩展方式和示例见该目录 `README.md`。与主工程分开打包、安装和运行；Python 3.11+ 标准库即可使用。没有自动接管采集器或游戏操作，也没有将旧固定十维原型当作新标准。

## 当前成果

- 版本化实时输入协议，支持原始观察、规范化维度信号、缺失值、证据和质量状态。
- 每个维度独立注册、计算与版本管理；当前正式配置没有预设游戏维度或权重。
- 可替换融合后端，区分正式胜率、未校准实验值和已核验的局末结果；默认胜率 `null`。
- 对局与发布源隔离、序号冲突/时钟回退检查、版本绑定、暂停/结算处理和最新数据过期检查。
- SQLite 有界历史、输入和评估时刻配对导出、回放及保留中对局的重启恢复；历史采样间隔可配置。
- 本机 HTTP API、标准库 SDK、独立启动和按实例身份关闭。
- 离线按对局划分以及 Brier、Log loss、ECE 指标工具；不自动把指标计算认定为模型通过验收。

当前没有真实胜率模型、自动训练或正式置信区间；正式维度明细与模型/校准方案等待后续指导。已有原型 `hok_ai/win_probability.py` 保留，尚未迁移到这个独立框架。

## 已启动的本机服务

健康检查：`http://127.0.0.1:18889/health`。

当前业务状态：`awaiting_dimensions`；无真实对局输入。原有 18888 看板保持可访问，本轮没有额外建设第二套业务网页。该后台可在后续接入原看板，也能供其他应用独立使用。

本次数据目录：`D:/honorAI/runs/winrate-framework-20261024/service-data`。

```powershell
# 关闭本次独立服务，保留记录。
& E:\miniconda\python.exe D:\honorAI\systems\winrate_evaluator\run.py stop --data D:\honorAI\runs\winrate-framework-20261024\service-data

# 重新启动；前台启动时可用 Ctrl+C 停止。
& E:\miniconda\python.exe D:\honorAI\systems\winrate_evaluator\run.py serve --config D:\honorAI\systems\winrate_evaluator\config\base.json --data D:\honorAI\runs\winrate-framework-20261024\service-data --port 18889
```

独立运行状态保存在 `.runtime/winrate-evaluation.json`；管理令牌只在服务数据目录的 `owner.json`，未写入公开健康接口或交付报告。

## 核验与发行

- **26 项测试通过**，含未知与过期输入、对局冲突、结算状态、模型/配置版本、配对回放、数据库失败回滚、HTTP/SDK 和独立启停。
- `python -I -S` 环境实际启动、关闭和解压后回放通过，未导入 Torch、NumPy 或 `hok_ai`。
- 合成负载每组 500 次，开启 tracemalloc：2 维内存推理 P95 约 0.44 ms；32 维约 2.47 ms；32 维加 SQLite 记录约 3.98 ms。这里只测框架和实验融合，不是游戏全链路，也不是正式神经模型推理速度。
- 正式服务只加载空维度配置，合成演示未写入正式服务数据。

发行包：`D:/honorAI/dist/winrate-evaluator-framework-20261024.zip`，30,154 B，20 个源文件逐项哈希及解压回放通过。

SHA256：`4821e8e868a01a64cd6751a1880c62de86d3f3f38d23a126a54e9bfffa25f0fb`。

验收证据在 `runs/winrate-framework-20261024`：`acceptance.json`、`tests.log`、`performance.json`、`package-verification.json`、`demo-replay.jsonl`。

下一步可按用户提供的维度定义，逐项补充原始字段、单位、公式、归一化、有效期、未知值处理与质量证据，再确定融合与校准方法。此框架不替代原始数据的坐标、身份和技能读取核验。
