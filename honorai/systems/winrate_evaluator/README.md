# 独立多维实时胜率评估框架

这是一个可单独复制、运行和安装的 Python 项目。运行只使用标准库，Python 3.11+ 即可；不依赖主工程、PyTorch、模拟器或采集器。当前版本提供框架，**具体游戏维度、权重和正式胜率模型等待用户指导**。

默认配置 `config/base.json` 不包含任何游戏维度或模型，因此返回 `awaiting_dimensions`，胜率为 `null`。`config/demo.json` 只有两个合成示例维度；示例输出位于 `experimental_probability_a`，不写入正式胜率字段。

## 启动与关闭

在本目录运行：

```powershell
python run.py serve --config config/base.json --data data --port 18889
```

服务仅监听 `127.0.0.1`，健康检查为 `http://127.0.0.1:18889/health`。这是 API 服务，本轮没有另建业务网站；后续可接入主工程现有 18888 看板，也可由其他程序独立使用。

```powershell
python run.py stop --data data
```

停止命令先核对服务实例身份，再通过本地所有者令牌关闭自己的服务，不按一个旧 PID 强行结束其他进程。`data/owner.json` 含本地管理令牌，不应分享。每个实例应使用独立数据目录；配置或模型版本改变时使用新的目录，保留旧版审计记录。

也可用 `pip install .` 安装本独立项目，通过 `winrate-eval` 运行同一组命令。从源码运行不需要安装任何第三方包。

## 结构

```mermaid
flowchart LR
  A[任意采集程序或文件适配器] --> B[版本化 Snapshot]
  B --> C[对局与数据质量检查]
  C --> D[维度插件注册表]
  D --> E[融合模型接口]
  E --> F[胜率 / 未校准结果 / 不可用原因]
  F --> G[SQLite 历史与输入回放]
  F --> H[HTTP API / 现有看板 / 独立客户端]
```

| 文件 | 职责 |
| --- | --- |
| `contracts.py` | 对局、序号、时钟、阶段、原始观察、规范化维度信号与未知值 |
| `dimensions.py` | 可插拔维度定义、结果、来源证据和数据置信度 |
| `models.py` | 融合后端接口；无模型与实验线性融合实现 |
| `engine.py` | 质量检查、场次隔离、序列检查、版本绑定、生命周期和输出 |
| `storage.py` | 有界历史、输入/报告配对、重启恢复 |
| `api.py` / `client.py` | 独立 HTTP 服务和标准库 SDK |
| `adapters.py` | 原生采集帧的可选封装，不读取设备、不计算游戏指标 |
| `evaluation.py` | 按对局分组、Brier、Log loss、ECE 与可靠性分箱 |

## 输入与接入

```json
{
  "schema": "winrate.snapshot.v1",
  "match_id": "recording-uuid:match-001",
  "source_id": "global-state-publisher",
  "sequence": 1,
  "game_time_ms": 12000,
  "observed_at_ms": 1792800000000,
  "phase": "playing",
  "patch_version": "由采集端填写",
  "origin": "live",
  "observations": {},
  "signals": {},
  "quality_issues": []
}
```

- `observed_at_ms` 为 UTC Unix 毫秒，`game_time_ms` 为本局游戏时钟，两者不能互换。默认快照超过 1,500 ms 不参与推理；读取最新报告时也会重新检查是否过期。
- `observations` 可保存经过投影的任意有限 JSON 观察，供维度插件计算；未知字段保留 `null`。结构有深度和数量限制；HTTP 单次输入上限 256 KiB，不直接重复传输整份巨大的原始归档。
- `signals` 用于上游已经计算好的维度：每项包含 `value`、`observed_at_ms`，可附 `confidence` 和 `evidence`。默认 `signal` 插件要求 `value` 为 **-1 到 1** 的规范化分数；原始单位和数值放在 `observations`，具体归一化方式等待确定。
- A、B 队由上游固定定义；不能在同一局中交换视角。多实例应先由一个聚合发布端统一场次与序号，不直接混用不同采集进程的本地序列。
- `match_id` 必须由接入方提供稳定的真实场次/录像标识。PID、采集 session 或时钟指针都不能单独证明是新的一局。当前适配器遇到未知时钟会明确拒绝，不编造大厅比赛。
- 同场源切换、序号冲突、倒序、时钟回退或版本变化返回 HTTP 409。完全相同的重试不重复计算、不重复写历史。
- 暂停、等待、未知阶段和结算阶段不执行常规推理。只有 `phase=ended` 且有 `verified=true`、明确 A/B 胜方及证据的结果，才输出已确认的 1/0；未知结算或平局不猜成 50%。
- 上游坐标、身份等核验失败应写入 `quality_issues`，本框架会阻断当前胜率输出。它不替代主工程的内存读取、位置核验与数据采集。

SDK：

```python
from winrate_eval.client import EvaluationClient
client = EvaluationClient("http://127.0.0.1:18889")
report = client.submit(snapshot)
latest = client.latest(snapshot["match_id"])
```

## 维度与模型扩展

每个维度可单独指定 ID、显示名、实现插件、版本、必需/可选和有效期。`DimensionProvider.compute(snapshot, spec, now_ms)` 返回 `DimensionResult`，状态区分 `valid / unknown / stale / unavailable / error`。缺失必需维度时不进行融合；数值缺失不能替换成零。

自定义插件通过 `DimensionRegistry.register(name, provider)` 在启动时注册，可以读取 `snapshot.observations`。输入视为只读；逻辑修改时更新维度版本。示例见 `examples/custom_dimension.py`。

融合模型实现 `InferenceBackend`：提供不可变的 `version_id` 和 `predict(dimensions, snapshot)`。结果包含模型身份、概率、校准声明、校准证据引用和贡献项。当前没有真实游戏胜率模型，也没有实现模型训练或自动上线。

`calibrated` 是可信后端对已有校准证据的声明；框架验证其格式和版本绑定，不能替代校准报告与适用版本/场景的真实性审核。数据置信度与胜率误差区间不同；当前 `uncertainty_interval` 保持 `null`，不生成假置信区间。正式模型接入前需单独完成独立比赛评估及校准。

接下来定义每个游戏维度时，可逐项确定：原始字段及来源、单位、A/B 视角、计算公式、归一化、适用阶段、缺失处理、有效期、证据与可信度。本框架尚未预设任何游戏维度及权重。

## API

| 方法与路径 | 用途 |
| --- | --- |
| `GET /health` | 服务与业务准备状态；服务 ready 不等于已有可信胜率 |
| `GET /v1/config` | 配置及指纹 |
| `POST /v1/snapshots` | 提交一个快照并返回评估报告 |
| `GET /v1/matches` | 保留中的对局列表 |
| `GET /v1/latest?match_id=...` | 最新报告，重新检查新鲜度 |
| `GET /v1/history?match_id=...&limit=100` | 历史报告，最多 1,000 条/次 |
| `GET /v1/replay?match_id=...&limit=100` | 保留的输入及原评估时刻，用于重算 |
| `POST /v1/shutdown` | 仅由带所有者令牌的停止命令使用 |

所有接口仅本机访问；不提供游戏操作、训练控制或插件上传接口。

## 历史与重放

默认最多保留 20,000 条历史、64 份最新对局检查点，内存最多保留 8 个活跃对局。历史默认每 500 ms 取一条，状态变化和结算额外保留；最新报告每次更新。输入、未知值、配置/模型版本指纹与原评估时刻随已保留历史配对保存。

本系统只管理自己的评估历史，不删除或压缩主工程原始录像。需要逐次留存时，将 `history.interval_ms` 设为 0，并安排外部导出和合理保留预算。数据库只恢复仍在保留范围内的对局检查点；场次标识不可重用。

```powershell
# 运行纯合成示例，输出必须是新文件。
python run.py replay --config config/demo.json --input examples/demo_snapshots.jsonl --output demo-result.jsonl

# 导出保留的输入及原评估时刻，再进行同一版本重算。
python run.py export --data data --match-id recording-uuid:match-001 --output exported.jsonl
python run.py replay --config config/base.json --input exported.jsonl --output replay-result.jsonl

# 独立验证框架。
python -m unittest discover -s tests -v
```

直接回放快照 JSONL 时以快照时间为评估时刻；导出的配对条目会保留原来的接收延迟，因此历史过期输入不会在重算时变成有效。回放输出明确标记 `historical_replay`。

离线校准指标入口 `evaluate` 每次评估切片只接受每局一个预测和已核验二元结果，防止把同一比赛的大量帧误计为独立比赛。该工具只计算指标，不自动认定模型已通过验收。
