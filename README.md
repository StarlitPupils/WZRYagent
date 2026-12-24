# WZRYagent

**王者荣耀 5v5 多智能体研究工具集** · v1.0 · 研究内测版

[下载 v1.0](https://github.com/StarlitPupils/WZRYagent/releases/tag/v1.0) · [启动指南](docs/START.md) · [实验进度](docs/PROGRESS.md) · [模型与文件清单](docs/ARTIFACTS.md) · [更新记录](CHANGELOG.md)

WZRYagent 用于研究五名智能体如何分路、支援、争夺资源和协同推进。项目提供视觉标注、观测数据处理、循环策略训练、离线自我对弈、策略评估与本地训练看板。默认演示在 CPU 上运行，无需游戏账号、客户端或 GPU。

> **第一次使用**　下载 [项目包](https://github.com/StarlitPupils/WZRYagent/releases/download/v1.0/WZRYagent-v1.0-project.zip) 并解压。已有 Python 3.11+ 时，运行 `python start.py verify` 就能复核 五次离线实验和看板记录，无需安装第三方库。训练和推理再按下方步骤安装依赖。

## 快速启动

在包含 `start.py` 的目录打开 PowerShell。通过 Git 获取代码时先运行以下两行，已解压项目包可跳过。

```powershell
git clone --branch v1.0 https://github.com/StarlitPupils/WZRYagent.git
cd WZRYagent
```

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e "./honorai[bot-live]"
.\start.bat demo
```

看到 `"validation": "passed"` 即完成一次演示与回放校验。终端会打印本次目录，里面的 `demo-100.jsonl` 记录 33 帧，`summary.json` 记录结果。重复运行会另建目录。

| 想做什么 | Windows 命令 | 结果 |
| --- | --- | --- |
| 复核已发布的评估 | `.\start.bat verify` | 核对训练记录、策略摘要和看板索引 |
| 查看环境 | `.\start.bat doctor` | Python、PyTorch、CUDA 与特征版本 |
| 试跑训练 | `.\start.bat train` | 两代 CPU MAPPO，输出权重与评估记录 |
| 查看 124 条历史记录 | `.\start.bat dashboard` | 打开 [训练看板](http://127.0.0.1:18888)，选择「英雄与对局」 |
| 启动胜率服务 | `.\start.bat winrate` | 查看 [健康检查](http://127.0.0.1:18889/health)，默认未装配正式模型 |
| 手动标注 | `.\start_annotate.bat` | 读取 `temp/ann/s*.png`，标签保存到 `temp/annot_manual/` |

也可用已安装依赖的 Python 运行 `python start.py <模式>`。本地服务在前台运行，按 `Ctrl+C` 关闭。[完整命令、GPU 配置和常见问题 →](docs/START.md)

## 研究进度

| 模块 | 已完成 | 验证范围 |
| --- | --- | --- |
| 视觉与动作 | 屏幕与小地图标注、识别、状态估计、策略和反馈工具 | 标注需自备图片，设备配置需重新校准 |
| 五智能体离线训练 | MiniArena、自我对弈、策略池、检查点、回放与评估 | 用于验证工程流程，分数只适用于该环境 |
| 观战学习 | 训练归档含 1,611,632 条样本，候选网络约 1,591 万参数 | 旁路预测，未通过实战胜率验证 |
| 多维胜率评估 | 提供插件、HTTP API、质量检查与历史回放 | 默认返回 `awaiting_dimensions`，正式概率为空 |

**当前重点**是独立验证观战候选在新场次上的泛化能力，完善角色协作与动作评估。训练记录包含两次 50 代实验，仅用于检验离线流程。[详细实验进度 →](docs/PROGRESS.md)

## 代码地图

| 入口 | 用途 |
| --- | --- |
| [wzry](wzry) · [scripts](scripts) · [configs](configs) | 原有视觉识别、控制、标注及数据集工具 |
| [honorai/hok_ai](honorai/hok_ai) · [训练配置](honorai/configs) | 观测、五角色分工、奖励、MAPPO、桥接与离线学习 |
| [研究脚本](honorai/scripts) · [原生组件](honorai/native) · [测试](honorai/tests) | 训练、回放、性能测量、数据校验与回归 |
| [看板](honorai/sites/hero-training-dashboard/dist) · [胜率服务](honorai/systems/winrate_evaluator) | 逐英雄统计与独立评估 API |
| [实验记录](honorai/evidence) · [研究文档](honorai/docs) | 逐代评估、观战统计、协同学习与验证依据 |

## 发布范围与许可

v1.0 提供项目包和两个可选模型包。Python、依赖环境、CUDA、模拟器、商业游戏引擎及资源均未附带。许可证文件、设备凭据、私人采集档案、客户端保护绕过工具和重复中间检查点均未打包。历史文档中的本机路径仅用于追溯实验。

仅供获授权的本地训练与研究。仓库自有代码沿用 [MIT 许可证](LICENSE)，第三方名称、模型、数据与资源的权利归各自权利人。项目与腾讯无官方隶属关系。
