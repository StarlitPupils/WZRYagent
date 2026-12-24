# v1.0 下载与文件清单

[返回首页](../README.md) · [Release](https://github.com/StarlitPupils/WZRYagent/releases/tag/v1.0) · [逐文件摘要](../honorai/evidence/checkpoints.json)

只跑演示、重算评估或查看历史看板，下载项目包即可。模型与环境分开管理。模型包大小按 MiB 取近似值。

| 下载 | 大小 | 内容 |
| --- | ---: | --- |
| [project](https://github.com/StarlitPupils/WZRYagent/releases/download/v1.0/WZRYagent-v1.0-project.zip) | 见发布页 | 代码、启动入口、配置、工具、前端、回归样例、实验报告、训练记录和历史看板 |
| [mini](https://github.com/StarlitPupils/WZRYagent/releases/download/v1.0/WZRYagent-v1.0-mini.zip) | 28 MiB | MiniArena 五次实验的 10 份策略文件和 10 份元数据 |
| [observer](https://github.com/StarlitPupils/WZRYagent/releases/download/v1.0/WZRYagent-v1.0-observer.zip) | 169 MiB | 观战时序预测候选与离线协同 GRU 候选 |
| [SHA256SUMS.txt](https://github.com/StarlitPupils/WZRYagent/releases/download/v1.0/SHA256SUMS.txt) | — | 3 个压缩包的 SHA-256 |

## 校验与加载

将下载的 ZIP 和校验清单放入同一目录，用 `Get-FileHash .\WZRYagent-v1.0-v20.zip -Algorithm SHA256` 对比对应行。项目包解压后进入含 `start.py` 的目录，把所需模型包解到这里的 `models` 子目录。每个压缩包都有内部文件清单。

```powershell
python verify_results.py --models .\models
```

该命令只校验已解压的模型包。一旦发现某个包中的文件，就要求该包完整并逐个核对 SHA-256。模型校验无需加载 PyTorch。若需验证 MiniArena 推理，完成[环境安装](START.md)并解压 mini 包后执行以下命令。

```powershell
.\.venv\Scripts\python.exe -m hok_ai demo --checkpoint models/runs/mappo-gpu-smoke-20261019/policy-r001.pt --games 1 --steps 32 --output honorai/runs/mini-review
```

只加载可信且校验通过的文件。观战和协同候选有各自模型结构，不能作为 MiniArena 策略传给 `demo`。

## 项目包边界

- 原仓库的 `wzry`、脚本、视觉基础模型和配置继续保留。项目包通过 Git 导出，排除原仓库的 Rust 环境安装器。
- `honorai` 提供研究包、独立胜率服务、前端、训练配置、历史技能参考表、数据处理及测试工具。`runs` 中只跟踪回归依赖的模型、导航图和校验样例。看板提供 124 条按英雄统计的历史记录。
- 未包含游戏引擎、内部协议与资源表、引擎适配代码、专用检查点或引擎回放。模拟器、客户端、驱动、许可证、私人原始采集与运行环境也未随包发布。
