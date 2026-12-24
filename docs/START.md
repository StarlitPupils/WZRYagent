# 启动与验证

[返回首页](../README.md) · [模型包](ARTIFACTS.md) · [实验进度](PROGRESS.md)

以下命令使用 Windows PowerShell，起点为包含 `start.py` 的仓库根目录。项目包不捆绑解释器、虚拟环境或驱动。

## 1　不装依赖，先看结果

安装 Python 3.11 或更高版本后，可用标准库核对五次离线训练记录、模型索引和看板数据。收到 `PASS: 103 generation records` 表示核验完成。

```powershell
python --version
python start.py verify
```

## 2　准备环境

```powershell
python -m venv .venv
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m pip install -e "./honorai[bot-live]"
& $py start.py doctor
```

- 仅做 MiniArena 训练时可安装 `-e ./honorai`。`bot-live` 补齐 OpenCV、Pillow、压缩和进程管理依赖。
- `$py` 只在当前 PowerShell 窗口有效。重开终端后重新执行第二行即可。Windows 启动器优先使用根目录 `.venv`，其次为 `venv`，最后使用 PATH 中的 Python。
- GPU 训练先在该环境装好与本机驱动兼容的 CUDA 版 PyTorch，再以 `doctor` 确认 `cuda_available`。CPU 演示无需 CUDA。

## 3　离线演示与训练

```powershell
.\start.bat demo
.\start.bat train
```

演示使用脚本策略跑一局 MiniArena，再从磁盘读回并校验。训练使用 [smoke.json](../honorai/configs/smoke.json)，每代采集两局、评估两局。结果保存在 `honorai/runs/模式-时间戳/`。`progress.json` 记录各代结果，`champion.json` 标记选出的策略，`policy-r*.pt` 保存权重。

完整 50 代实验和自定义回放可直接使用底层 CLI。请为每次训练指定新目录。示例在 CPU 上运行，已配置 CUDA 时可将 `--device cpu` 改为 `--device cuda`。

```powershell
Push-Location honorai
& $py -m hok_ai train --config configs/train.json --device cpu --output runs/experiment-01
& $py -m hok_ai demo --checkpoint runs/experiment-01/policy-r050.pt --games 1 --output runs/review-01
& $py -m hok_ai replay runs/review-01/demo-100.jsonl
Pop-Location
```

## 4　打开本地服务

| 服务 | 启动 | 检查 |
| --- | --- | --- |
| 历史看板 | `.\start.bat dashboard` | [首页](http://127.0.0.1:18888) · [对局数据](http://127.0.0.1:18888/api/dashboard) |
| 独立胜率 API | `.\start.bat winrate` | [健康状态](http://127.0.0.1:18889/health) · [接口说明](../honorai/systems/winrate_evaluator/README.md) |

分别在两个终端运行，按 `Ctrl+C` 结束。端口冲突时加 `--port 18988` 并修改访问地址。看板只读模式禁止控制请求。历史记录可包含片段和缺失结算，不能按 124 场完整比赛统计。胜率 API 的 `ready` 表示服务可连接，`awaiting_dimensions` 表示尚无正式概率输出。

## 5　视觉标注与扩展工具

把自己的 PNG 图片放到 `temp/ann/` 并以小写 `s` 开头命名。运行 `.\start_annotate.bat`，按数字选择类别、拖框、`s` 保存、`n` / `p` 切换、`Esc` 退出。也可传入图片路径。以[标注脚本](../scripts/annotate_manual.py)中的当前类别为准，早期 11 类映射见[历史指南](ANNOTATION_GUIDE.md)。

按需加装视觉训练与窗口采集依赖。设备坐标、模拟器路径和采集配置均为历史实验值，需要根据本地授权环境重新校准。部分调试脚本还依赖相应的原始视频或标注集。

```powershell
& $py -m pip install ultralytics mss pywin32 pygetwindow
```

## 6　回归测试

```powershell
Push-Location honorai
& $py -m unittest discover -s tests
Push-Location systems/winrate_evaluator
& $py -m unittest discover -s tests
Pop-Location
Pop-Location
```

Windows 文件系统测试需要可创建硬链接且支持透明压缩的 NTFS 临时目录。权限受限的沙箱可能阻止这两项。发布版验证范围见[更新记录](../CHANGELOG.md)。
