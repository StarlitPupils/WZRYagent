# GPU PyTorch训练环境与验证（2026-10-19）

已建立项目专用GPU环境，并把实机候选训练、MAPPO/IPPO训练接入CUDA。原CPU环境和已运行的双账号局内控制进程保留。

## 环境

| 项目 | 当前值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4070 SUPER，12GB显存 |
| 驱动 | 617.14，安装前已存在，本轮未更改 |
| Python | `.venv-gpu/Scripts/python.exe`，Python 3.13.12 |
| PyTorch | `2.12.0+cu130`，与原CPU版保持2.12主版本一致 |
| CUDA运行时 | PyTorch自带13.0构建，前向/反向传播已验证 |
| 原环境 | `E:/miniconda/python.exe`仍加载原来的`2.12.0+cpu` |

环境使用`venv --system-site-packages`复用已有依赖；GPU版torch安装在项目`.venv-gpu`内，未替换用户目录的CPU版torch。`pip check`通过。安装源为[PyTorch官方CUDA轮子索引](https://download.pytorch.org/whl/cu130)，安装方式参考[官方安装说明](https://pytorch.org/get-started/locally/)。没有安装或修改系统CUDA Toolkit及显卡驱动。

精确环境、缓存来源和设备信息见`runs/gpu-environment-verification-20261019.json`。

## 代码改进

- `hok_ai/torch_device.py`统一选择CPU/CUDA/auto。明确请求CUDA时，GPU不可用会报错，不会静默切回CPU；单训练进程的PyTorch分配器上限设为总显存50%，为模拟器留出余量。
- `bot_reward_training.py`支持`--device`、`--batch-size`和`configs/native_training.json`。默认CLI训练选择CUDA、批大小1024，模型、数据、随机批次索引、Adam动量都在GPU。数据一次传入显存；回报bootstrap结果只整体传回一次，不在逐样本循环中同步GPU。
- 方向损失使用掩码计算，减少逐批动态布尔分支；训练计时前后显式CUDA同步，避免只测到异步提交耗时。
- 每份训练报告保存实际设备、torch/CUDA版本、GPU名称、模型和优化器状态所在设备、训练耗时及显存峰值。候选仍是旁路模型，GPU训练不代表策略已达到接管标准。
- `training.py`中的MAPPO/IPPO使用相同设备检查，研究配置`configs/train.json`改为CUDA；`configs/gpu_smoke.json`用于小规模验证。已有CPU smoke配置保持可用于CPU测试。
- GPU检查点可以由CPU局内控制器加载。小模型的2Hz在线推理和NumPy模仿模型继续在CPU运行，实测没有必要强行搬到GPU。

## 数据缓存

训练目录已经导出的`rewards-*.jsonl`包含32维状态、下一状态、动作、奖励、身份及时间信息。新增`--data-cache`从该目录的manifest验证文件大小和SHA256后直接加载，并检查特征、动作词表、角色、奖励版本等。原始数据流边界、身份和时间继续保留，不把不同对局拼成一条轨迹。

这样后续调参不再反复解码巨大观察归档。实测本轮330条有效转移的缓存加载约0.011秒（不含Python/PyTorch启动）；初次构建和原始观察重放仍走原有流程。缓存加载不能替代四通道CRC及原始观察验收，原始证据仍保留。

## 验证结果

**GPU环境全量352项测试通过，GPU专项测试实际执行。** 包括原生候选的CUDA模型参数、Adam动量、真实权重更新、GPU版MAPPO/IPPO循环参数更新、CPU加载GPU检查点、显式CUDA失败条件、缓存哈希篡改和动作词表拒绝。

实际训练记录：

- `runs/native-utility9-gpu-training-20261019`：实机数据候选训练，263条训练、67条检查、12次参数更新；报告中的模型和优化器动量均为`cuda:0`。候选训练循环约0.206秒，实际样本少于1024，等效仍是小批次；该时间不含日志解码和运行时启动。
- `runs/mappo-gpu-smoke-20261019`：完整沙盒MAPPO采集→GPU更新→保存→评估流程完成；做了2次梯度更新。两个沙盒评估局仅用于链路验证，不代表真实游戏效果。
- `runs/native-utility9-gpu-wrapper-20261019`：PowerShell GPU入口实测通过。

训练基准见`runs/gpu-training-benchmark-20261019.json`。GPU、CPU在同一个CUDA版PyTorch环境中比较；CPU使用2线程、FP32，5次预热后计时15次，每步包含前向、反向、Adam更新及设备同步。模拟器同时运行，结果是本机本轮测量。

| 模型 / 合成批大小 | CPU每步中位数 | GPU每步中位数 | CPU耗时/GPU耗时 |
|---|---:|---:|---:|
| 原生候选 / 128 | 1.286ms | 2.324ms | 0.55× |
| 原生候选 / 1024 | 5.707ms | 4.150ms | 1.38× |
| 原生候选 / 16384 | 45.570ms | 2.431ms | 18.74× |
| 共享策略 / 5 | 9.936ms | 17.657ms | 0.56× |
| 共享策略 / 128 | 29.227ms | 12.508ms | 2.34× |

这些是合成批次训练步骤，未包含采集、特征构建、日志解码、游戏模拟和输入执行，不是整条系统的加速倍数。小批次GPU更慢，当前只有几百条样本时也不能保证端到端训练更快；GPU的收益主要在更大批次及后续多局训练。

## 使用

项目GPU训练入口不要求手动激活环境：

```powershell
# 用已验证缓存训练真实数据候选
.\scripts\train-gpu.ps1 -Mode native -DataCache runs/native-utility9-candidate-20261019 -Output runs/my-native-gpu -Epochs 12

# 首次从新的完整实机归档生成数据并训练
.\scripts\train-gpu.ps1 -Mode native -Source runs/utility-live-validation-20261019 -Output runs/my-native-gpu-from-observations

# 验证MAPPO的GPU链路（MiniArena沙盒）
.\scripts\train-gpu.ps1 -Mode mappo -Config configs/gpu_smoke.json -Output runs/my-mappo-gpu-smoke

# 正式研究配置仍是MiniArena，不能当作真实游戏训练
.\scripts\train-gpu.ps1 -Mode mappo -Output runs/my-mappo-gpu
```

也可直接调用：

```powershell
.\.venv-gpu\Scripts\python.exe -X utf8 -m hok_ai.bot_reward_training --data-cache runs/native-utility9-candidate-20261019 --output runs/my-gpu-candidate --device cuda --batch-size 1024 --epochs 12
```

输出目录必须是新目录。`scripts/setup-gpu.ps1`可验证或重建此机GPU环境；同一固定版本已就绪时不会重复安装。`scripts/verify.ps1`默认优先使用项目GPU解释器，也可用`-Python`显式指定CPU环境。

当前局内控制仍在`runs/bot-live-utilities-20261019`，本轮未重启采集器或抢占其连接。真实游戏MAPPO、完整胜负信用分配和候选独立对局评估仍是后续工作；采集器ZIP未重新打包。
