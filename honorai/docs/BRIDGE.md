# 本机状态与动作桥接协议

V1 用换行分隔的 UTF-8 JSON 在 `127.0.0.1:18765` 上通信，每条消息上限 8 MiB。它适用于接入和调试；蓝图建议的共享内存/二进制高频数据面尚待真实数据吞吐测量后实施。每条请求包含递增 `id` 和 `op`，响应返回相同 `id`、`ok`、`result` 或 `error`。

```json
{"id":1,"op":"hello"}
```

```json
{"id":1,"ok":true,"result":{"protocol":"honor-ai-local-rpc-v1","schema_version":1,"sim_version":"your-research-sim-v1","patch_version":"your-patch","controlled_camps":[1],"red_policy_api":false,"clock":"same-host-monotonic-ns","reward_config_hash":"sha256-of-reward-config","training_data_version":"source-and-schema-version"}}
```

`reset` 请求提供 `seed` 和可选 `match_id`。响应 `result.frame` 为 GameFrame。`health` 返回连接/采集/执行状态。`stop` 必须释放所有保持中的输入，且可重复调用。

`step` 请求包含 `commands` 数组。每个被控英雄恰好一个命令。动作完全基于 `source_frame_id`，Executor 必须校验整个 batch 再执行。

```json
{
  "id":3,
  "op":"step",
  "commands":[
    {
      "match_id":"example-match",
      "agent_id":1,
      "source_frame_id":12,
      "seq_id":61,
      "deadline_ns":123456789000000,
      "action":{"macro":1,"what":1,"target":0,"direction":0},
      "target_entity_id":0,
      "hold_ms":100.0
    }
  ]
}
```

上例只展示一名英雄的结构；实际需五条。deadline 示例是占位数值，实际由主机 `time.monotonic_ns()` 生成。此协议仅支持同一台电脑的时钟；Android 的 monotonic 时间不能直接拿来比较。客户端在收到 frame 时标记主机接收时间，将请求到响应耗时保守地计入 source_age_ms。

`step` 响应包含 `frame`、以 entity_id 为键的 `rewards`、`info`；终止与截断写在 frame。只有真实获知胜负时才给 winner，1 为蓝胜、2 为红胜、0 为平局；截断不产生胜负标签。真实 Adapter 必须声明自己的 reward_config_hash。

GameFrame 完整样例见 `examples/game_frame.json`，字段定义以 `hok_ai/contracts.py` 为准：

| 字段 | 约束 |
|---|---|
| schema_version | 当前为 1 |
| match_id/frame_id | 每局唯一标识；同局 frame_id 严格递增 |
| monotonic_ns/game_time_s | 采集源时间；同局不倒退 |
| sim_version/patch_version | 模型注册和运行时强制匹配 |
| map_size | x/z 的正方形坐标域；坐标必须在 [0,map_size] 内 |
| source_age_ms | 采集源已知延迟，未知时需测量，不能随意当作 0 |
| heroes/entities | 英雄与其他单位；entity_id 全局唯一，英雄每阵营的 role_id 唯一 |
| visible_to | 允许看见此实体的阵营列表；不得把屏幕绘制开关当作视野 |
| skill_cd_s | 五个已经确认语义的规范槽，以秒为单位 |
| skill_valid | 未知或未验证槽必须为 false |
| skill_targets | enemy/ally/self/direction/unknown |
| attack_range/skill_ranges | 与 x/z 一致的世界单位，由实际英雄规则提供 |
| valid | 状态是否通过源头一致性校验 |

Entity.hero_id 为 1–8191 的英雄标识，0 保留给非英雄。role_id 按对抗、打野、中路、发育、游走依次为 0–4。暂未建模的技能连段、施法状态、弹道、障碍和装备不能被视为已识别能力，接入时需补充规则和特征版本。

动作编号为 `NOOP=0 MOVE=1 ATTACK=2 SKILL_1=3 SKILL_2=4 SKILL_3=5 SKILL_4=6 SUMMONER=7 RECALL=8`。target 是当前 Observation 表的槽位，0 表示无实体目标。跨进程执行时以 target_entity_id 再校验身份，不能只使用可能变化的数组下标。方向 0 表示 +x，4 表示 +z，8 表示 -x，12 表示 -z。

真实执行后端必须独立实现命令过期和输入释放：超过 deadline 不执行；断线、停止、异常时释放输入；保持时间最长 150 ms。仅在 Python 推理进程中设置 watchdog 无法替代执行端的释放能力。参考服务没有保持中的设备输入，已测试连接、过期、乱序、整局和截断语义。

桥接训练支持 controlled_camps=[1] 和 [1,2]。双方控制模式每帧恰好十条命令，训练端分别为蓝方当前策略和红方当前/历史策略推理。参考服务使用 `bridge-server --both-camps` 启用。实时推理可用 `live --red-checkpoint ...` 为红方选择不同检查点，双方各自持有独立循环状态。MuMu 的动作映射和真实数据入口仍需接入；十人 RPC 测试通过不代表十账号房间已经自动运行。

未知的 `gameData` 字段不会自动推断为 GameFrame。其原始接收和标准化观察入口见 [工具数据接入](TOOL_TELEMETRY.md)。
