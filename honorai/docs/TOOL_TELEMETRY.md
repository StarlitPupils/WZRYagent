# 现有工具的数据传输与整合

用户已指定复用工具解析能力，自动传输和整合由工程实现。已提供 Android JSON 自动拉取、TCP/UDP 本地接收、TCP 分包与粘包处理、数据校验、历史去重和 JSONL 归档。尚未取得正在运行的工具输出，因此当前接收模块与真实发送端尚未完成连通验证。

## 已定位的输出

| 输出 | 已确认的信息 | 当前处理 |
|---|---|---|
| `gameData` | 静态代码构造 `gameData` 前缀、11 整数字段记录、`==`、`[==][==]` 和 `---` 分隔，随后存在长度计算与四参数输出调用 | 接收、拆包、保存未映射记录；字段语义与端点待实测 |
| `completed_draw_frames` | schema=1、250ms bucket、capacity=160；entries 中包含 ms、generation、self 和 heroes | 提取身份、阵营、HP、xyz，保留来源时间和质量状态 |
| `/data/local/tmp/devil_skill_snap.json` | enabled/replay/ready/enemies/frames/skills 等技能吸附诊断 | 作为诊断事件接收，不视为完整英雄状态流 |

证据来自原有 `analysis/annotated/00943ff0_serialize_completed_draw_frames.asm`、`00957e00_serialize_hero_state.asm` 和主循环。`gameData` 构造位于保护后映像地址 `0x1122a7c` 附近，输出调用位于 `0x1122ca4`；技能诊断文件写出位于 `0x1136758` 附近。这些地址属于工具映像，不是游戏对象地址。当前没有修改工具或将这些地址作为运行时采集接口。

`mini_drawn`/`mini_projected` 表示绘制与投影，不能直接解释为游戏视野。11 整数字段记录可能包含显示坐标，不能直接当成世界坐标。completed_draw_frames 中的 ms 与主机时钟也没有完成对齐。

因此入口输出为 `tool_observation`，明确保存 `source_age_ms=null` 和 `control_ready=false`，直至坐标、视野、时钟、技能与质量规则得到验证。它们不会被自动当成有效 GameFrame 输入 Actor。工具已经能解析数据，不等于静态诊断格式已经具备所有在线策略输入。

## 命令

导入已经存在的原始工具数据：

```powershell
python -m hok_ai tool-import path/to/export.json --vmindex 0 --output runs/tool-import.jsonl
```

持续拉取模拟器内已存在的 JSON 输出：

```powershell
python -m hok_ai tool-collect --vmindex 0 --remote-path /data/local/tmp/devil_skill_snap.json --duration 10 --output runs/tool-diagnostics.jsonl
```

此示例只用于验证技能诊断文件的传输；文件必须由工具实际生成。工程不会假定开启技能诊断能导出完整对局状态，也不会自动启动工具的其他功能。

在已确认转发关系及端口后接收 gameData：

```powershell
python -m hok_ai tool-listen --transport tcp --port 18766 --vmindex 0 --duration 30 --output runs/tool-stream.jsonl
```

18766 是接收器示例端口，不是已经发现的工具端口。UDP 接收使用 `--transport udp`。接收器仅绑定主机 127.0.0.1；Android 侧的连接/转发方式需依据实际发送目标配置。TCP 会等待下一个前缀或连接 EOF 后才提交完整记录，不会把单次 recv 当作一帧。非法数据、半截 JSON 和超限报文不会进入有效观察。

## 当前实机发现

- MuMu 管理器报告 6.8.7.0；实例 0 运行 Android 15，管理器返回 ADB 地址 127.0.0.1:16384。
- 已通过公开 ADB 接口连通；王者荣耀应用版本为 12.1.1.1。
- 当前只发现 1 个模拟器实例。十账号能力由用户确认，十实例绑定尚未完成。
- 查询时 `/data/local/tmp` 为空，未发现上述诊断文件。尚未确认工具部署路径或启动方式。

工程接下来的实际步骤是确认工具运行入口，采集它真实产生的首批数据，再完成端点、字段和时钟映射，并将通过校验的字段接到 GameFrame。若工具需要人工激活，应在模拟器本地完成，无需把卡密或账号密码写入工程配置。
