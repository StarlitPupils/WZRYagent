from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch

from .bridge import BridgeEnv, make_bridge_server
from .contracts import AgentAction, FEATURE_SCHEMA
from .env import MiniArena, scripted_actions
from .features import batch_observations
from .models import SharedPolicy
from .mumu import MuMuClient
from .runtime import MultiCampRuntime, PolicyRuntime, commands_as_actions
from .storage import Recorder, read_frames, write_json
from .training import TrainConfig, Trainer, load_policy
from .tool_telemetry import ToolRecorder, collect_tool_file, listen_tool
from .win_probability import LiveWinProbability, fit_win_model


def dump(value):
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def doctor():
    dump({"python": platform.python_version(), "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
          "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
          "feature_schema": FEATURE_SCHEMA, "environment": "mini-arena-v1 available; real simulator mapping pending"})


def demo(args):
    if args.games <= 0 or args.steps <= 0:
        raise ValueError("games and steps must be positive")
    torch.set_num_threads(2)
    output = Path(args.output)
    policy = None
    if args.checkpoint:
        policy, metadata = load_policy(Path(args.checkpoint), expected_sim="mini-arena-v1")
        runtime = PolicyRuntime(policy, metadata)
    win_model = LiveWinProbability(Path(args.win_model)) if args.win_model else None
    summary = []
    for episode in range(args.games):
        env = MiniArena(args.steps)
        frame = env.reset(args.seed+episode, f"demo-{args.seed+episode}")
        trace = output / f"{frame.match_id}.jsonl"
        with Recorder(trace, {"environment": "mini-arena-v1", "policy": args.checkpoint or "script", "seed": args.seed+episode}) as recorder:
            while not (frame.terminated or frame.truncated):
                before = frame
                status = None
                if policy:
                    commands, status = runtime.tick(frame)
                    actions = commands_as_actions(commands)
                    actions.update(scripted_actions(frame, 2))
                else:
                    actions = {**scripted_actions(frame, 1), **scripted_actions(frame, 2)}
                probability = win_model.update(frame) if win_model else {"status": "unavailable-no-trained-outcome-model"}
                frame, rewards, _, _, info = env.step(actions)
                recorder.frame(before, actions={str(k): asdict(v) for k, v in actions.items()}, rewards=rewards,
                               runtime=status, win_probability=probability)
            recorder.frame(frame)
            recorder.write({"type": "outcome", "winner": frame.winner, "terminated": frame.terminated, "truncated": frame.truncated})
        summary.append({"match_id": frame.match_id, "frames": frame.frame_id+1, "winner": frame.winner, "path": str(trace.resolve())})
    write_json(output / "summary.json", {"environment": "integration-proxy-not-hok-gameplay", "games": summary})
    dump(summary)


def replay(args):
    start = time.perf_counter()
    frames = list(read_frames(Path(args.path)))
    if not frames:
        raise ValueError("No frames found")
    dump({"frames": len(frames), "matches": sorted({f.match_id for f in frames}),
          "last_winner": frames[-1].winner, "seconds": time.perf_counter()-start, "validation": "passed"})


def benchmark(args):
    if args.iterations <= 0 or args.threads <= 0 or args.hidden < 16:
        raise ValueError("Positive iteration/thread counts and hidden >=16 required")
    torch.set_num_threads(args.threads)
    policy = SharedPolicy(args.hidden).eval()
    env = MiniArena()
    env.reset()
    batch = batch_observations(env.observations())
    hidden = policy.initial_state(5)
    timings = []
    with torch.no_grad():
        for i in range(args.iterations+10):
            start = time.perf_counter_ns()
            _, _, _, _, hidden = policy(batch, hidden, deterministic=True)
            if i >= 10:
                timings.append((time.perf_counter_ns()-start)/1e6)
    dump({"batch_size": 5, "device": "cpu", "parameters": sum(p.numel() for p in policy.parameters()),
          "iterations": len(timings), "inference_ms": {str(k): float(np.percentile(timings, k)) for k in (50, 95, 99)},
          "scope": "policy only; excludes telemetry, feature build, emulator and dispatch"})


def live(args):
    torch.set_num_threads(2)
    policy, metadata = load_policy(Path(args.checkpoint))
    with BridgeEnv(port=args.port) as env, Recorder(Path(args.output), {"mode": "bridge-live", "checkpoint": args.checkpoint}) as recorder:
        if (env.capabilities["sim_version"], env.capabilities["patch_version"]) != (metadata["sim_version"], metadata["patch_version"]):
            raise ValueError("Bridge/checkpoint simulator or patch mismatch")
        policies = {camp: (policy, metadata) for camp in env.capabilities["controlled_camps"]}
        if args.red_checkpoint:
            if 2 not in policies:
                raise ValueError("Red checkpoint requires bridge control over camp 2")
            red_policy, red_meta = load_policy(Path(args.red_checkpoint))
            if (red_meta["sim_version"], red_meta["patch_version"]) != (metadata["sim_version"], metadata["patch_version"]):
                raise ValueError("Red and blue checkpoints use different simulator/patch versions")
            policies[2] = (red_policy, red_meta)
        runtime = MultiCampRuntime(policies)
        frame = env.reset(args.seed)
        while not (frame.terminated or frame.truncated):
            commands, status = runtime.tick(frame)
            if not commands:
                env.stop()
                dump(status)
                return
            recorder.frame(frame, commands=[c.to_dict() for c in commands], runtime=status)
            frame, _, _, _, _ = env.step_commands(commands)
        recorder.frame(frame)
        dump({"status": "finished", "winner": frame.winner, "frames": frame.frame_id+1})


def main():
    parser = argparse.ArgumentParser(description="Honor AI 单机研究工程")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor")
    p = sub.add_parser("mumu-probe", help="Read MuMu version, instances and anonymous slot bindings")
    p.add_argument("--session", default="configs/mumu_room.json")
    p.add_argument("--output")
    p = sub.add_parser("mumu-capture", help="Capture emulator screen; does not decode game telemetry")
    p.add_argument("--session", default="configs/mumu_room.json")
    p.add_argument("--vmindex", type=int, required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("tool-import", help="Normalize existing tool JSON/gameData into audited observations")
    p.add_argument("path")
    p.add_argument("--vmindex", type=int, default=0)
    p.add_argument("--output", required=True)
    p = sub.add_parser("tool-collect", help="Continuously transfer an existing Android JSON export")
    p.add_argument("--session", default="configs/mumu_room.json")
    p.add_argument("--vmindex", type=int, required=True)
    p.add_argument("--remote-path", required=True)
    p.add_argument("--duration", type=float, default=10)
    p.add_argument("--interval", type=float, default=0.5)
    p.add_argument("--output", required=True)
    p = sub.add_parser("tool-listen", help="Receive gameData through a verified local TCP/UDP endpoint")
    p.add_argument("--transport", choices=("tcp", "udp"), required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--vmindex", type=int, default=0)
    p.add_argument("--duration", type=float, default=10)
    p.add_argument("--output", required=True)
    p = sub.add_parser("demo", help="Run the integration proxy; does not connect to the game")
    p.add_argument("--games", type=int, default=2)
    p.add_argument("--steps", type=int, default=160)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--output", default="runs/demo")
    p.add_argument("--checkpoint")
    p.add_argument("--win-model")
    p = sub.add_parser("train")
    p.add_argument('--device',choices=('cpu','cuda','auto'))
    p.add_argument("--config", default="configs/train.json")
    p.add_argument("--output", required=True)
    p = sub.add_parser("replay")
    p.add_argument("path")
    p = sub.add_parser("winfit")
    p.add_argument("--replay-dir", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--epochs", type=int, default=250)
    p = sub.add_parser("benchmark")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--iterations", type=int, default=100)
    p = sub.add_parser("bridge-server")
    p.add_argument("--port", type=int, default=18765)
    p.add_argument("--steps", type=int, default=160)
    p.add_argument("--both-camps", action="store_true", help="Receive ten commands per tick")
    p = sub.add_parser("live")
    p.add_argument("--port", type=int, default=18765)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=200)
    p.add_argument("--red-checkpoint")
    args = parser.parse_args()
    try:
        if args.command == "doctor":
            doctor()
        elif args.command in ("mumu-probe", "mumu-capture"):
            session = json.loads(Path(args.session).read_text(encoding="utf-8"))
            client = MuMuClient(Path(session["install_dir"]))
            if args.command == "mumu-probe":
                result = client.probe(session)
                if args.output:
                    write_json(Path(args.output), result)
            else:
                result = client.capture(args.vmindex, Path(args.output))
            dump(result)
        elif args.command == "tool-import":
            recorder = ToolRecorder(Path(args.output), args.vmindex)
            try:
                recorder.receive(Path(args.path).read_bytes())
                dump(recorder.stats())
            finally:
                recorder.close()
        elif args.command == "tool-collect":
            session = json.loads(Path(args.session).read_text(encoding="utf-8"))
            client = MuMuClient(Path(session["install_dir"]))
            dump(collect_tool_file(client, args.vmindex, args.remote_path, Path(args.output), args.duration, args.interval))
        elif args.command == "tool-listen":
            dump(listen_tool(args.transport, args.port, Path(args.output), args.vmindex, args.duration))
        elif args.command == "demo":
            demo(args)
        elif args.command == "replay":
            replay(args)
        elif args.command == "train":
            config = TrainConfig(**json.loads(Path(args.config).read_text(encoding="utf-8")))
            if args.device:config.device=args.device
            dump(Trainer(config, Path(args.output)).run())
        elif args.command == "winfit":
            paths = sorted(Path(args.replay_dir).rglob("*.jsonl"))
            dump(fit_win_model(paths, Path(args.output), args.epochs))
        elif args.command == "benchmark":
            benchmark(args)
        elif args.command == "bridge-server":
            with make_bridge_server(args.port, args.steps, (1, 2) if args.both_camps else (1,)) as server:
                print(f"MiniArena reference bridge: 127.0.0.1:{server.server_address[1]}", flush=True)
                server.serve_forever(poll_interval=0.2)
        elif args.command == "live":
            live(args)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
