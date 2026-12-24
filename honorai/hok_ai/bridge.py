from __future__ import annotations

from dataclasses import asdict
import json
import hashlib
import socket
import socketserver
import threading
import time

from .contracts import ActionCommand, AgentAction, FrameNormalizer, GameFrame
from .env import MiniArena, scripted_actions
from .features import build_observation
from .runtime import CommandGuard, frame_age_ms

MAX_MESSAGE = 8 * 1024 * 1024
PROTOCOL = "honor-ai-local-rpc-v1"


class BridgeEnv:
    """Local request/response client for a separately owned simulator executor."""

    def __init__(self, host="127.0.0.1", port=18765, timeout=2.0):
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("V1 bridge only supports the local host monotonic clock")
        self.socket = socket.create_connection((host, port), timeout)
        self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.stream = self.socket.makefile("rwb")
        self.sequence = 0
        self.normalizer = FrameNormalizer()
        self.frame = None
        try:
            self.capabilities = self.request("hello")
            if self.capabilities["protocol"] != PROTOCOL:
                raise ValueError("Bridge protocol mismatch")
        except Exception:
            self.close()
            raise

    def request(self, operation: str, **parameters):
        self.sequence += 1
        request = {"id": self.sequence, "op": operation, **parameters}
        self.stream.write(json.dumps(request, allow_nan=False).encode()+b"\n")
        self.stream.flush()
        line = self.stream.readline(MAX_MESSAGE+1)
        if not line or len(line) > MAX_MESSAGE:
            raise ConnectionError("Bridge disconnected or message too large")
        reply = json.loads(line)
        if reply.get("id") != self.sequence:
            raise ConnectionError("RPC response sequence mismatch")
        if not reply.get("ok"):
            raise RuntimeError(reply.get("error", "Unknown bridge error"))
        return reply["result"]

    def _accept(self, value, elapsed_ms):
        frame = GameFrame.from_dict(value, received_now=True)
        # Conservative local transport age; never compare Android's clock with Windows'.
        frame.source_age_ms += elapsed_ms
        self.frame = self.normalizer.accept(frame)
        return self.frame

    def reset(self, seed=0, match_id=None):
        start = time.monotonic_ns()
        value = self.request("reset", seed=seed, match_id=match_id)
        return self._accept(value["frame"], (time.monotonic_ns()-start)/1e6)

    def observations(self, camp=1):
        return [build_observation(self.frame, e.entity_id) for e in
                sorted(self.frame.heroes, key=lambda e: e.role_id) if e.camp == camp]

    def step(self, actions: dict[int, AgentAction]):
        if self.frame is None:
            raise RuntimeError("reset is required")
        if frame_age_ms(self.frame) > 150:
            self.stop()
            raise RuntimeError("Training observation exceeded 150 ms; executor stopped")
        controlled = self.capabilities["controlled_camps"]
        expected = {h.entity_id for h in self.frame.heroes if h.camp in controlled}
        if set(actions) != expected:
            raise ValueError("Action IDs do not match bridge controlled heroes")
        commands = []
        guard = CommandGuard()
        now = time.monotonic_ns()
        for entity_id, action in actions.items():
            obs = build_observation(self.frame, entity_id)
            target = obs.entity_ids[action.target-1] if action.target else 0
            command = ActionCommand(self.frame.match_id, entity_id, self.frame.frame_id,
                                    self.frame.frame_id*10+len(commands)+1, now+120_000_000, action, target)
            guard.validate(self.frame, command, obs, now)
            commands.append(command)
        return self.step_commands(commands)

    def step_commands(self, commands: list[ActionCommand]):
        start = time.monotonic_ns()
        value = self.request("step", commands=[c.to_dict() for c in commands])
        frame = self._accept(value["frame"], (time.monotonic_ns()-start)/1e6)
        return frame, {int(k): v for k, v in value["rewards"].items()}, frame.terminated, frame.truncated, value["info"]

    def stop(self):
        return self.request("stop")

    def close(self):
        try:
            self.stream.close()
        finally:
            self.socket.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        try:
            self.stop()
        except (OSError, ValueError, RuntimeError, ConnectionError):
            pass
        self.close()


def make_bridge_server(port: int = 18765, max_steps: int = 160, controlled_camps=(1,)):
    """Reference server for MiniArena; substitute a real backend only after mapping.

    Each connection owns one sandbox. A session never controls unrelated clients.
    """

    controlled_camps = tuple(sorted(controlled_camps))
    if controlled_camps not in ((1,), (1, 2)):
        raise ValueError("Controlled camps must be (1,) or (1, 2)")

    class Handler(socketserver.StreamRequestHandler):
        def setup(self):
            super().setup()
            self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.env = MiniArena(max_steps)
            self.guard = CommandGuard()
            self.stopped = True

        def handle(self):
            while True:
                line = self.rfile.readline(MAX_MESSAGE+1)
                if not line:
                    return
                if len(line) > MAX_MESSAGE:
                    return
                request = {}
                try:
                    request = json.loads(line)
                    result = self.dispatch(request)
                    reply = {"id": request["id"], "ok": True, "result": result}
                except (ValueError, KeyError, TypeError, RuntimeError) as exc:
                    self.stopped = True
                    reply = {"id": request.get("id"), "ok": False, "error": str(exc)}
                self.wfile.write(json.dumps(reply, allow_nan=False).encode()+b"\n")
                self.wfile.flush()

        def dispatch(self, request):
            op = request["op"]
            if op == "hello":
                return {"protocol": PROTOCOL, "schema_version": 1, "sim_version": "mini-arena-v1",
                        "patch_version": "mini-patch-v1", "controlled_camps": list(controlled_camps),
                        "red_policy_api": 2 in controlled_camps,
                        "environment": "integration-proxy", "clock": "same-host-monotonic-ns",
                        "reward_config_hash": hashlib.sha256(b"mini-terminal-hp-role-v1").hexdigest(),
                        "training_data_version": "mini-generated-v1",
                        "public_operations": ["hello", "reset", "step", "health", "stop"]}
            if op == "health":
                return {"stopped": self.stopped, "frame_id": self.env.frame.frame_id if self.env.frame else None}
            if op == "stop":
                self.stopped = True
                return {"stopped": True}
            if op == "reset":
                self.guard = CommandGuard()
                frame = self.env.reset(int(request.get("seed", 0)), request.get("match_id"))
                self.stopped = False
                return {"frame": frame.to_dict()}
            if op == "step":
                if self.stopped or self.env.frame is None:
                    raise RuntimeError("Reset is required before stepping")
                frame = self.env.frame
                commands = [ActionCommand(**{**c, "action": AgentAction(**c["action"])}) for c in request["commands"]]
                expected = {h.entity_id for h in frame.heroes if h.camp in controlled_camps}
                if len(commands) != len(expected) or {c.agent_id for c in commands} != expected:
                    raise ValueError("Exactly one command per controlled hero required")
                # Validate the entire batch before mutating the simulation.
                now = time.monotonic_ns()
                for command in commands:
                    self.guard.validate(frame, command, build_observation(frame, command.agent_id), now)
                actions = {c.agent_id: c.action for c in commands}
                for camp in (1, 2):
                    if camp not in controlled_camps:
                        actions.update(scripted_actions(frame, camp))
                result, rewards, _, _, info = self.env.step(actions)
                info.pop("training_global_state", None)
                return {"frame": result.to_dict(), "rewards": rewards, "info": info}
            raise ValueError(f"Unsupported operation: {op}")

    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    return Server(("127.0.0.1", port), Handler)
