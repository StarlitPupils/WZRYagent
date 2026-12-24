from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import threading
import unittest

import torch

from hok_ai.bridge import BridgeEnv, make_bridge_server
from hok_ai.models import SharedPolicy
from hok_ai.mumu import Instance, parse_instances, validate_session
from hok_ai.runtime import MultiCampRuntime
from hok_ai.training import TrainConfig, Trainer, load_policy


class RoomIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_ten_commands_use_independent_team_states_and_complete_episode(self):
        server = make_bridge_server(0, max_steps=4, controlled_camps=(1, 2))
        worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        worker.start()
        try:
            policy = SharedPolicy(32)
            metadata = {"sim_version": "mini-arena-v1", "patch_version": "mini-patch-v1"}
            runtime = MultiCampRuntime({1: (policy, metadata), 2: (policy, metadata)})
            with BridgeEnv(port=server.server_address[1]) as env:
                self.assertEqual(env.capabilities["controlled_camps"], [1, 2])
                frame = env.reset(13)
                while not frame.terminated:
                    commands, status = runtime.tick(frame)
                    self.assertEqual(len(commands), 10)
                    self.assertEqual(len({c.agent_id for c in commands}), 10)
                    self.assertNotEqual(runtime.teams[1].hidden.data_ptr(), runtime.teams[2].hidden.data_ptr())
                    frame, _, _, _, info = env.step_commands(commands)
                    self.assertEqual(info["illegal_actions"], 0)
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=2)

    def test_bridge_self_play_records_ten_actions_and_trains_blue_against_snapshot(self):
        server = make_bridge_server(0, max_steps=4, controlled_camps=(1, 2))
        worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        worker.start()
        try:
            with tempfile.TemporaryDirectory() as temp:
                config = TrainConfig(generations=1, collect_games=1, eval_games=2, max_steps=4,
                                     hidden_size=32, epochs=1, sequence_length=2, backend="bridge",
                                     bridge_port=server.server_address[1])
                trainer = Trainer(config, Path(temp))
                self.assertTrue(trainer.symmetric_self_play)
                rows, _ = trainer.collect(1, 0, "mappo")
                self.assertEqual(len(rows), 4)
                self.assertGreater(trainer.update([rows], "mappo")["updates"], 0)
                _, meta = load_policy(trainer.save(1, "mappo"))
                self.assertEqual(meta["controlled_camps"], [1, 2])
                replay = next((Path(temp)/"replay").glob("*.jsonl"))
                records = [json.loads(line) for line in replay.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(next(row for row in records if "actions" in row)["actions"]), 10)
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=2)

    def test_anonymous_bindings_cannot_reuse_one_instance_for_two_accounts(self):
        config = json.loads((Path(__file__).resolve().parents[1]/"configs/mumu_room.json").read_text(encoding="utf-8"))
        inventory = [Instance(i, f"VM-{i}", "15.0", True, True, "127.0.0.1", 16384+i*32) for i in range(10)]
        self.assertFalse(validate_session(config, inventory)["bindings_ready"])
        for index, slot in enumerate(config["agents"]):
            slot["vm_index"] = index
        self.assertTrue(validate_session(config, inventory, require_bound=True)["bindings_ready"])
        self.assertFalse(validate_session(config, inventory, require_bound=True)["game_control_ready"])
        config["agents"][1]["vm_index"] = config["agents"][0]["vm_index"]
        with self.assertRaises(ValueError):
            validate_session(config, inventory, require_bound=True)

    def test_missing_or_remote_adb_endpoint_is_not_guessed(self):
        instances = parse_instances({"0": {"index": "0", "is_android_started": False}})
        with self.assertRaises(ValueError):
            _ = instances[0].serial
        with self.assertRaises(ValueError):
            _ = Instance(0, "remote", "15", True, True, "192.168.1.3", 16384).serial


if __name__ == "__main__":
    unittest.main()
