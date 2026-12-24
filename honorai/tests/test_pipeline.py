from __future__ import annotations

from dataclasses import asdict
import copy
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

import numpy as np
import torch

from hok_ai.bridge import BridgeEnv, make_bridge_server
from hok_ai.contracts import ActionCommand, AgentAction, FEATURE_SCHEMA, FrameError, FrameNormalizer, GameFrame, What
from hok_ai.env import MiniArena, scripted_actions
from hok_ai.features import batch_observations, build_observation, global_features
from hok_ai.models import SharedPolicy, masked_distribution
from hok_ai.runtime import CommandGuard, PolicyRuntime
from hok_ai.storage import Recorder, read_frames
from hok_ai.training import TrainConfig, Trainer, gae, load_policy
from hok_ai.win_probability import probability_metrics, split_matches, fit_win_model, LiveWinProbability


class ContractsTests(unittest.TestCase):
    def test_rejects_bad_health_clock_identity_and_cooldowns(self):
        frame = MiniArena().reset()
        for mutate in (
            lambda f: setattr(f.heroes[0], "hp", float("nan")),
            lambda f: setattr(f.heroes[0], "hp", 1000),
            lambda f: setattr(f.heroes[0], "x", -1),
            lambda f: setattr(f.heroes[0], "skill_cd_s", [-1]*5),
            lambda f: setattr(f.heroes[0], "skill_valid", [True]),
            lambda f: setattr(f.heroes[1], "entity_id", f.heroes[0].entity_id),
            lambda f: setattr(f.heroes[1], "role_id", f.heroes[0].role_id),
        ):
            bad = copy.deepcopy(frame)
            mutate(bad)
            with self.assertRaises(FrameError):
                FrameNormalizer().accept(bad)
        normalizer = FrameNormalizer()
        normalizer.accept(frame)
        with self.assertRaises(FrameError):
            normalizer.accept(copy.deepcopy(frame))
        later = copy.deepcopy(frame)
        later.frame_id += 1
        later.game_time_s = -1
        with self.assertRaises(FrameError):
            normalizer.accept(later)

    def test_replay_roundtrip_and_deterministic_simulation(self):
        a, b = MiniArena(12), MiniArena(12)
        fa, fb = a.reset(17), b.reset(17)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"replay.jsonl"
            expected = []
            with Recorder(path, {"seed": 17}) as recorder:
                for _ in range(12):
                    expected.append(fa.to_dict())
                    recorder.frame(fa)
                    actions = {**scripted_actions(fa, 1), **scripted_actions(fa, 2)}
                    fa, *_ = a.step(actions)
                    fb, *_ = b.step(actions)
                    xa, xb = fa.to_dict(), fb.to_dict()
                    for field in ("monotonic_ns", "received_ns"):
                        xa.pop(field)
                        xb.pop(field)
                    self.assertEqual(xa, xb)
            self.assertEqual([f.to_dict() for f in read_frames(path)], expected)
            with self.assertRaises(FileExistsError):
                Recorder(path, {})


class InformationTests(unittest.TestCase):
    def test_hidden_enemy_never_changes_actor_tensor_but_changes_critic(self):
        frame = MiniArena().reset(8)
        for entity in frame.heroes[5:]:
            entity.visible_to = [2]
        before = build_observation(frame, 1)
        global_before = global_features(frame, 1)
        frame.heroes[5].x = 1
        frame.heroes[5].hp = 17
        frame.heroes[5].skill_cd_s = [900]*5
        after = build_observation(frame, 1)
        for field in ("scalar", "entities", "hero_ids", "entity_mask", "grid", "what_mask", "target_mask"):
            np.testing.assert_array_equal(getattr(before, field), getattr(after, field))
        self.assertEqual(before.entity_ids, after.entity_ids)
        self.assertFalse(np.array_equal(global_before, global_features(frame, 1)))

    def test_cooldown_visibility_and_dead_action_masks(self):
        frame = MiniArena().reset()
        hero, enemy = frame.heroes[0], frame.heroes[5]
        enemy.x, enemy.z, enemy.visible_to = hero.x+1, hero.z, [1, 2]
        obs = build_observation(frame, hero.entity_id)
        self.assertTrue(obs.what_mask[What.ATTACK])
        enemy.source_age_ms = 200
        obs = build_observation(frame, hero.entity_id)
        self.assertFalse(obs.what_mask[What.ATTACK])
        hero.skill_cd_s = [12]*5
        hero.can_attack = False
        obs = build_observation(frame, hero.entity_id)
        self.assertFalse(obs.what_mask[3:8].any())
        hero.alive, hero.hp = False, 0
        obs = build_observation(frame, hero.entity_id)
        self.assertEqual(np.flatnonzero(obs.what_mask).tolist(), [What.NOOP])

    def test_entity_input_order_does_not_change_actor(self):
        frame = MiniArena().reset()
        before = build_observation(frame, 1)
        frame.heroes.reverse()
        frame.entities.reverse()
        after = build_observation(frame, 1)
        np.testing.assert_array_equal(before.entities, after.entities)
        self.assertEqual(before.entity_ids, after.entity_ids)


class LearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_masked_sampling_and_recomputed_joint_log_probability(self):
        env = MiniArena()
        env.reset()
        observations = env.observations()
        batch = batch_observations(observations)
        policy = SharedPolicy(32)
        hidden = policy.initial_state(5)
        for _ in range(20):
            actions, logp, _, _, next_hidden = policy(batch, hidden)
            self.assertTrue(all(o.legal(AgentAction(*a)) for o, a in zip(observations, actions.tolist())))
            _, recomputed, _, _, _ = policy(batch, hidden, actions)
            torch.testing.assert_close(logp, recomputed)
            self.assertEqual(tuple(next_hidden.shape), (5, 32))
        with self.assertRaises(ValueError):
            masked_distribution(torch.zeros(1, 2), torch.zeros(1, 2, dtype=torch.bool))

    def test_gae_bootstraps_truncation_but_not_terminal(self):
        rewards = torch.tensor([[1.0], [2.0]])
        values = torch.zeros_like(rewards)
        advantage, _ = gae(rewards, values, torch.tensor([10.0]), True, 0.5, 1)
        torch.testing.assert_close(advantage, torch.tensor([[2.0], [2.0]]))
        advantage, _ = gae(rewards, values, torch.tensor([10.0]), False, 0.5, 1)
        torch.testing.assert_close(advantage, torch.tensor([[4.5], [7.0]]))

    def test_mappo_and_ippo_update_recurrent_parameters_and_save_load(self):
        for algorithm in ("mappo", "ippo"):
            with tempfile.TemporaryDirectory() as temp:
                trainer = Trainer(TrainConfig(generations=1, collect_games=1, eval_games=2, max_steps=6,
                                              hidden_size=32, epochs=1, sequence_length=3, algorithm=algorithm), Path(temp))
                before = trainer.policy.gru.weight_hh.detach().clone()
                rows, _ = trainer.collect(1, 0, algorithm)
                report = trainer.update([rows], algorithm)
                self.assertGreater(report["updates"], 0)
                self.assertFalse(torch.equal(before, trainer.policy.gru.weight_hh))
                checkpoint = trainer.save(1, algorithm)
                loaded, _ = load_policy(checkpoint)
                for key, value in loaded.state_dict().items():
                    torch.testing.assert_close(value, trainer.policy.state_dict()[key])
                with self.assertRaises(ValueError):
                    load_policy(checkpoint, expected_sim="real-game")


class RuntimeTests(unittest.TestCase):
    def runtime(self):
        return PolicyRuntime(SharedPolicy(32), {"sim_version": "mini-arena-v1", "patch_version": "mini-patch-v1"})

    def test_stale_frames_degrade_and_stop(self):
        for age in (160, 310, 510):
            runtime = self.runtime()
            frame = MiniArena().reset()
            frame.source_age_ms = age
            frame.received_ns = time.monotonic_ns()
            commands, status = runtime.tick(frame)
            if age > 500:
                self.assertEqual(commands, [])
                self.assertTrue(runtime.stopped)
            elif age > 300:
                self.assertTrue(all(c.action.what == What.NOOP for c in commands))
            else:
                self.assertTrue(all(c.action.what in (What.NOOP, What.MOVE) for c in commands))

    def test_guard_rejects_replay_expired_wrong_agent_and_target(self):
        frame = MiniArena().reset()
        obs = build_observation(frame, 1)
        now = time.monotonic_ns()
        command = ActionCommand(frame.match_id, 1, frame.frame_id, 1, now+100_000_000, AgentAction())
        guard = CommandGuard()
        guard.validate(frame, command, obs, now)
        with self.assertRaises(ValueError):
            guard.validate(frame, command, obs, now)
        for field, value in (("deadline_ns", now-1), ("agent_id", 2), ("target_entity_id", 9), ("source_frame_id", 99)):
            bad = copy.deepcopy(command)
            setattr(bad, field, value)
            with self.assertRaises(ValueError):
                CommandGuard().validate(frame, bad, obs, now)

    def test_local_bridge_runs_full_episode_and_stop(self):
        server = make_bridge_server(0, max_steps=5)
        worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        worker.start()
        try:
            runtime = self.runtime()
            with BridgeEnv(port=server.server_address[1]) as bridge:
                frame = bridge.reset(12)
                while not frame.terminated:
                    commands, _ = runtime.tick(frame)
                    self.assertEqual(len(commands), 5)
                    frame, _, _, _, info = bridge.step_commands(commands)
                    self.assertEqual(info["illegal_actions"], 0)
                self.assertTrue(bridge.stop()["stopped"])
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=2)

    def test_training_over_local_bridge_labels_cooperative_mode(self):
        server = make_bridge_server(0, max_steps=5)
        worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        worker.start()
        try:
            with tempfile.TemporaryDirectory() as temp:
                config = TrainConfig(generations=1, collect_games=1, eval_games=2, max_steps=3,
                                     hidden_size=32, epochs=1, sequence_length=2, backend="bridge",
                                     bridge_port=server.server_address[1])
                trainer = Trainer(config, Path(temp))
                rows, winner = trainer.collect(1, 0, "mappo")
                self.assertIsNone(winner)  # Explicit truncation cannot fabricate a win/loss.
                self.assertEqual(len(rows), 3)
                self.assertGreater(trainer.update([rows], "mappo")["updates"], 0)
                _, meta = load_policy(trainer.save(1, "mappo"))
                self.assertFalse(meta["symmetric_self_play"])
                report = trainer.evaluate()
                self.assertEqual(report["incomplete_games"], 2)
                self.assertEqual(report["games"], 0)
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=2)


class WinProbabilityTests(unittest.TestCase):
    def test_match_splits_are_disjoint_and_metrics_correct(self):
        split = split_matches([f"match-{i}" for i in range(30)])
        sets = [set(v) for v in split.values()]
        self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
        metrics = probability_metrics(np.array([0.5, 0.5]), np.array([0, 1]))
        self.assertAlmostEqual(metrics["brier"], 0.25)
        self.assertAlmostEqual(metrics["log_loss"], np.log(2))

    def test_outcome_fit_calibration_and_match_reset(self):
        # Synthetic outcomes intentionally test mechanics, not predictive skill.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = []
            for index in range(24):
                env = MiniArena()
                frame = env.reset(index, f"sample-{index}")
                frame.heroes[0].hp = 20 if index % 2 else 90
                path = root/f"game-{index}.jsonl"
                with Recorder(path, {}) as recorder:
                    recorder.frame(frame)
                    final = copy.deepcopy(frame)
                    final.frame_id += 1
                    final.game_time_s += 1
                    final.monotonic_ns += 1
                    final.terminated = True
                    final.winner = 2 if index % 2 else 1
                    recorder.frame(final)
                paths.append(path)
            model_path = root/"win.pt"
            report = fit_win_model(paths, model_path, epochs=30)
            self.assertFalse(report["validated"])
            model = LiveWinProbability(model_path)
            value = model.update(env.reset(50, "new-match"))
            self.assertGreaterEqual(value["blue_win_probability"], 0)
            self.assertLessEqual(value["blue_win_probability"], 1)
            self.assertEqual(value["trend_window_s"], 0)


if __name__ == "__main__":
    unittest.main()
