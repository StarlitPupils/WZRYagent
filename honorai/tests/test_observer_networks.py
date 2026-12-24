import unittest
import torch
from hok_ai.observer_networks import InteractionObserverPolicy, SCALED_SCHEMA
from hok_ai.bot_observer_training import ObserverPolicy, policy_from_checkpoint


class ObserverNetworkTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2); torch.manual_seed(1)
        self.model = InteractionObserverPolicy().eval()
        self.x = torch.randn(2, 3, 144)
        self.roles = torch.tensor([[0, 166], [5, 110]])
        self.players = torch.randn(2, 3, 10, 16)
        self.mask = torch.ones(2, 3, 10, dtype=torch.bool)

    def test_player_order_and_unreadable_payload_do_not_change_prediction(self):
        self.mask[:, :, 2] = False
        with torch.no_grad():
            a = self.model(self.x, self.roles, self.players, self.mask)
            changed = self.players.clone(); changed[:, :, 2] = float('nan')
            b = self.model(self.x, self.roles, changed, self.mask)
            order = torch.randperm(10)
            c = self.model(self.x, self.roles, changed[:, :, order], self.mask[:, :, order])
        for first, second, permuted in zip(a, b, c):
            torch.testing.assert_close(first, second)
            torch.testing.assert_close(first, permuted, atol=2e-6, rtol=2e-5)

    def test_no_players_is_finite_and_backward_updates(self):
        output = self.model(self.x, self.roles, self.players, torch.zeros_like(self.mask))
        self.assertEqual([t.shape[-1] for t in output], [17, 7, 7, 3])
        self.assertTrue(all(torch.isfinite(t).all() for t in output))
        sum(t.square().mean() for t in output).backward()
        self.assertGreater(float(self.model.temporal.weight_ih_l0.grad.abs().sum()), 0)

    def test_checkpoint_roundtrip_and_legacy_exact_layout(self):
        for model, schema, architecture in [(self.model, SCALED_SCHEMA, 'interaction-medium'),
                                            (ObserverPolicy(), 'native-observer-temporal-policy-v3', 'legacy')]:
            restored = policy_from_checkpoint(dict(schema=schema, architecture=architecture,
                teacher_hero_ids=model.teacher_hero_ids.tolist(), model=model.state_dict()))
            self.assertTrue(all(torch.equal(t, restored.state_dict()[k]) for k, t in model.state_dict().items()))
        with self.assertRaises(ValueError):
            policy_from_checkpoint(dict(schema=SCALED_SCHEMA, architecture='legacy'))

    def test_presets_are_bounded(self):
        with self.assertRaises(ValueError): InteractionObserverPolicy(architecture='unbounded')
