"""Small mathematical controls; no dataset or pretrained weights required."""
import unittest

import torch
from torch.nn import functional as F

from .head import CachedLFA, ridge
from .text_last import TextLastLFA
from .io import restore_rng, rng_state, seed_all


class HeadTests(unittest.TestCase):
    def setUp(self):
        seed_all(7)
        self.v = torch.randn(768, 512) / 768**.5
        self.t = torch.randn(512, 512) / 512**.5
        self.w = torch.randn(7, 3)
        self.image = torch.randn(3, 12, 768)
        self.text = torch.randn(7, 12, 512)

    def test_single_key_attention_matches_projected_final_features(self):
        model = CachedLFA(self.v, self.t, self.w, 'last').eval()
        expected = F.normalize(self.image[:, -1] @ self.v, dim=-1) @ F.normalize(self.text[:, -1] @ self.t, dim=-1).t()
        torch.testing.assert_close(model.similarities(self.image, self.text), expected)
        model(self.image, self.text).sum().backward()
        for name, parameter in model.named_parameters():
            if '.Q' in name or '.K' in name:
                self.assertEqual(int(torch.count_nonzero(parameter.grad)), 0, name)

    def test_prepared_eval_and_direct_eval_match(self):
        for variant in ['full', 'last']:
            model = CachedLFA(self.v, self.t, self.w, variant).eval()
            expected = model.similarities(self.image, self.text)
            actual = model.similarities(self.image, self.text, model.prepare_text(self.text))
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_rng_restore_replays_dropout_and_order(self):
        model = CachedLFA(self.v, self.t, self.w).train()
        state = rng_state()
        order = torch.randperm(8)
        expected = model(self.image, self.text)
        restore_rng(state)
        self.assertTrue(torch.equal(order, torch.randperm(8)))
        torch.testing.assert_close(model(self.image, self.text), expected, rtol=0, atol=0)

    def test_text_last_restricts_only_text(self):
        model = TextLastLFA(self.v, self.t, self.w).eval()
        reference = CachedLFA(self.v, self.t, self.w).eval()
        reference.load_state_dict(model.state_dict())
        expected = reference(self.image, self.text[:, -1:])
        torch.testing.assert_close(model(self.image, self.text), expected, rtol=0, atol=0)
        altered = self.image.clone()
        altered[:, :-1] += 2
        self.assertFalse(torch.equal(model(altered, self.text), expected))

    def test_ridge_matches_augmented_least_squares(self):
        R = torch.randn(20, 7)
        y = torch.arange(20) % 3
        w, residual = ridge(R, y, 3, .1)
        augmented = torch.cat([R.double(), .1**.5 * torch.eye(7, dtype=torch.float64)])
        targets = torch.cat([F.one_hot(y, 3).double(), torch.zeros(7, 3, dtype=torch.float64)])
        expected = torch.linalg.lstsq(augmented, targets).solution
        torch.testing.assert_close(w.double(), expected, rtol=1e-5, atol=1e-6)
        self.assertLess(residual, 1e-5)


if __name__ == '__main__':
    unittest.main()
