import unittest
from .deep import forward
from .model import compose, run, step, split
from unittest.mock import patch
import torch as t


class Checks(unittest.TestCase):
    def test_split(self):
        for task in ("digits", "spiral", "shell"):
            for seed in [*range(101, 106), *range(201, 206)]:
                x, _, _, idx = split(task, seed)
                self.assertEqual(
                    sorted(i for group in idx for i in group), list(range(len(x)))
                )

    def test_shared_block(self):
        x = t.ones(2, 4)
        layers = [(t.eye(4), t.zeros(4)) for _ in range(3)]
        with patch("ard6.deep.F.linear", wraps=t.nn.functional.linear) as linear:
            logits = forward(dict(layers=layers, calls=3), x)
            self.assertEqual(linear.call_count, 5)
            for call in linear.call_args_list[1:4]:
                self.assertIs(call.args[1], layers[1][0])
        t.testing.assert_close(logits, x * 1.25**3)

    def test_step_specific_bias_keeps_shared_matrix(self):
        x = t.ones(2, 4)
        weight = t.eye(4)
        layers = [(weight, None)] * 3
        biases = t.arange(3, dtype=t.float32)[:, None].expand(3, 4)
        expected = x
        for bias in biases:
            expected = 1.25 * expected + 0.25 * bias
        with patch("ard6.deep.F.linear", wraps=t.nn.functional.linear) as linear:
            logits = forward(dict(layers=layers, calls=3, step_biases=biases), x)
            self.assertEqual(linear.call_count, 5)
            for call, bias in zip(linear.call_args_list[1:4], biases):
                self.assertIs(call.args[1], weight)
                t.testing.assert_close(call.args[2], bias)
        t.testing.assert_close(logits, expected)

    def test_composition(self):
        t.manual_seed(4)
        x = t.randn(20, 32)
        B = (t.randn(4, 32, 32) * 0.1, t.randn(4, 32))
        p = dict(
            input=(t.eye(32), t.zeros(32)),
            P=t.eye(32),
            end=(t.eye(32), t.zeros(32)),
            R=(t.randn(16, 32), t.randn(16)),
        )
        with patch("ard6.model.step", wraps=step) as fn:
            y = run(dict(p, mode="sequence", bank=B), x)
            self.assertEqual(fn.call_count, 4)
            z = run(dict(p, mode="compose", bank=compose(*B)), x)
            self.assertEqual(fn.call_count, 6)
        t.testing.assert_close(y, z)
        lookup = t.full((16,), -1)
        lookup[:4] = t.arange(4)
        q = dict(
            p,
            mode="dict",
            bank=B,
            cache=tuple(a[:4] for a in compose(*B)),
            lookup=lookup,
        )
        t.testing.assert_close(run(q, x), y)


if __name__ == "__main__":
    unittest.main()
