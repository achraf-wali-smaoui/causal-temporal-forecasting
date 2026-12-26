import unittest

import numpy as np
import torch
from causal_forecasting import CausalConv, Forecaster, LSTMForecaster, chronological_windows, fit_standardizer


class ModelsTest(unittest.TestCase):
    def test_causal_prefix(self):
        layer = CausalConv(1, 3, 3, dilation=2)
        a = torch.randn(1, 1, 20)
        b = a.clone()
        b[:, :, 10:] += 3
        self.assertTrue(torch.equal(layer(a)[:, :, :10], layer(b)[:, :, :10]))

    def test_window_bounds_and_scaling(self):
        x, y = chronological_windows(np.arange(10), 3, 4, 6)
        np.testing.assert_array_equal(x[0, :, 0], [1, 2, 3])
        np.testing.assert_array_equal(y, [4, 5])
        self.assertEqual(fit_standardizer([2, 2]), (2.0, 1.0))
        with self.assertRaises(ValueError):
            chronological_windows(np.arange(5), 3, 2, 5)
        with self.assertRaises(ValueError):
            chronological_windows(np.arange(5), 2, 2.5, 5)

    def test_shapes_and_lstm_state_reset(self):
        x = torch.randn(2, 12, 1)
        for model in (Forecaster(), LSTMForecaster()):
            model.eval()
            first = model(x)
            self.assertEqual(tuple(first.shape), (2,))
            model(x + 1)
            torch.testing.assert_close(first, model(x))


if __name__ == "__main__":
    unittest.main()
