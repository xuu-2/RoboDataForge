import unittest
import numpy as np
from time_alignment import relative_seconds, tracking_lags


class TimeAlignmentTests(unittest.TestCase):
    def test_integer_epoch_subtraction_preserves_nanoseconds(self):
        raw = np.int64(1700000000000000000) + np.arange(20, dtype=np.int64) * 10
        np.testing.assert_allclose(relative_seconds(raw, 'ns'), np.arange(20) * 1e-8, atol=1e-22)

    def test_positive_lag_means_state_follows_command(self):
        rng = np.random.default_rng(42)
        velocity = rng.normal(size=100)
        command = np.r_[0, np.cumsum(velocity)][:, None]
        state = np.r_[0, 0, command[:-2, 0]][:, None]
        report = tracking_lags(np.arange(101) * .1, state, command, [0])
        self.assertEqual(report[0]['best_lag_frames'], 2)
        self.assertGreater(report[0]['correlation'], .999)


if __name__ == '__main__':
    unittest.main()
