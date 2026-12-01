import unittest

from myvllm.sampling_params import SamplingParams


class TestSamplingParams(unittest.TestCase):
    def test_defaults(self):
        params = SamplingParams()
        self.assertEqual(params.temperature, 0.0)
        self.assertEqual(params.max_tokens, 64)
        self.assertFalse(params.ignore_eos)

    def test_greedy_and_positive_temperatures(self):
        # temperature=0 是合法的 greedy 模式，不能被拒绝。
        for temperature in (0.0, 0.7, 1.5):
            with self.subTest(temperature=temperature):
                params = SamplingParams(temperature=temperature)
                self.assertEqual(params.temperature, temperature)

    def test_negative_temperature_is_rejected(self):
        for temperature in (-0.01, -1.0):
            with self.subTest(temperature=temperature):
                with self.assertRaises(ValueError):
                    SamplingParams(temperature=temperature)

    def test_max_tokens_boundaries(self):
        for max_tokens in (1, 64, 128):
            with self.subTest(max_tokens=max_tokens):
                params = SamplingParams(max_tokens=max_tokens)
                self.assertEqual(params.max_tokens, max_tokens)
        for max_tokens in (0, -1):
            with self.subTest(max_tokens=max_tokens):
                with self.assertRaises(ValueError):
                    SamplingParams(max_tokens=max_tokens)

    def test_explicit_settings(self):
        params = SamplingParams(temperature=0.8, max_tokens=10, ignore_eos=True)
        self.assertEqual(params.temperature, 0.8)
        self.assertEqual(params.max_tokens, 10)
        self.assertTrue(params.ignore_eos)


if __name__ == "__main__":
    unittest.main()
