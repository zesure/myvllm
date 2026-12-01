import unittest

from myvllm.config import EngineConfig


class TestEngineConfig(unittest.TestCase):
    def test_defaults(self):
        # 配置对象只保存路径，不应在初始化时加载模型。
        config = EngineConfig(model_path="/example/Qwen3-1.7B")
        self.assertEqual(config.model_path, "/example/Qwen3-1.7B")
        self.assertEqual(config.max_num_seqs, 64)
        self.assertEqual(config.max_num_batched_tokens, 4096)
        self.assertEqual(config.max_model_len, 4096)
        self.assertEqual(config.gpu_memory_utilization, 0.85)
        self.assertEqual(config.kvcache_block_size, 16)
        self.assertEqual(config.num_kvcache_blocks, -1)
        self.assertEqual(config.tensor_parallel_size, 1)
        self.assertEqual(config.eos_token_id, -1)

    def test_model_path_is_required(self):
        with self.assertRaises(TypeError):
            EngineConfig()
        with self.assertRaises(ValueError):
            EngineConfig(model_path="")

    def test_positive_integer_limits(self):
        fields = ("max_num_seqs", "max_num_batched_tokens", "max_model_len",
                  "kvcache_block_size", "tensor_parallel_size")
        for field in fields:
            with self.subTest(field=field, value=1):
                config = EngineConfig(model_path="/example/model", **{field: 1})
                self.assertEqual(getattr(config, field), 1)
            for value in (0, -1):
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        EngineConfig(model_path="/example/model", **{field: value})

    def test_gpu_memory_utilization_boundaries(self):
        # 区间为 (0, 1]：0 不允许，1 允许。
        for value in (0.01, 0.85, 1.0):
            with self.subTest(value=value):
                config = EngineConfig(model_path="/example/model",
                                      gpu_memory_utilization=value)
                self.assertEqual(config.gpu_memory_utilization, value)
        for value in (-0.1, 0.0, 1.01):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    EngineConfig(model_path="/example/model",
                                 gpu_memory_utilization=value)

    def test_kv_cache_block_count(self):
        # -1 表示自动计算；显式指定时至少为 1。
        for value in (-1, 1, 128):
            with self.subTest(value=value):
                config = EngineConfig(model_path="/example/model",
                                      num_kvcache_blocks=value)
                self.assertEqual(config.num_kvcache_blocks, value)
        for value in (0, -2):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    EngineConfig(model_path="/example/model",
                                 num_kvcache_blocks=value)

    def test_explicit_settings(self):
        config = EngineConfig(
            model_path="/example/model", max_num_seqs=8,
            max_num_batched_tokens=512, max_model_len=256,
            gpu_memory_utilization=0.5, kvcache_block_size=8,
            num_kvcache_blocks=32, tensor_parallel_size=1, eos_token_id=42,
        )
        self.assertEqual(config.max_num_seqs, 8)
        self.assertEqual(config.max_num_batched_tokens, 512)
        self.assertEqual(config.max_model_len, 256)
        self.assertEqual(config.gpu_memory_utilization, 0.5)
        self.assertEqual(config.kvcache_block_size, 8)
        self.assertEqual(config.num_kvcache_blocks, 32)
        self.assertEqual(config.eos_token_id, 42)


if __name__ == "__main__":
    unittest.main()
