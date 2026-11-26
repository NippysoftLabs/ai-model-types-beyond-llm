import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import model_size  # noqa: E402

CONFIGS = ROOT / "configs"
EXPECTED = json.loads((Path(__file__).resolve().parent / "expected.json").read_text(encoding="utf-8"))["models"]


class OfficialCounts(unittest.TestCase):
    def test_total_matches_the_safetensors_count_on_the_hub(self):
        for name, entry in EXPECTED.items():
            with self.subTest(model=name):
                size = model_size.count(model_size.load_config(CONFIGS / f"{name}.json"))
                self.assertEqual(entry["safetensors_total"], size.total)

    def test_mixtral_uses_2_of_8_experts_per_token(self):
        size = model_size.count(model_size.load_config(CONFIGS / "mixtral-8x7b.json"))
        self.assertEqual((8, 2), (size.experts, size.experts_per_token))
        self.assertEqual(12_879_925_248, size.active)

    def test_phi_3_5_moe_active_parameters(self):
        size = model_size.count(model_size.load_config(CONFIGS / "phi-3.5-moe.json"))
        self.assertEqual(6_640_999_744, size.active)

    def test_dense_models_use_every_parameter(self):
        for name in ("phi-3-mini-4k", "smollm2-1.7b", "bert-base-uncased"):
            with self.subTest(model=name):
                size = model_size.count(model_size.load_config(CONFIGS / f"{name}.json"))
                self.assertEqual(size.total, size.active)

    def test_weight_bytes_at_4_bits(self):
        size = model_size.count(model_size.load_config(CONFIGS / "phi-3-mini-4k.json"))
        self.assertEqual(1_910_539_776, size.weight_bytes(4))


class Rejections(unittest.TestCase):
    def setUp(self):
        self.base = model_size.load_config(CONFIGS / "mixtral-8x7b.json")

    def changed(self, **values):
        config = dict(self.base)
        config.update(values)
        return config

    def test_more_experts_per_token_than_experts(self):
        with self.assertRaisesRegex(model_size.ConfigError, "larger than num_local_experts"):
            model_size.count(self.changed(num_experts_per_tok=9))

    def test_bool_is_not_an_integer(self):
        with self.assertRaisesRegex(model_size.ConfigError, "must be an integer"):
            model_size.count(self.changed(hidden_size=True))

    def test_string_is_not_a_bool(self):
        with self.assertRaisesRegex(model_size.ConfigError, "must be true or false"):
            model_size.count(self.changed(tie_word_embeddings="false"))

    def test_unsupported_model_type(self):
        with self.assertRaisesRegex(model_size.ConfigError, "unsupported model_type"):
            model_size.count(self.changed(model_type="deepseek_v3"))

    def test_keys_that_would_change_the_count_are_rejected(self):
        bert = model_size.load_config(CONFIGS / "bert-base-uncased.json")
        phi3 = model_size.load_config(CONFIGS / "phi-3-mini-4k.json")
        cases = [
            ({**bert, "tie_word_embeddings": False}, "tie_word_embeddings false"),
            ({**bert, "add_cross_attention": True}, "add_cross_attention true"),
            ({**phi3, "attention_bias": True}, "attention_bias true"),
            (self.changed(attention_bias=True), "attention_bias true"),
        ]
        for config, message in cases:
            with self.subTest(message=message, model_type=config["model_type"]):
                with self.assertRaisesRegex(model_size.ConfigError, message):
                    model_size.count(config)

    def test_control_characters_are_escaped_in_errors(self):
        with self.assertRaises(model_size.ConfigError) as caught:
            model_size.count(self.changed(model_type="\x1b[2Jx\ny"))
        self.assertNotIn("\x1b", str(caught.exception))
        self.assertNotIn("\n", str(caught.exception))

    def test_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            path.write_text('{"model_type": "mixtral", "model_type": "llama"}', encoding="utf-8")
            with self.assertRaisesRegex(model_size.ConfigError, "duplicate key"):
                model_size.load_config(path)


if __name__ == "__main__":
    unittest.main()
