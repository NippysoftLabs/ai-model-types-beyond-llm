"""Count the parameters of a model from its Hugging Face config.json, without downloading weights.

For a mixture-of-experts (MoE) model it reports two numbers: the total parameters, which all have to
be loaded in memory, and the active parameters, the ones a single token goes through. It also gives
the memory the weights alone take at 16, 8 and 4 bits per parameter.

Only the layer layouts below are supported; any other model_type is rejected:
  llama, phi3            decoder-only causal LM, RMSNorm, dense MLP
  mixtral                decoder-only causal LM, RMSNorm, MoE MLP
  phimoe                 decoder-only causal LM, LayerNorm with bias, MoE MLP
  bert                   encoder-only masked LM (pooler, MLM head and NSP head included)

Standard library only. Python 3.10 or later.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

MAX_CONFIG_BYTES = 1_000_000

DECODER_NORMS = {
    "llama": "rmsnorm",
    "phi3": "rmsnorm",
    "mixtral": "rmsnorm",
    "phimoe": "layernorm",
}
MOE_TYPES = {"mixtral", "phimoe"}
ENCODER_TYPES = {"bert"}

BITS = {"16-bit": 16, "8-bit": 8, "4-bit": 4}


class ConfigError(ValueError):
    """The config is not one this tool can count exactly."""


@dataclass(frozen=True)
class ModelSize:
    model_type: str
    family: str
    total: int
    active: int
    experts: int
    experts_per_token: int

    def weight_bytes(self, bits: int) -> int:
        # Weights only: no KV cache, activations or quantization scales.
        return self.total * bits // 8


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    seen: dict[str, object] = {}
    for key, value in pairs:
        if key in seen:
            raise ConfigError(f"duplicate key {key!r}")
        seen[key] = value
    return seen


def _reject_constant(name: str) -> object:
    raise ConfigError(f"'{name}' is not valid JSON")


def load_config(path: str | Path) -> dict[str, object]:
    path = Path(path)
    size = path.stat().st_size
    if size > MAX_CONFIG_BYTES:
        raise ConfigError(f"config is {size} bytes; the limit is {MAX_CONFIG_BYTES}")
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text, object_pairs_hook=_reject_duplicate_keys, parse_constant=_reject_constant)
    except json.JSONDecodeError as error:
        raise ConfigError(f"invalid JSON: {error.msg} at line {error.lineno}") from None
    except ConfigError:
        raise
    except (ValueError, RecursionError) as error:
        # json raises these for an integer over 4,300 digits and for very deep nesting.
        raise ConfigError(f"invalid JSON: {error}") from None
    if not isinstance(data, dict):
        raise ConfigError("config must be a JSON object")
    return data


def _int(config: dict[str, object], key: str, minimum: int = 1) -> int:
    if key not in config:
        raise ConfigError(f"missing key '{key}'")
    value = config[key]
    # bool is a subclass of int in Python, so it is rejected explicitly.
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"'{key}' must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise ConfigError(f"'{key}' must be >= {minimum}, got {value}")
    return value


def _bool(config: dict[str, object], key: str, default: bool | None = None) -> bool:
    if key not in config:
        if default is None:
            raise ConfigError(f"missing key '{key}'")
        return default
    value = config[key]
    if not isinstance(value, bool):
        raise ConfigError(f"'{key}' must be true or false, got {type(value).__name__}")
    return value


def _decoder(config: dict[str, object], model_type: str) -> ModelSize:
    hidden = _int(config, "hidden_size")
    vocab = _int(config, "vocab_size")
    layers = _int(config, "num_hidden_layers")
    heads = _int(config, "num_attention_heads")
    kv_heads = _int(config, "num_key_value_heads")
    intermediate = _int(config, "intermediate_size")
    # The default of tie_word_embeddings differs between config classes, so it must be explicit.
    tied = _bool(config, "tie_word_embeddings")
    # transformers builds attention biases only for llama and phimoe; mixtral and phi3 hard-code bias=False.
    attention_bias = _bool(config, "attention_bias", default=False)
    if attention_bias and model_type not in ("llama", "phimoe"):
        raise ConfigError(f"attention_bias true is not used by model_type {model_type!r}")
    mlp_bias = _bool(config, "mlp_bias", default=False) if model_type == "llama" else False
    lm_head_bias = _bool(config, "lm_head_bias", default=False) if model_type == "phimoe" else False

    if config.get("head_dim") is not None:
        head_dim = _int(config, "head_dim")
    elif hidden % heads:
        raise ConfigError(f"hidden_size {hidden} is not divisible by num_attention_heads {heads}")
    else:
        head_dim = hidden // heads
    if heads % kv_heads:
        raise ConfigError(f"num_attention_heads {heads} is not a multiple of num_key_value_heads {kv_heads}")

    if model_type in MOE_TYPES:
        experts = _int(config, "num_local_experts")
        per_token = _int(config, "num_experts_per_tok")
        if per_token > experts:
            raise ConfigError(f"num_experts_per_tok {per_token} is larger than num_local_experts {experts}")
        router = hidden * experts
    else:
        experts, per_token, router = 1, 1, 0

    q_out, kv_out = heads * head_dim, kv_heads * head_dim
    attention = hidden * q_out + 2 * hidden * kv_out + q_out * hidden
    if attention_bias:
        attention += q_out + 2 * kv_out + hidden
    norm = 2 * hidden if DECODER_NORMS[model_type] == "layernorm" else hidden
    expert = 3 * hidden * intermediate + ((2 * intermediate + hidden) if mlp_bias else 0)

    shared = vocab * hidden + norm
    if not tied:
        shared += vocab * hidden + (vocab if lm_head_bias else 0)
    per_layer = attention + 2 * norm + router
    total = shared + layers * (per_layer + experts * expert)
    active = shared + layers * (per_layer + per_token * expert)
    family = "decoder-only causal LM" + (f", MoE {per_token} of {experts} experts" if experts > 1 else "")
    return ModelSize(model_type, family, total, active, experts, per_token)


def _encoder(config: dict[str, object], model_type: str) -> ModelSize:
    hidden = _int(config, "hidden_size")
    vocab = _int(config, "vocab_size")
    layers = _int(config, "num_hidden_layers")
    heads = _int(config, "num_attention_heads")
    intermediate = _int(config, "intermediate_size")
    positions = _int(config, "max_position_embeddings")
    token_types = _int(config, "type_vocab_size")
    # BertConfig defaults to tied word embeddings and no cross-attention; other values add weights not counted here.
    if not _bool(config, "tie_word_embeddings", default=True):
        raise ConfigError("bert with tie_word_embeddings false is not supported")
    if _bool(config, "add_cross_attention", default=False):
        raise ConfigError("bert with add_cross_attention true is not supported")
    if hidden % heads:
        raise ConfigError(f"hidden_size {hidden} is not divisible by num_attention_heads {heads}")

    def linear(n_in: int, n_out: int) -> int:
        return n_in * n_out + n_out

    layer_norm = 2 * hidden
    embeddings = (vocab + positions + token_types) * hidden + layer_norm
    layer = 4 * linear(hidden, hidden) + layer_norm + linear(hidden, intermediate) + linear(intermediate, hidden) + layer_norm
    pooler = linear(hidden, hidden)
    # MLM head: transform dense + LayerNorm + output bias (its weight is tied to the word embeddings).
    mlm_head = linear(hidden, hidden) + layer_norm + vocab
    nsp_head = linear(hidden, 2)
    total = embeddings + layers * layer + pooler + mlm_head + nsp_head
    return ModelSize(model_type, "encoder-only masked LM", total, total, 1, 1)


def count(config: dict[str, object]) -> ModelSize:
    model_type = config.get("model_type")
    if not isinstance(model_type, str):
        raise ConfigError("missing or non-string 'model_type'")
    if model_type in DECODER_NORMS:
        return _decoder(config, model_type)
    if model_type in ENCODER_TYPES:
        return _encoder(config, model_type)
    raise ConfigError(f"unsupported model_type {model_type!r}")


def describe(name: str, size: ModelSize) -> str:
    lines = [f"{name}  [{size.model_type}: {size.family}]"]
    lines.append(f"  total parameters        {size.total:>18,}")
    share = 100 * size.active / size.total
    lines.append(f"  active per token        {size.active:>18,}  ({share:.1f}% of total)")
    memory = ", ".join(
        f"{label} {size.weight_bytes(bits) / 1e9:.2f} GB ({size.weight_bytes(bits) / 2**30:.2f} GiB)"
        for label, bits in BITS.items()
    )
    lines.append(f"  weights in memory       {memory}")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    if not argv:
        print("usage: python model_size.py <config.json> [more configs]", file=sys.stderr)
        return 2
    status = 0
    for arg in argv:
        try:
            print(describe(Path(arg).stem, count(load_config(arg))))
        except (ConfigError, OSError, UnicodeDecodeError, OverflowError) as error:
            print(f"{Path(arg).name}: error: {error}", file=sys.stderr)
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
