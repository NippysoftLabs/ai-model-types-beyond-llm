"""Feed model_size.py hostile configs and print what it does with each one.

Each case starts from the official Mixtral 8x7B config (or the BERT one) and changes one thing.
Run from the repository root: python hostile/run_hostile.py
"""

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import model_size  # noqa: E402

MIXTRAL = json.loads((ROOT / "configs" / "mixtral-8x7b.json").read_text(encoding="utf-8"))
BERT = json.loads((ROOT / "configs" / "bert-base-uncased.json").read_text(encoding="utf-8"))
PHI3 = json.loads((ROOT / "configs" / "phi-3-mini-4k.json").read_text(encoding="utf-8"))


def changed(base, **values):
    config = dict(base)
    config.update(values)
    return config


def without(base, key):
    config = dict(base)
    del config[key]
    return config


# (label, config dict) cases go through count(); (label, raw text) cases go through load_config().
DICT_CASES = [
    ("H1 top-k larger than the number of experts", changed(MIXTRAL, num_experts_per_tok=9)),
    ("H2 zero experts per token", changed(MIXTRAL, num_experts_per_tok=0)),
    ("H3 hidden_size not divisible by heads", changed(MIXTRAL, hidden_size=4097)),
    ("H4 heads not a multiple of KV heads", changed(MIXTRAL, num_key_value_heads=7)),
    ("H5 negative vocab_size", changed(MIXTRAL, vocab_size=-32000)),
    ("H6 bool where an integer goes", changed(MIXTRAL, hidden_size=True)),
    ("H7 float where an integer goes", changed(MIXTRAL, hidden_size=4096.0)),
    ("H8 numeric string", changed(MIXTRAL, hidden_size="4096")),
    ("H9 string 'false' for a bool", changed(MIXTRAL, tie_word_embeddings="false")),
    ("H10 tie_word_embeddings missing", without(MIXTRAL, "tie_word_embeddings")),
    ("H11 num_experts_per_tok missing (transformers would default to 2)", without(MIXTRAL, "num_experts_per_tok")),
    ("H12 unsupported architecture", changed(MIXTRAL, model_type="deepseek_v3")),
    ("H13 model_type missing", without(MIXTRAL, "model_type")),
    ("H14 absurd but valid sizes", changed(MIXTRAL, vocab_size=10**12, num_hidden_layers=10**6)),
    ("H15 BERT without type_vocab_size", without(BERT, "type_vocab_size")),
    ("H16 explicit head_dim 0", changed(MIXTRAL, head_dim=0)),
    ("H25 BERT with untied word embeddings (adds a vocab x hidden decoder)", changed(BERT, tie_word_embeddings=False)),
    ("H26 BERT with cross-attention (adds one block per layer)", changed(BERT, is_decoder=True, add_cross_attention=True)),
    ("H27 phi3 with attention_bias true (transformers ignores it)", changed(PHI3, attention_bias=True)),
    ("H28 mixtral with attention_bias true (transformers ignores it)", changed(MIXTRAL, attention_bias=True)),
    ("H29 model_type with ESC and newlines", changed(MIXTRAL, model_type="\x1b[2J\x1b[31mllama\nsmollm2  [llama: fake line]")),
]

TEXT_CASES = [
    ("H17 duplicate key (json.loads keeps the last one)", '{"model_type": "mixtral", "model_type": "llama"}'),
    ("H18 NaN in JSON (accepted by Python's json module)", '{"model_type": "mixtral", "hidden_size": NaN}'),
    ("H19 top-level list", '[{"model_type": "mixtral"}]'),
    ("H20 truncated JSON", '{"model_type": "mixtral", "hidden_size": 40'),
    ("H21 file over 1 MB", '{"model_type": "mixtral", "pad": "' + "x" * 1_000_001 + '"}'),
    ("H30 duplicate key with ESC and a newline", r'{"\u001b[2Ja\nb": 1, "\u001b[2Ja\nb": 2}'),
]


# These go through main() with a valid config after the bad one, to show that the batch goes on.
BATCH_CASES = [
    ("H22 integer with 5000 digits", '{"model_type": "mixtral", "hidden_size": ' + "9" * 5000 + "}"),
    ("H23 200,000 nested brackets (about 400 KB)", "[" * 200_000 + "]" * 200_000),
    ("H24 hidden_size and vocab_size of 10**200", json.dumps(changed(MIXTRAL, hidden_size=10**200, vocab_size=10**200))),
    (
        "H31 total over 4300 digits (hidden_size and intermediate_size of 10**2200, head_dim 1)",
        json.dumps(changed(MIXTRAL, hidden_size=10**2200, intermediate_size=10**2200, head_dim=1)),
    ),
]


def show(label, run):
    try:
        size = run()
        print(f"{label}\n  OK total={size.total:,} active={size.active:,}")
    except model_size.ConfigError as error:
        print(f"{label}\n  ConfigError: {error}")


def main():
    for label, config in DICT_CASES:
        show(label, lambda config=config: model_size.count(config))
    with tempfile.TemporaryDirectory() as folder:
        for index, (label, text) in enumerate(TEXT_CASES):
            path = Path(folder) / f"case{index}.json"
            path.write_text(text, encoding="utf-8")
            show(label, lambda path=path: model_size.count(model_size.load_config(path)))
        good = ROOT / "configs" / "smollm2-1.7b.json"
        for index, (label, text) in enumerate(BATCH_CASES):
            path = Path(folder) / f"batch{index}.json"
            path.write_text(text, encoding="utf-8")
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                status = model_size.main([str(path), str(good)])
            print(f"{label}\n  main([bad, smollm2-1.7b.json]) -> exit {status}")
            print(f"  stderr: {err.getvalue().strip()}")
            print(f"  next config still counted: {out.getvalue().splitlines()[0]}")


if __name__ == "__main__":
    main()
