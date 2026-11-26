# Model size from config.json: total vs active parameters

`model_size.py` reads a Hugging Face `config.json` and counts the parameters of the model without
downloading its weights. For a mixture-of-experts (MoE) model it gives two numbers:

- **total parameters**: all of them have to be in memory to serve the model;
- **active parameters per token**: the ones a single token goes through, which set the compute per token.

It also prints how much memory the weights alone take at 16, 8 and 4 bits per parameter.

Standard library only (Python 3.10 or later). Nothing to install, no model is downloaded or run.

```bash
python model_size.py configs/*.json
python -m unittest discover -s tests -v
python hostile/run_hostile.py
```

## What the numbers show (`results/report.txt`)

| Config | Kind | Total | Active per token | Weights at 16-bit |
|---|---|---:|---:|---:|
| `mixtral-8x7b` | decoder, MoE 2 of 8 experts | 46,702,792,704 | 12,879,925,248 (27.6%) | 93.41 GB |
| `phi-3.5-moe` | decoder, MoE 2 of 16 experts | 41,873,153,344 | 6,640,999,744 (15.9%) | 83.75 GB |
| `phi-3-mini-4k` | decoder, dense | 3,821,079,552 | all | 7.64 GB |
| `smollm2-1.7b` | decoder, dense | 1,711,376,384 | all | 3.42 GB |
| `bert-base-uncased` | encoder, masked LM | 110,106,428 | all | 0.22 GB |

- **An MoE saves compute, not memory.** Mixtral computes each token with about 12.9 billion
  parameters, but all 46.7 billion have to be loaded: 93.41 GB at 16 bits.
- **A small model, quantized, fits in a phone's memory.** Phi-3-mini at 4 bits takes 1.91 GB (1.78 GiB);
  its technical report ran it that way on an iPhone 14.
- Each total equals the `safetensors.total` count that the Hugging Face Hub reports for that
  checkpoint (`tests/expected.json`, checked by the tests).

## Supported layouts

| `model_type` | Layout |
|---|---|
| `llama`, `phi3` | decoder-only causal LM, RMSNorm, dense MLP |
| `mixtral` | decoder-only causal LM, RMSNorm, MoE MLP with a linear router |
| `phimoe` | decoder-only causal LM, LayerNorm with bias, MoE MLP |
| `bert` | encoder-only masked LM, counted with the pooler, the MLM head and the NSP head that the checkpoint ships |

Any other `model_type` is rejected. The formulas follow the layer definitions of `transformers`
v5.24.1 (`src/transformers/models/<type>/modeling_<type>.py`).

## Input rules

- The file must be at most 1,000,000 bytes and a single JSON object.
- Duplicate keys, `NaN` and `Infinity` are rejected. Python's `json` module accepts them by default
  (it keeps the last duplicate) and the tool turns that off.
- Sizes must be integers greater than or equal to 1. `true`, `4096.0` and `"4096"` are rejected.
- `tie_word_embeddings`, `num_local_experts` and `num_experts_per_tok` must be present: the tool does
  not guess defaults. `num_experts_per_tok` cannot be larger than `num_local_experts`.

- A config that Python's `json` module cannot read (an integer with more than 4,300 digits, very deep
  nesting) or whose sizes are too large to print or to turn into memory figures gives an `error:` line, and the next
  file is still counted.

- Keys that would change the count in a way the formulas do not cover are rejected: a `bert` config with
  `tie_word_embeddings: false` or `add_cross_attention: true`, and `attention_bias: true` on `mixtral`
  or `phi3`, where `transformers` does not use it.
- Text taken from the config (`model_type`, key names) is printed escaped, so control characters
  cannot clear the terminal or fake a result line.

`results/hostile.txt` has 31 hostile configs and what the tool answers to each one.

## What this tool does not cover

- Memory other than the weights: KV cache, activations, quantization scales and runtime overhead.
- Speed. Active parameters set the compute per token, not the latency; routing and memory traffic add their own cost.
- Plausibility: absurd but valid sizes are counted (H14).
- Other layouts, for example DeepSeek-V3 (shared experts, latent attention, dense first layers).
- Whether a config matches the weights it is shipped with, beyond the five checkpoints in `configs/`.

## Configs

Copied byte for byte from the Hugging Face Hub at the revisions in `tests/expected.json`:
Mixtral 8x7B (Apache-2.0, Mistral AI), Phi-3.5-MoE-instruct and Phi-3-mini-4k-instruct (MIT, Microsoft),
SmolLM2-1.7B-Instruct (Apache-2.0, Hugging Face), bert-base-uncased (Apache-2.0, Google).

## License

MIT. See [LICENSE](LICENSE).
