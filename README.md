<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/rider-header-dark.png">
    <img src="assets/rider-header-light.png" alt="Rider: Effective Acceleration of Rollback-Capable Diffusion Language Models" width="1040">
  </picture>
</p>
<p align="center">A training-free decoder for rollback-capable diffusion language models.</p>
<p align="center">
  <a href=".python-version"><img src="assets/badges/python.png" alt="Python 3.11" width="92" height="23"></a>
  <a href="requirements/generation.txt"><img src="assets/badges/cuda.png" alt="CUDA 12.1" width="85" height="23"></a>
  <a href="configs/models.json"><img src="assets/badges/backbones.png" alt="Three supported model backbones" width="100" height="23"></a>
  <br>
  <sub><a href="#results">Results</a> · <a href="#quick-start">Quick start</a> · <a href="#reproduce-an-evaluation">Reproduction</a></sub>
</p>

Rollback lets diffusion language models revise tokens they have already generated.
A single revision can change hidden states elsewhere in the sequence, making
key/value (KV) reuse difficult. Small drops in prediction confidence can also
trigger rollbacks that regenerate the same token. **Rider treats stability as
temporary.** When consecutive evaluations predict the same token at a position
whose input is unchanged, Rider reuses its KV states and prediction. It rechecks
cached positions periodically and recomputes them after token changes or rollback.
To avoid unnecessary revision steps, Rider filters rollback candidates by the
drop in their maximum prediction probability, using a threshold that depends on
how far decoding has progressed.

<a id="results" name="results"></a>

<p align="center">
  <a href="assets/benchmark-results.png">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/benchmark-results-dark.png">
      <img src="assets/benchmark-results.png" alt="Generation time, decoding steps, and task scores for native decoding, Saber, and Rider on eight benchmarks across LLaDA, Dream, and DiffuCoder." width="1200">
    </picture>
  </a>
</p>

## How Rider decodes

Rider reuses keys, values, and predictions at stable prompt and response positions.
Freshly evaluated positions still attend to the full sequence, including cached
keys and values. A rollback candidate qualifies only if its drop in maximum
prediction probability exceeds the threshold for the current stage. A higher
threshold later in decoding makes those revisions more selective.

<p align="center">
  <a href="assets/rider-method-light.png">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/rider-method-dark.png">
      <img src="assets/rider-method-light.png" alt="Matching predictions for an unchanged input enable KV reuse on the left. Periodic rechecks can resume fresh evaluation. An input change or rollback resets stability. On the right, the same confidence drop clears the early rollback threshold and falls short of the higher late threshold." width="1200">
    </picture>
  </a>
</p>

## Quick start

Use Linux x86-64, uv, and one NVIDIA GPU with a driver compatible with CUDA 12.1.

```bash
git clone https://github.com/RISE-X-Lab/Rider.git
cd Rider
uv venv --python 3.11.15
uv pip install --python .venv/bin/python -r requirements/generation.txt
source .venv/bin/activate
```

Run the paper's GPQA Main comparison for native Dream, Saber, and Rider.

```bash
python scripts/download_models.py --models dream
python scripts/download_benchmarks.py --benchmarks gpqa
CUDA_VISIBLE_DEVICES=0 python run.py --benchmarks gpqa \
  --model-paths dream=models/Dream-v0-Instruct-7B \
  --groups dream dream_saber dream_rider_s3t8_a0_b0p8_r0p5_pmax \
  --mu 2 --generation-length 256 --output outputs/dream-gpqa
```

Append `--plan` to the `run.py` command to inspect the settings without a checkpoint
or GPU. After downloading the checkpoint and dataset, use `--preflight` to verify
the inputs and run evaluator checks without generation. The full run writes
aggregate scores, mean generation times, and decoding step counts to `summary.csv`
and `summary.json` in `outputs/dream-gpqa/`.

## Reproduce an evaluation

Choose a model key from `llada`, `dream`, and `diffucoder`. For that model, pass
`MODEL` for native decoding, `MODEL_saber` for Saber, or
`MODEL_rider_s3t8_a0_bTHRESHOLD_r0p5_pmax` for Rider to `--groups`. Replace
`MODEL` with the key and `THRESHOLD` with the chosen late rollback threshold,
using `p` in place of a decimal point.

Use `--model-paths MODEL=PATH` to provide a local checkpoint. The download script
fetches pinned Dream and DiffuCoder checkpoints. Provide the LLaDA checkpoint locally.
[Model registry](configs/models.json)

This release includes runners for the four benchmarks below. Select one with
`--benchmarks`. Paths are relative to `datasets/` by default. Set `BENCHMARK_ROOT`
to use another data directory. [Dataset paths and checksums](configs/benchmarks.json)

| Benchmark key | Tasks | Path relative to the data root | Preparation |
| --- | ---: | --- | --- |
| `livecodebench` | 400 | `livecodebench/test.jsonl` | Provide the canonical Release v1 snapshot and set `LCB_REPO` to a clean checkout of the [pinned official evaluator](https://github.com/LiveCodeBench/LiveCodeBench/tree/28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24). |
| `gpqa` | 448 | `gpqa/gpqa_main.csv` | Download with `python scripts/download_benchmarks.py --benchmarks gpqa`. |
| `ds1000` | 1,000 | `ds1000/ds1000.jsonl` | Download with `python scripts/download_benchmarks.py --benchmarks ds1000` and set up the CPU evaluator below. |
| `mbpp` | 427 | `mbpp/mbpp_sanitized.jsonl` | Provide the canonical sanitized snapshot. |

<details>
<summary>DS-1000 CPU evaluator setup</summary>

```bash
uv venv --python 3.11.15 "$HOME/.cache/rider/evaluators/ds1000"
export DS1000_PYTHON="$HOME/.cache/rider/evaluators/ds1000/bin/python"
uv pip install --python "$DS1000_PYTHON" -r requirements/ds1000.txt
"$DS1000_PYTHON" -m rider.benchmarks.ds1000.fixtures
```

The setup writes auxiliary fixtures to `ds1000/fixtures` under the data directory.
Set `DS1000_FIXTURES` to use an existing fixture cache.

</details>

Use an isolated evaluator for benchmarks that execute generated programs.

## Learn more

| Resource | What it covers |
| --- | --- |
| [Decoding implementation](rider/decoding/) | Cache policy and rollback decisions |
| [Benchmark runner](rider/runtime/runner.py) | Preflight, generation timing, and results |
| [Model registry](configs/models.json) | Supported checkpoints and pinned revisions |
| [Benchmark catalog](configs/benchmarks.json) | Dataset paths, checksums, and evaluation protocols |
| [Third-party notices](THIRD_PARTY_NOTICES.md) | Upstream code and licenses |
