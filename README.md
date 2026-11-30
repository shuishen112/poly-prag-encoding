# Poly-PRAG Encoding

**Encode multiple documents with a small bank of routed LoRA skills.**

This repository contains a document-encoding case study built on [MTTL](https://github.com/microsoft/mttl). It compares one LoRA per document, one shared LoRA, and Poly banks with one, two, or three skills. The goal is to test how much document knowledge a smaller adapter bank can retain, and whether document-specific routing helps answer questions.

The supplied example contains **10 fictional short articles and 40 evaluation questions**. Parameter-only methods answer using the frozen language model, trained adapters, and a supplied document ID. The article text is omitted at evaluation; document retrieval is outside the current implementation.

## What is included?

- A complete runner for training, evaluation, and saving adapter-only checkpoints.
- Independent LoRA, shared LoRA, and Poly-1/2/3 baselines.
- **`poly2cr`**: a two-skill Poly implementation using common factors plus residual factors, with separate router and residual learning rates.
- Router diagnostics, inference ablations, and shared/Poly alignment checks.
- A small editable dataset, recorded predictions and metrics, and tests for the case-study implementation.

The case-study code lives in [`projects/poly_encoding/`](projects/poly_encoding/). Start with the [English code guide](projects/poly_encoding/README.en.md) for the data format, checkpoint loading, diagnostics, and CLI options.

## Quick start

Run these commands from the repository root. Training uses the repository's Linux/CUDA dependency stack; Python 3.11 was used for the recorded experiments. Install a CUDA-compatible PyTorch build for your GPU before installing the package.

```bash
git clone https://github.com/shuishen112/poly-prag-encoding.git
cd poly-prag-encoding
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Validate the supplied dataset first. This command uses only Python's standard library and does not load a model:

```bash
python -m projects.poly_encoding.case_study --validate-only
```

Train and evaluate the best observed multi-skill configuration:

```bash
python -m projects.poly_encoding.case_study \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --methods poly2cr --epochs 30 \
  --router-lr 0.03 \
  --device cuda --dtype bfloat16 \
  --output-dir runs/poly_encoding/poly2cr_router100x_30ep
```

Use a new or empty output directory for each run. `poly2cr` must be requested explicitly; the CLI default is one epoch and excludes this method. For a local model, pass `--model /path/to/model --local-files-only`.

Results appear in `summary.json` and `poly2cr/predictions.json` inside the output directory. The adapter is saved as `poly2cr/adapter.pt`; load the frozen backbone separately from its Hugging Face ID or local directory.

## Recorded case-study results

All rows below use Qwen2.5-1.5B-Instruct, the same 10 articles and 40 questions, seed 42, and 30 training epochs. Scores are percentages; checkpoint MB excludes the frozen backbone.

| Method | EM | Token F1 | Adaptation parameters | Checkpoint MB |
| --- | ---: | ---: | ---: | ---: |
| 10 independent document LoRAs | 32.50 | 45.78 | 17,633,280 | 71.08 |
| Shared LoRA | 52.50 | 55.89 | 1,763,328 | 7.11 |
| Poly-1 | 52.50 | 55.89 | 1,764,252 | 7.14 |
| Poly-2, independent initialization | 27.50 | 28.50 | 3,528,504 | 14.25 |
| Poly-3, independent initialization | 32.50 | 33.50 | 5,292,756 | 21.36 |
| **Poly-2 common/residual, router LR 0.03** | **47.50** | **55.01** | **3,528,504** | **14.25** |

The best observed multi-skill variant uses about **80% fewer adaptation parameters** than ten independent LoRAs and improves their EM by **15 percentage points**. Shared LoRA remains stronger on this small fixture. This is an exploratory study with one seed, supplied document IDs, and no separate validation set; its results do not establish performance on full-length papers or public QA benchmarks.

See the [recorded results](projects/poly_encoding/results/), [complete experiment and paper comparison](projects/poly_encoding/PAPER_COMPARISON.md), and [Chinese experiment log](projects/poly_encoding/README.md). Recorded JSON artifacts are included; trained checkpoints and backbone weights are not bundled.

## Documentation and attribution

- [Case-study code guide](projects/poly_encoding/README.en.md): methods, custom data, checkpoint use, and diagnostics.
- [Original MTTL README](README.mttl.md): the underlying framework and its other research projects.
- [Parametric Retrieval Augmented Generation](https://arxiv.org/abs/2501.15915v1): motivation for the independent document-LoRA baseline.
- [License](LICENSE) and [notices](NOTICE.md).

This project extends the existing MTTL codebase. The Poly common/residual implementation and document-encoding experiments are under `projects/poly_encoding/`; the original framework documentation is retained separately.
