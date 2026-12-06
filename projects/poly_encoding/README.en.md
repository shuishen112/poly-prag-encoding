# Poly Document Encoding: Code Guide

[Project home](../../README.md) · [Chinese experiment log](README.md) · [Full results and paper comparison](PAPER_COMPARISON.md)

This case study tests **encoding several documents into a small bank of LoRA skills**. It provides a runnable comparison between one adapter per document, a shared adapter, and document-conditioned Poly routing. The supplied fixture has ten fictional short articles; you can replace it with your own JSON corpus.

During training, each document contributes one rewrite and three article-conditioned QA sequences. During parameter-only evaluation, the model receives a question and the correct document ID, and answers through its trained adapter bank. The article itself is absent from the prompt. The runner does not implement retrieval or automatic rewrite/QA generation.

The separate [PopQA reproduction guide](POPQA.md) covers 300 real benchmark questions using the author's published retrievals and augmentation. That path calls the official training serialization and scoring, and implements exact sums of multiple retrieved Poly document updates. Its protocol differs from this synthetic fixture.

The [completed one-epoch PopQA results](results/popqa_1ep/README.md) show parameter-only F1 of 9.36% for the local P-RAG run and 5.10% for Poly. The paper's 18.85% P-RAG reference remains unreproduced. These real-data results should be read alongside the small synthetic results below.

The [query-triplet rerun](results/popqa_query3_1ep/README.md), with each query's three documents sharing two skills, scores 3.95% parameter-only F1 with 33.32% fewer adaptation parameters than independent P-RAG. It also underperforms the matched baseline. [Run this variant](POPQA.md#query-local-three-document-banks).

The [common-once inference control](results/popqa_common_once/README.md) changes only the pure common-term coefficient in the retrieval merge from three to one. Using identical trained query-bank checkpoints and document routes, it reaches **15.65% parameter-only F1**, compared with **3.95%** for the original Poly sum and **9.36%** for local P-RAG. It uses no additional training or parameters. The paper's 18.85% reference remains unreproduced. [Control formula and command](POPQA.md#common-once-inference-control).

The [same per-bank rule on the original hash10 checkpoints](results/popqa_hash10_common_once/README.md) raises parameter-only F1 from **5.10% to 5.39%**, retaining 90 banks and 180 experts. It can affect only 13 questions because the other 287 retrieve three distinct banks, each contributing its own common update once already. [Run this control](POPQA.md#hash-grouped-10-to-2-control).

The [topic-model interpretation study](results/poly_topic_study/README.md) tests article-only LDA/TF-IDF similarity against bank-local routing geometry, then intervenes on frozen document routes during QA. The primary LDA/route correlation is **−0.003**, with no clear positive association. All ten QA arms are complete, with no clear native-routing advantage over the fixed controls. These tests distinguish the structural analogy with topic mixtures from evidence that experts encode semantic topics. [Protocol and code](POPQA.md#topic-model-interpretation-tests).

## Install and validate

Run commands from the repository root. The training setup targets Linux with CUDA and a compatible PyTorch installation. Python 3.11 was used for the recorded runs.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Install a CUDA-compatible PyTorch build for your hardware, then:
python -m pip install -e .
```

The repository's dependencies include DeepSpeed and bitsandbytes. Exact recorded package versions are in [`results/environment_freeze.txt`](results/environment_freeze.txt); the experiments used Transformers 4.48.0, while the repository requirements pin 4.47.0. These records describe the experiment environment, rather than a freshly verified installation from the dependency pins.

Validate the fixture without installing model dependencies or downloading weights:

```bash
python -m projects.poly_encoding.case_study --validate-only
```

Expected counts: **10 documents, 40 training sequences, 40 evaluation questions**. The command also prints the dataset SHA256.

## Train and compare methods

### Two-skill common/residual Poly

This is the best observed multi-skill configuration in the recorded study:

```bash
python -m projects.poly_encoding.case_study \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --methods poly2cr --epochs 30 \
  --router-lr 0.03 \
  --device cuda --dtype bfloat16 \
  --output-dir runs/poly_encoding/poly2cr_router100x_30ep
```

Defaults left unchanged here include rank 2, alpha 32, seed 42, common/residual learning rate 0.0003, batch size 1, and greedy generation with at most 32 new tokens. The router learning rate is 100 times the common learning rate. Training starts from a cold initialization, without a trained shared-LoRA warm start.

Each run requires a new or empty output directory. There is no training-resume command. With a pre-downloaded model, replace the model ID with its directory and add `--local-files-only`.

### Independent, shared, and original Poly baselines

```bash
python -m projects.poly_encoding.case_study \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --methods base context lora shared poly1 poly2 poly3 \
  --epochs 30 --device cuda --dtype bfloat16 \
  --output-dir runs/poly_encoding/baselines_30ep
```

| CLI method | Behavior |
| --- | --- |
| `base` | Frozen backbone, no adapter and no article text. |
| `context` | Frozen backbone with the correct article in the prompt; an oracle-context reference. |
| `lora` | One independent LoRA per document, selected by the supplied document ID. |
| `shared` | One LoRA trained on all documents; document ID does not change its selection. |
| `poly1` | One skill with a redundant router; equivalent to shared when initialization and optimization align. |
| `poly2`, `poly3` | Two or three shared skills, combined by learned document-conditioned routing. |
| `poly2cr` | Two skills expressed through common and residual factors, with aligned common-factor optimization. |

The CLI's default methods are `base context lora shared poly1 poly2 poly3`, and its default training budget is **one epoch**. Use `--methods poly2cr --epochs 30` explicitly for the main example. The recorded one-epoch runs learned little; thirty epochs produced the exploratory results below.

The current adapter builder targets `gate_proj`, `up_proj`, and `down_proj` FFN projections, as found in the tested Qwen backbone. Other architectures need matching projections. Chat mode also requires a tokenizer chat template.

## How `poly2cr` works

Original Poly mixes the A factors and B factors separately before multiplying them. For two normalized routing weights, the common/residual implementation computes:

```text
q_d = w_d0 - w_d1
A_d = Ac + q_d * Da
B_d = Bc + q_d * Db
adapter(x, d) = (alpha / rank) * x @ A_d @ B_d
```

`Ac, Bc` are common factors; `Da, Db` describe specialization. The implicit skills are `(Ac + Da, Bc + Db)` and `(Ac - Da, Bc - Db)`. Storing one common pair and one residual pair costs the same number of factor parameters as two skills. Routing uses MTTL's normalized-sigmoid selectors and is document-conditioned at each adapted layer.

Common and residual factors start from a cold shared reference: `Ac=A0`, `Bc=0`, random `Da` with the configured relative RMS, `Db=0`, and uniform routes. Common factors use shared's AdamW settings: betas `(0.9, 0.999)`, epsilon `1e-8`, and zero weight decay. Their gradient norm is clipped to 1 separately from the residual-plus-router group, whose norm is also clipped to 1. This keeps specialization from changing the common branch's clipping threshold.

Useful options:

| Option | Default | Purpose |
| --- | --- | --- |
| `--lr` | `0.0003` | Common learning rate for `poly2cr`; adaptation learning rate for other methods. |
| `--router-lr` | Falls back to `--lr` | Router learning rate; also applies to original Poly methods if requested. |
| `--residual-lr` | Falls back to `--lr` | Residual-factor learning rate for `poly2cr`. |
| `--poly-residual-scale` | `1.0` | Residual A RMS relative to the common A RMS for centered initialization. |
| `--poly-init` | `independent` | Selects `shared-centered` initialization for original Poly; `poly2cr` always uses its own common/residual initialization. |
| `--freeze-specialization` | Off | `poly2cr` control: set residual/router learning rates to zero while common factors train. Requires `--methods poly2cr`. |
| `--max-length` | `1024` | Maximum training sequence length; oversized sequences raise an error. |
| `--max-new-tokens` | `32` | Evaluation generation limit. |
| `--prompt-format` | `chat` | Tokenizer chat template for QA; `plain` is also available. Rewrites remain plain LM text. |
| `--gradient-checkpointing` | Off | Enable backbone gradient checkpointing. |

Use `bfloat16` on compatible CUDA hardware, or `float32`. Although listed by argparse, `float16` is rejected because this runner does not implement loss scaling. Run `python -m projects.poly_encoding.case_study --help` for all options.

## Use your own documents

Create a JSON file with a nonempty `documents` list. A minimal one-document example is:

```json
{
  "documents": [
    {
      "id": "doc_01",
      "title": "Mira Observatory",
      "text": "Mira Observatory is in Elven Bay. Its curator is Nia Rowan. Its signal color is amber.",
      "rewrite": "In Elven Bay, Nia Rowan curates Mira Observatory, whose signal is amber.",
      "train_qa": [
        {"question": "Where is Mira Observatory?", "answer": "Elven Bay"},
        {"question": "Who is its curator?", "answer": "Nia Rowan"},
        {"question": "What is its signal color?", "answer": "amber"}
      ],
      "eval_qa": [
        {
          "id": "location_paraphrase",
          "question": "Which bay contains Mira Observatory?",
          "answers": ["Elven Bay"],
          "kind": "paraphrase"
        }
      ]
    }
  ]
}
```

The loader accepts any positive document count. Each document needs a unique ID containing only letters, digits, `_`, or `-`; nonempty `title`, `text`, and `rewrite`; exactly three training QA pairs; and at least one evaluation QA item. Evaluation IDs and normalized evaluation questions must be unique within a document. Evaluation questions cannot duplicate any training question across the corpus after normalization. `answers` lists accepted aliases; `kind` is a nonempty label used to group metrics.

Save the example as `my_documents.json`, then validate and run it:

```bash
python -m projects.poly_encoding.case_study \
  --data my_documents.json --validate-only

python -m projects.poly_encoding.case_study \
  --data my_documents.json \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --methods poly2cr --epochs 30 --router-lr 0.03 \
  --device cuda --dtype bfloat16 \
  --output-dir runs/poly_encoding/my_documents
```

The supplied [`ten_documents.json`](data/ten_documents.json) has 30 paraphrase questions and 10 interference questions involving similar fictional entities. Facts are present in the training material; evaluation holds out the wording. Training uses full-sequence causal LM loss over rewrites and article-conditioned QA, including prompt tokens. Provide rewrites and training QA yourself when adding a corpus.

## Read the outputs

A trained-method run produces:

```text
runs/poly_encoding/poly2cr_router100x_30ep/
├── config.json
├── summary.json
└── poly2cr/
    ├── adapter.pt
    ├── metrics.json
    ├── predictions.json
    ├── routing.json
    └── initialization.json
```

| File | Contents |
| --- | --- |
| `config.json` | CLI settings and provenance, including dataset and source hashes. |
| `summary.json` | Metrics for each requested method. |
| `metrics.json` | Overall, per-document and per-kind metrics, training losses, exposure, parameter counts, and checkpoint bytes. |
| `predictions.json` | Every evaluation question, generated answer, accepted references, EM, and token F1. |
| `routing.json` | Document routing weights at each Poly selector, or fixed adapter selection for LoRA baselines. |
| `initialization.json` | Initialization diagnostics for `poly2cr` and shared-centered runs. |
| `adapter.pt` | Adaptation tensors plus reconstruction metadata; excludes backbone weights and optimizer state. |

`base` and `context` produce evaluation artifacts without adapter checkpoints or routing files. EM and token F1 are stored on a 0–1 scale. Scoring normalizes English case, punctuation, articles, and whitespace, evaluates the complete generated output, and takes the best score over accepted aliases.

Recorded JSON/log artifacts are under [`results/`](results/). Backbone weights and trained `adapter.pt` files are not bundled; training creates your own checkpoints.

## Load a checkpoint and ask a question

Use the exact backbone checkpoint and tokenizer used for training. This example loads the first evaluation question from the supplied dataset and selects its document route:

```python
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from projects.poly_encoding.case_study import (
    generation_prompt,
    restore_adapter_checkpoint,
)
from projects.poly_encoding.data import dataset_sha256, load_case_data

model_id = "Qwen/Qwen2.5-1.5B-Instruct"
data_path = Path("projects/poly_encoding/data/ten_documents.json")
checkpoint = "runs/poly_encoding/poly2cr_router100x_30ep/poly2cr/adapter.pt"

tokenizer = AutoTokenizer.from_pretrained(model_id)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token
base = AutoModelForCausalLM.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, attn_implementation="eager"
).to("cuda")
model = restore_adapter_checkpoint(
    base, checkpoint, expected_dataset_sha256=dataset_sha256(data_path)
).eval()

doc = load_case_data(data_path)["documents"][0]
question = doc["eval_qa"][0]["question"]
prompt = generation_prompt(tokenizer, question, prompt_format="chat")
inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
with torch.no_grad():
    output = model.generate(
        **inputs, task_names=[doc["id"]], do_sample=False, num_beams=1,
        max_new_tokens=32, pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
print(tokenizer.decode(output[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True))
```

Keep the same model revision, dtype, data file, and prompt format as your run. The hash check protects against accidental document-ID/data mismatches. Load onto a fresh backbone, or call `clear_experts()` before wrapping that same backbone again. Generic MTTL expert merging/export is not integrated for the new common/residual container; use this case study's checkpoint helper.

## Check routing and alignment

Compare default-router and higher-router-LR runs while keeping other settings identical. First create the default-LR counterpart of the main example:

```bash
python -m projects.poly_encoding.case_study \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --methods poly2cr --epochs 30 \
  --device cuda --dtype bfloat16 \
  --output-dir runs/poly_encoding/poly2cr_30ep

python -m projects.poly_encoding.analyze_router \
  --run baseline=runs/poly_encoding/poly2cr_30ep \
  --run router100x=runs/poly_encoding/poly2cr_router100x_30ep \
  --output-dir runs/poly_encoding/router_comparison
```

The analyzer reads saved artifacts, checks the router-only comparison, and recomputes QA and routing statistics. It does not load the language model.

To test whether the trained model depends on its learned document routes:

```bash
python -m projects.poly_encoding.probe_router \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --run highlr=runs/poly_encoding/poly2cr_router100x_30ep \
  --device cuda --dtype bfloat16 \
  --output-dir runs/poly_encoding/router_probe
```

This probe requires the actual adapter checkpoint and matching training model identifier/path, data, and dtype. It supports runs created with `--methods poly2cr`. It compares learned, uniform, and cyclically permuted document routes, measures post-training gradients, and restores adaptation tensors exactly after probing. It does not take optimizer steps. For custom data, also pass `--data my_documents.json`; permutation probes require at least two documents, so expand the one-document example before using this command. The saved public JSON results alone are insufficient to run checkpoint probes.

For a shared-alignment control, train with `--methods poly2cr --freeze-specialization`. In the recorded control, all thirty epoch losses, all 168 common tensors, and all forty answers exactly matched shared LoRA; see the [control record](results/poly2cr_shared_control_30ep/comparison_vs_shared.json).

## Recorded results

These results use the supplied ten-article fixture, Qwen2.5-1.5B-Instruct, seed 42, rank 2, alpha 32, and thirty epochs. All scores below are percentages.

| Method | EM | Token F1 | Checkpoint MB |
| --- | ---: | ---: | ---: |
| 10 independent LoRAs | 32.50 | 45.78 | 71.08 |
| Shared LoRA / Poly-1 | 52.50 | 55.89 | 7.11 / 7.14 |
| Poly-2, independent initialization | 27.50 | 28.50 | 14.25 |
| Poly-3, independent initialization | 32.50 | 33.50 | 21.36 |
| Poly-2 common/residual, router LR 0.0003 | 37.50 | 45.69 | 14.25 |
| Poly-2 common/residual, router LR 0.003 | 32.50 | 42.09 | 14.25 |
| **Poly-2 common/residual, router LR 0.03** | **47.50** | **55.01** | **14.25** |

The best multi-skill run uses **3,528,504 adaptation parameters**, about 80% fewer than the ten-LoRA baseline, while shared remains stronger here. These are small, exploratory experiments with one seed, oracle document IDs, and no separate validation set. They do not evaluate retrieval, unseen facts, full-length research papers, or the paper's QA benchmarks.

Inspect the [best run](results/poly2cr_router100x_30ep/summary.json), [all forty paired answers](results/router_lr_comparison/case_comparison.json), and [router inference ablations](results/router_lr_probe/summary.json). Full experiment details and the requested literature table are in [PAPER_COMPARISON.md](PAPER_COMPARISON.md).

## Code map and tests

| Path | Role |
| --- | --- |
| [`case_study.py`](case_study.py) | CLI, adapter construction, training, evaluation, checkpoint save/restore. |
| [`data.py`](data.py) | JSON validation, training rows, prompts, EM/F1 scoring. |
| [`common_residual.py`](common_residual.py) | Common/residual factors and parameter groups for `poly2cr`. |
| [`alignment.py`](alignment.py) | Shared-centered initialization for original Poly. |
| [`audit_poly.py`](audit_poly.py) | Shared/Poly initialization and copied-weight equivalence diagnostics. |
| [`analyze_router.py`](analyze_router.py) | Artifact-based router-learning-rate comparisons. |
| [`probe_router.py`](probe_router.py) | Checkpoint-based route ablations and gradient probes. |
| [`tests/`](tests/) | Data, prompt, gradient, optimizer, equivalence, and checkpoint tests. |

Run the focused suite in an environment with the model dependencies installed:

```bash
python -m unittest discover -s projects/poly_encoding/tests -v
```

The recorded suite passed 29 tests; its [log](results/common_residual_tests.log) and [model/hardware provenance](results/provenance.json) are included.

## Background

This code extends [MTTL](https://github.com/microsoft/mttl); see the [preserved upstream README](../../README.mttl.md) for the underlying framework. [Parametric Retrieval Augmented Generation](https://arxiv.org/abs/2501.15915v1) motivates the one-LoRA-per-document baseline. This directory contains a separate, small case study of replacing those independent adapters with a shared Poly bank.
