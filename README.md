# CoTaP: Co-Evolving Tools and Policy for Medical VLM Agents

Nanxu Gong, Ting Xu, Lianyu Wang, Xian Lin, Yangqin Feng, Huazhu Fu, Meng Wang, Ching-Yu Cheng

CoTaP trains a small vision-language policy (Qwen3.5-4B) to answer ophthalmic image questions with the help of a tool library, and improves the tool library and the
policy together.  Two optimizers, both Claude Sonnet 5.5 called through the Anthropic API, act on the two sides while reinforcement learning (GRPO) runs:

- **Tool optimizer.**  It reads what the policy did with the tools in the current step and writes *executable tool edits*: a new tool (a Python `compute` / `render`
  pair over the image and the cached outputs of the atomic expert tools), new code or a new description for an existing tool, a new rendering of an atomic tool's
  output, hiding a tool on a question type, or deleting a tool.  A static program check and a run on the training questions come first.
- **Policy optimizer.**  It reads the same facts and writes *pilot instructions*: a short piece of guidance for a question type (explore a tool, route the policy to a
  tool, or judge a tool output it misread).  The policy answers the question again with the guidance in its prompt (a *pilot rollout*); the guidance is then
  **removed from the training sample** (and the sentences of the answer that repeat it are masked out of the loss), so the update teaches the policy to produce the
  guided answer without the guidance.  Pilot tokens use a policy-shaping objective, `A * pi / (pi + gamma)` (gamma = 0.1), normal tokens keep the plain
  GRPO term.
- **Joint update planning.**  Before each step the two optimizers talk over a shared, facts-only ledger of the step (accuracy, tool use, wrong
  answer groups, tool outputs, memory cards of earlier steps).  Round 1 is parallel, round 2 is sequential (tool side first), and the tool side may answer once more in a third turn.  The program
  applies two conflict rules, so that a tool the policy side is about to teach is not deleted or hidden in the same step; the result is the step's tool edits and
  pilot instructions.
- **Gate.**  A tool edit becomes part of the library only if the policy, with its *updated* weights, answers a held-out gate set better with it: on the questions whose
  prompt the edit changes, 4 sampled answers per question and library at temperature 1.0 with paired seeds; the target type must gain (net > 0) and no other affected
  type may lose 3 or more question-equivalents.  An adopted library is used by the rollouts of the next step.

Training is 50 steps of 48 questions with 8 rollouts each, one optimizer step per batch.  The rollouts, the replay of the environment, the pilot rollouts and the gate
run on the same vLLM replicas that generate the training data.

## Repository layout

```
configs/cotap_qwen35_4b.yaml   the run configuration of the paper
library/H0/                    the initial tool library: 43 guideline entries (one rule.json each) and library_meta.json
scripts/
  build_data.sh                question set, gate set and evidence map from the pool
  train.sh                     the training launcher (verl GRPO + the co-evolution loop)
  evaluate.sh                  evaluation on the two external benchmarks (sampled runs; cotap.eval.score gives accuracy and macro-F1)
cotap/
  config.py  prepare.py  utils.py
  data/      question generation (with question_vocab.json), question set, gate set, evidence map, split rules
  env/       the tool-use environment (AgentEnv), tool-call parsing, reward, renderers of the cached tool outputs, guideline lookup, token stream
  tools/     runtime of generated tools (the hx primitive API, limits, static checks)
  library/   the versioned tool library (store, actions, diffs)
  optim/     tool optimizer, communication, ledger, gate, pilot rollouts, policy-side I/O, Claude API wrapper
  train/     the co-evolution loop, verl hooks, agent loop, loss, data builder, validation curve, resume
  eval/      evaluation of a policy with a library (evaluate.py), the paper metrics (score.py)
tests/       CPU unit tests with synthetic fixtures (no data, no network, no GPU)
```

## Installation

Python 3.12, CUDA 13.0, Linux.  The training code patches private symbols of verl, so the pinned versions are required:

```
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt          # torch 2.11.0, verl 0.9.1, vLLM 0.24.0, transformers 5.9.0, ...
export PYTHONPATH=$PWD                   # the scripts do this themselves
```

**LLM access.**  Training calls Claude through the Anthropic API with the official `anthropic` Python SDK: set `ANTHROPIC_API_KEY` in the environment of the training
process.  The model, the effort and the maximum number of output tokens are the `llm_*` keys of the config (`claude-sonnet-5-5`, `high`, 64000 by default).  The paper's
runs used the same model and prompts.  Nothing else of the repository talks to the network except the attention kernel (see `ATTN` in `scripts/train.sh`); evaluation
needs no API key.

Hardware: the paper run used 4 GPUs with at least 40 GB each (one FSDP worker and one vLLM replica per GPU, about 36 GB reserved per GPU); the optimizers' calls run concurrently with the rollouts.

## Data layout

Everything lives under one root, `COTAP_DATA`; model weights under `COTAP_MODELS` (the policy is `$COTAP_MODELS/Qwen3.5-4B`).  No path is hard-coded.

```
$COTAP_DATA/
  datasets/pool/pool.parquet            image pool (below)
  datasets/pool/dev_questions.jsonl     development questions (their images and siblings never enter any set built here)
  datasets/pool/{S,V}_questions.jsonl   questions of the two held-out pool splits (internal test)
  datasets/questions/                   train.jsonl, val.jsonl, internal_test.jsonl, gate.jsonl, val_ood.jsonl, test_external_funbench.jsonl, test_external_omni.jsonl, splits.json
  cache/tool_outputs/                   precomputed outputs of the atomic expert tools (below)
  benchmarks/                           external benchmark images (images/...) and source_group.jsonl
  evidence/train_evidence.jsonl         evidence map: what every atomic tool prints on every training question
  runtime/                              FLAIR source and weights for the generated tools that use the CLIP (below)
```

**Image pool.**  `pool.parquet` has one row per image of the public datasets DDR, DeepDRiD, IDRiD, FIVES, G1020, ORIGA, PAPILA, RFMiD, ODIR, JSIEC (colour fundus),
OCTDL, OCTID, Kermany-OCT2017, NEH (OCT) and TOP (ultra-widefield), with the columns `image_id, path, source, modality (CFP / OCT / UWF), patient_id, split_group,
buckets, split (E / S / V), labels (json), families, vocab, label_origin, split_official, sha256, phash`.  Split E feeds training, S and V are the internal test.  Download
the datasets from their official sources; the script that assembled the table from them is not part of this repository, the table is the interface.

**External benchmarks.**  `test_external_funbench.jsonl` (700 questions) and `test_external_omni.jsonl` (1680 questions) hold multiple-choice questions of FunBench and
OmniMedVQA in the question format below; the images go under `benchmarks/images/`.  `val_ood.jsonl` is a validation set drawn from other benchmark sources that the gate
set must stay away from.  A question row has `qid, prompt, question, options, gt_letters, gt_text, multi` plus `image_id, path, modality, family, source` (pool questions) or
`bench, task, benchmark_image_path, local_path` (benchmark questions).

**Tool-output cache** (`cache/tool_outputs`).  The expert models (22 atomic tools: 15 colour-fundus, 4 OCT, 3 UWF, including a RetSAM segmentation) are run once,
offline, on every image of the pool and the benchmarks.  They are never run in training or evaluation.  An image is addressed by the sha256 of its file:

```
_index/work.jsonl            one json line per distinct image file: {"sha256", "path", "modality", "image_ids": [...], "sets": [...]}
<sha256[:2]>/<sha256>.json   {"image_sha256", "modality", "cache_version", "image_ids", "sets", "path",
                              "tools": {<tool>: {"status": "ok" | other, "predictions": {...}, "confidence": float | null, "undetermined": bool,
                                                 "summary": str, "error": str | null, "elapsed_s": float, "adapter_version": str}}}
_retsam/.../shard_*          RetSAM segmentation masks, read by the generated-tool runtime
```

`cotap/env/renderers.py` turns a record into the text the policy reads and documents the keys of `predictions` per tool.  `--require-cache` makes the evaluation refuse an
image without a complete entry.

**FLAIR.**  Generated tools may call the FLAIR CLIP zero-shot scorer, which runs on the CPU inside the tool.  Put the FLAIR source under `runtime/external/flair`, the weights
at `runtime/checkpoints/cfp/flair.pth` and the Bio_ClinicalBERT text encoder in a Hugging Face cache at `runtime/cache/huggingface/hub`.  Only the model class of the package is imported (`flair.modeling.model`), so the training
environment of `requirements.txt` is enough; the pinned requirements of the FLAIR repository are not installed.

**Question wordings.**  `cotap/data/question_vocab.json` holds the text that makes the generated training questions look like the two external benchmarks: the distinct question wordings,
the option vocabularies and option counts per source, the answer and distractor phrases of the OmniMedVQA styles, and the instruction heads.  It was collected from the question
files of FunBench and OmniMedVQA; it contains no images, no per-image labels and no test question with its answer.  The generated questions use only pool images that are disjoint from the external
test images (`cotap.data.splits`, `build_gate_set.py`).

**Build the derived sets.**

```
COTAP_DATA=/path/to/data bash scripts/build_data.sh
```

builds, in this order: the question set (`train` 2400 and `val` 600 questions, 240 training and 60 validation questions per question type, seed 1; and the internal test), the gate set (`gate.jsonl`, up to 150 questions per type with complete cache entries and images disjoint from the training, validation and external questions; extra
images that the pool did not take can be added with `EXTRA=<parquet>`), and the evidence map.  The development questions, the external test files and `val_ood.jsonl` must
exist before.

## Train

```
export COTAP_DATA=/path/to/data COTAP_MODELS=/path/to/models
bash scripts/train.sh                         # 4 GPUs: GPUS=0,1,2,3 (default); GPUS=0,1 uses two
```

`scripts/train.sh` stages the run (`python -m cotap.prepare`: question files in the order of the training pass, gate set, library store with `H0` as version `v0000`),
builds the verl parquet files, and starts one verl GRPO job.  The trainer imports `cotap/train/dataset.py`, which installs the hooks of the co-evolution loop
(`cotap/train/trainer_hooks.py`); the run directory is `runs/cotap_qwen35_4b` (from `configs/cotap_qwen35_4b.yaml`): `coevolution/step_NNNN.json` is the log of each step,
`coevolution/communication/` and `coevolution/tool_optimizer/` hold the transcripts and the tool designs, `lib/versions/vNNNN` the tool library versions (`lib/current` is
the live one), `train/ckpt/global_step_N` the verl checkpoints.  Resuming an interrupted run is automatic (`RESUME=auto`).  The environment variables of the script are
documented in its header.

The final model is `runs/cotap_qwen35_4b/train/ckpt/global_step_50/actor/huggingface`, the final library `runs/cotap_qwen35_4b/lib/versions/<last>`
(`coevolution/step_0050.json` names it as `library_after`).

## Evaluate

```
COTAP_DATA=... COTAP_MODELS=... MODEL=<final model dir> LIB=<final library dir> GPUS=0 bash scripts/evaluate.sh
```

evaluates on FunBench and OmniMedVQA with sampled decoding (temperature 0.7, top-p 0.95) for the seeds 3, 4 and 9 (`SEEDS="3 4 9"`), one GPU per process, and writes
`seed<k>/out.md`, `out.json`, `out.questions.json` and `out.episodes.jsonl` under `eval_out/`.  Strict exact match (every correct option and no other) is the accuracy; the evaluator
reports it with the per-tool summary.  The paper metrics, accuracy and macro-F1 over the option letters per benchmark and overall, with the mean and standard deviation over the seeds, come from

```
python -m cotap.eval.score eval_out/seed*/out.episodes.jsonl
```

## Tests

```
python -m pytest tests
```

The tests run on the CPU with synthetic fixtures and stand-ins for vLLM and the Anthropic API (the loss and hook tests import verl and are skipped without it); none of them needs data, weights or the network.

## License

MIT; see `LICENSE`.
