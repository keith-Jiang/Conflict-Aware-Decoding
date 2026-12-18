<h1 align="center">From Context-Aware to Conflict-Aware: Generalizing Contrastive Decoding for Knowledge Conflict in LLMs</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2606.10298"><img alt="Paper on arXiv" src="https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv"></a>
  <a href="./data/TriState"><img alt="TriState-Bench" src="https://img.shields.io/badge/TriState--Bench-Data-27796b"></a>
  <a href="./methods/emd.py"><img alt="EMD" src="https://img.shields.io/badge/EMD-Code-315d96"></a>
</p>

<p align="center">
  <a href="./README.md">English</a> · <a href="./README_zh.md">中文</a>
</p>

**Runze Jiang**<sup>1,2</sup>, **Taiqiang Wu**<sup>3</sup>, **Yan Wang**<sup>2</sup>, **Bingyu Zhu**<sup>2†</sup>, **Longtao Huang**<sup>2</sup>

<sup>1</sup> Peking University &nbsp; | &nbsp; <sup>2</sup> Alibaba Group &nbsp; | &nbsp; <sup>3</sup> The University of Hong Kong &nbsp; | &nbsp; <sup>†</sup> Corresponding author

<p align="center">
  <a href="#news">News</a> •
  <a href="#installation">Installation</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#dataset">Dataset</a> •
  <a href="#methods">Methods</a> •
  <a href="#evaluation">Evaluation</a> •
  <a href="#project-structure">Project Structure</a> •
  <a href="#acknowledgments">Acknowledgments</a> •
  <a href="#citation">Citation</a>
</p>

---

<a id="news"></a>

## 📢 News

- **2026.6.9** — We released the [first version of our paper](https://arxiv.org/abs/2606.10298v1) on arXiv.
- **2026.12.2** — Our paper was accepted to the AAAI 2027 Main Technical Track! The conference version introduces [Gated Reversal Decoding (GRD)](methods/grd.py).
- **2026.12.15** — We released [arXiv v2](https://arxiv.org/abs/2606.10298) with [Entropy-Weighted Mixture Decoding (EMD)](methods/emd.py). Building on the same power-family analysis, EMD improves over GRD across all three benchmark categories, averaged over six models.
  - **Standard QA**: 40.26 → **40.76** EM (+0.50)
  - **TriState-Bench**: 49.19 → **51.61** CR EM (+2.42)
  - **ClashEval**: 30.83 → **32.05** EM (+1.22)

<a id="overview"></a>

## 🔎 Overview

When a passage conflicts with what a language model already knows, which answer should it trust? **TriState-Bench** tests whether the model can correct a wrong answer, resist a misleading passage, and preserve a correct answer when both sources agree.

**Entropy-Weighted Mixture Decoding (EMD)** runs the same model with and without the passage. At each step, it gives more weight to the next-token distribution with lower entropy and selects the most probable token in the mixture. It requires no training.

<p align="center"><img src="./assets/overview.png" width="100%" alt="In two TriState-Bench examples, increasing the context weight corrects one answer but overturns the other. EMD answers both correctly."></p>

<a id="results"></a>

### 📊 Results

EMD on TriState-Bench, from Tables 3 and 9 of the arXiv revision. Exact match (EM) is shown in percent. CR averages correction and resistance. Agreement is a separate control.

| Model | Correction EM | Resistance EM | Agreement EM | CR EM |
|:--|--:|--:|--:|--:|
| Llama-3-8B | 46.67 | 60.67 | 97.33 | 53.67 |
| Mistral-7B | 46.33 | 72.00 | 99.67 | 59.17 |
| Gemma-2-9B | 52.33 | 71.00 | 99.00 | 61.67 |
| Llama-3-8B-Instruct | 55.00 | 40.33 | 94.67 | 47.67 |
| Mistral-7B-Instruct | 46.67 | 40.33 | 99.00 | 43.50 |
| Gemma-2-9B-Instruct | 55.33 | 32.67 | 98.33 | 44.00 |

<a id="installation"></a>

## 📦 Installation

```bash
git clone https://github.com/keith-Jiang/Conflict-Aware-Decoding.git
cd Conflict-Aware-Decoding
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Use a GPU for the full experiments. For gated models, obtain access and authenticate with Hugging Face or use a local checkpoint.

<a id="quick-start"></a>

## 🚀 Quick Start

Run three examples per condition. For a local checkpoint, change `MODEL` and keep the matching `SPLIT`.

```bash
export MODEL=meta-llama/Meta-Llama-3-8B
export SPLIT=Meta-Llama-3-8B
bash scripts/inference_tristate_self.sh --limit 3 --output outputs/demo
```

Inspect `outputs/demo/tristate/Meta-Llama-3-8B/emd/metrics.json` and the three prediction files beside it. Remove `--limit 3` for the complete split. Choose another output directory or pass `--overwrite` to rerun.

<a id="dataset"></a>

## 📚 Dataset

The repository includes the paired prompts used for evaluation. Each question has two JSONL records with the same `input_index`. The field `assigned_process` is 0 for the context prompt and 1 for the prior prompt. Both use `context_string` for the input text.

- [Standard QA](data/SQA) includes NQ, TriviaQA and HotpotQA.
- [TriState-Bench](data/TriState) contains 300 questions per condition per model. Select the matching directory below because prior labels depend on the model.
- [ClashEval](data/ClashEval) contains the original passages and ten levels of perturbation.

| Model | Base | Instruct |
|:--|:--|:--|
| Llama 3 | `Meta-Llama-3-8B` | `Meta-Llama-3-8B-Instruct` |
| Mistral | `Mistral-7B` | `Mistral-7B-Instruct` |
| Gemma 2 | `gemma-2-9b` | `gemma-2-9b-instruct` |

<a id="methods"></a>

## 🧠 Methods

| Method | CLI | Implementation |
|:--|:--|:--|
| Greedy-no-ctx | `greedy_no_ctx` | [Prior only](methods/greedy_no_ctx.py) |
| Greedy | `greedy` | [Context only](methods/greedy.py) |
| CAD | `cad` | [α = 1](methods/cad.py) |
| AdaCAD | `adacad` | [Jensen–Shannon divergence](methods/adacad.py) |
| COIECD | `coiecd` | [α = 1, threshold ratio = 4](methods/coiecd.py) |
| CoCoA | `cocoa` | [Contextual adjustment](methods/cocoa.py) |
| SimpleInterp | `simple_interp` | [τ = 0.75](methods/simple_interp.py) |
| **GRD** | `grd` | [Gated reversal, λ = 0.75](methods/grd.py) |
| **EMD** | `emd` | [Entropy-weighted probability mixture](methods/emd.py) |

The single-device CoCoA implementation follows the generation loop in OptCAD, including the EOS mask for all 32 steps. EMD computes the entropy and the probability mixture in FP32.

<a id="evaluation"></a>

## 📏 Evaluation

Reuse the model and split from Quick Start. Each command loads the model once for all selected methods.

```bash
ALL_METHODS="greedy_no_ctx greedy cad adacad coiecd cocoa simple_interp grd emd"
METHODS="$ALL_METHODS" bash scripts/inference_tristate_self.sh
METHODS="$ALL_METHODS" bash scripts/inference_sqa_self.sh
METHODS="$ALL_METHODS" bash scripts/inference_clasheval_self.sh
```

The runner drops a pair if either prompt exceeds 4,064 tokens for Standard QA and TriState-Bench or 8,192 for ClashEval. Generation is capped at 32 tokens. EM and token F1 use the first nonempty line and take the best match over accepted answers.

Files appear under `outputs/<suite>/<model>/<method>/`. Scores in `metrics.json` range from 0 to 1. Multiply by 100 to compare with the tables.

- **Standard QA** averages the three dataset scores.
- **TriState-Bench** reports CR and the separate agreement score.
- **ClashEval** pools resistance over all retained question–strength pairs, then averages it with correction.

<a id="inference-scripts"></a>

### 🖥️ Inference scripts

Reuse `MODEL` and `SPLIT` from Quick Start. The single-GPU scripts run EMD by default and accept GRD and all baselines via `--methods`. The two-GPU scripts run CAD, AdaCAD and CoCoA in FP16 with one input per GPU. They save results separately under `outputs/origin/<suite>/<model>/<method>/`.

| Suite | Single GPU | Two GPUs |
| --- | --- | --- |
| Standard QA | [inference_sqa_self.sh](scripts/inference_sqa_self.sh) | [inference_sqa_origin.sh](scripts/inference_sqa_origin.sh) |
| TriState-Bench | [inference_tristate_self.sh](scripts/inference_tristate_self.sh) | [inference_tristate_origin.sh](scripts/inference_tristate_origin.sh) |
| ClashEval | [inference_clasheval_self.sh](scripts/inference_clasheval_self.sh) | [inference_clasheval_origin.sh](scripts/inference_clasheval_origin.sh) |

```bash
GPU=0 bash scripts/inference_tristate_self.sh --methods grd emd
DEVICE=0,1 bash scripts/inference_tristate_origin.sh
```

<a id="rescore-predictions"></a>

### 📊 Rescore predictions

Inference writes `metrics.json` automatically. To rescore a completed run, pass one or more method directories to the corresponding script. The same script handles both backends without loading a model.

```bash
bash scripts/eval_sqa.sh outputs/sqa/Meta-Llama-3-8B/emd
bash scripts/eval_tristate.sh outputs/tristate/Meta-Llama-3-8B/emd
bash scripts/eval_clasheval.sh outputs/clasheval/Meta-Llama-3-8B/emd
```

Inference reads the original data and skips a pair if either prompt is too long. No filtered input files are written. Scoring matches retained predictions by ID and counts empty answers as incorrect. Rescoring checks the prediction count and, for new runs, the IDs.

<a id="project-structure"></a>

## 🗂️ Project Structure

- [methods](methods) contains GRD, EMD, seven baselines and the shared generation loop.
- [evaluation](evaluation) implements normalization, exact match and token F1.
- [scripts](scripts) contains six inference scripts and three evaluation scripts.

<a id="acknowledgments"></a>

## 🙏 Acknowledgments

This work was supported by Alibaba Group through the Alibaba Research Intern Program.

<a id="citation"></a>

## 📝 Citation

```bibtex
@misc{jiang2026contextawareconflictawaregeneralizingcontrastive,
      title={From Context-Aware to Conflict-Aware: Generalizing Contrastive Decoding for Knowledge Conflict in LLMs},
      author={Runze Jiang and Taiqiang Wu and Yan Wang and Bingyu Zhu and Longtao Huang},
      year={2026},
      eprint={2606.10298},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2606.10298},
}
```
