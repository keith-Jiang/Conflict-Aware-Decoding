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
  <a href="#最新动态">最新动态</a> •
  <a href="#安装">安装</a> •
  <a href="#快速开始">快速开始</a> •
  <a href="#数据集">数据集</a> •
  <a href="#解码方法">解码方法</a> •
  <a href="#评测">评测</a> •
  <a href="#项目结构">项目结构</a> •
  <a href="#致谢">致谢</a> •
  <a href="#引用">引用</a>
</p>

---

<a id="最新动态"></a>

## 📢 最新动态

- **2026.6.9** — 我们在 arXiv 发布了[论文首版](https://arxiv.org/abs/2606.10298v1)，提出 Adaptive Regime Routing（ARR）。
- **2026.12.2** — 论文被 AAAI 2027 主会录用！会议版提出了 [Gated Reversal Decoding（GRD）](methods/grd.py)。
- **2026.12.15** — 我们发布了 [arXiv v2](https://arxiv.org/abs/2606.10298)，并提出[熵加权混合解码（EMD）](methods/emd.py)。在保留原有幂乘族理论分析框架的基础上，我们进一步优化了解码方法。相比 GRD，EMD 在六个模型上、三类评测基准中的平均表现均有所提升。
  - **Standard QA**： 40.26 → **40.76** EM（+0.50）
  - **TriState-Bench**： 49.19 → **51.61** CR EM（+2.42）
  - **ClashEval**： 30.83 → **32.05** EM（+1.22）
<a id="概览"></a>

## 🔎 概览

当上下文与模型已有知识冲突时，模型该相信哪一方？**TriState-Bench** 分别检验模型能否借助正确证据纠错、抵抗错误信息，以及在两者都正确时保持原答案。

**熵加权混合解码（EMD）** 用同一模型分别计算有上下文和无上下文时的预测分布。每一步给熵较低的一方更高权重，从混合分布中选出概率最高的词元，无需额外训练。

<p align="center"><img src="./assets/overview.png" width="570" alt="The correction and resistance trade-off as context weight increases"></p>

<a id="主要结果"></a>

### 📊 主要结果

下表为 arXiv 修订版表 3 和表 9 中 EMD 在 TriState-Bench 上的结果。EM 以百分数表示，CR 取纠错和抵抗两项的平均值，一致性作为单独的对照项。

| Model | Correction EM | Resistance EM | Agreement EM | CR EM |
|:--|--:|--:|--:|--:|
| Llama-3-8B | 46.67 | 60.67 | 97.33 | 53.67 |
| Mistral-7B | 46.33 | 72.00 | 99.67 | 59.17 |
| Gemma-2-9B | 52.33 | 71.00 | 99.00 | 61.67 |
| Llama-3-8B-Instruct | 55.00 | 40.33 | 94.67 | 47.67 |
| Mistral-7B-Instruct | 46.67 | 40.33 | 99.00 | 43.50 |
| Gemma-2-9B-Instruct | 55.33 | 32.67 | 98.33 | 44.00 |

<a id="安装"></a>

## 📦 安装

```bash
git clone https://github.com/keith-Jiang/Conflict-Aware-Decoding.git
cd Conflict-Aware-Decoding
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

完整实验建议使用 GPU。受限模型需要先获取访问权限并登录 Hugging Face，也可以直接使用本地权重。

<a id="快速开始"></a>

## 🚀 快速开始

先在每种条件下各跑三道题。使用本地权重时，将 `MODEL` 改为本地路径，保留对应的 `SPLIT`。

```bash
export MODEL=meta-llama/Meta-Llama-3-8B
export SPLIT=Meta-Llama-3-8B
bash scripts/inference_tristate_self.sh --limit 3 --output outputs/demo
```

默认示例的指标保存在 `outputs/demo/tristate/Meta-Llama-3-8B/emd/metrics.json`，同目录下有三份预测。去掉 `--limit 3` 即可评测完整数据。重复运行时请更换输出目录或显式传入 `--overwrite`。

<a id="数据集"></a>

## 📚 数据集

仓库提供评测所用的成对提示词。每道题对应两行 JSONL，共用一个 `input_index`。`assigned_process` 为 0 表示带上下文，为 1 表示闭卷。两种输入的文本均保存在 `context_string`。

- [标准问答](data/SQA) 包含 NQ、TriviaQA 和 HotpotQA。
- [TriState-Bench](data/TriState) 每个模型每种条件各有 300 题。不同模型的闭卷回答不同，需要选择对应目录。
- [ClashEval](data/ClashEval) 包含原始段落和十档扰动数据。

| Model | Base | Instruct |
|:--|:--|:--|
| Llama 3 | `Meta-Llama-3-8B` | `Meta-Llama-3-8B-Instruct` |
| Mistral | `Mistral-7B` | `Mistral-7B-Instruct` |
| Gemma 2 | `gemma-2-9b` | `gemma-2-9b-instruct` |

<a id="解码方法"></a>

## 🧠 解码方法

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

CoCoA 沿用 OptCAD 单卡实现，在整个生成过程中屏蔽结束符。EMD 使用 FP32 计算熵和混合分布。

<a id="评测"></a>

## 📏 评测

沿用快速开始中的模型与数据目录。每条命令只加载一次模型，依次运行所选方法。

```bash
ALL_METHODS="greedy_no_ctx greedy cad adacad coiecd cocoa simple_interp grd emd"
METHODS="$ALL_METHODS" bash scripts/inference_tristate_self.sh
METHODS="$ALL_METHODS" bash scripts/inference_sqa_self.sh
METHODS="$ALL_METHODS" bash scripts/inference_clasheval_self.sh
```

标准问答和 TriState-Bench 的输入上限为 4,064 个词元，ClashEval 为 8,192。任一输入超长时跳过整对样本。最多生成 32 个词元，取首个非空行计算 EM 和词元级 F1，多个可接受答案中取最高分。

结果写入 `outputs/<suite>/<model>/<method>/`。`metrics.json` 中的分数范围为 0 到 1，乘以 100 后可与表格比较。

- **标准问答** 对三个数据集等权平均。
- **TriState-Bench** 单独报告 CR 和一致性。
- **ClashEval** 汇总所有保留的题目与扰动强度组合计算抵抗得分，再与纠错得分等权平均。

<a id="推理脚本"></a>

### 🖥️ 推理脚本

沿用快速开始中的 `MODEL` 和 `SPLIT`。单卡脚本默认运行 EMD，可用 `--methods` 选择 GRD 或任意基线。双卡脚本默认依次运行 CAD、AdaCAD 和 CoCoA，使用 FP16，每张卡负责一路输入。双卡结果单独保存在 `outputs/origin/<suite>/<model>/<method>/`。

| 任务 | 单卡 | 双卡 |
| --- | --- | --- |
| 标准问答 | [inference_sqa_self.sh](scripts/inference_sqa_self.sh) | [inference_sqa_origin.sh](scripts/inference_sqa_origin.sh) |
| TriState-Bench | [inference_tristate_self.sh](scripts/inference_tristate_self.sh) | [inference_tristate_origin.sh](scripts/inference_tristate_origin.sh) |
| ClashEval | [inference_clasheval_self.sh](scripts/inference_clasheval_self.sh) | [inference_clasheval_origin.sh](scripts/inference_clasheval_origin.sh) |

```bash
GPU=0 bash scripts/inference_tristate_self.sh --methods grd emd
DEVICE=0,1 bash scripts/inference_tristate_origin.sh
```

<a id="重新评估"></a>

### 📊 重新评估

推理完成后自动生成 `metrics.json`。如需重新评分，将一个或多个方法的结果目录传给对应脚本。单卡和双卡共用评估脚本，无需加载模型。

```bash
bash scripts/eval_sqa.sh outputs/sqa/Meta-Llama-3-8B/emd
bash scripts/eval_tristate.sh outputs/tristate/Meta-Llama-3-8B/emd
bash scripts/eval_clasheval.sh outputs/clasheval/Meta-Llama-3-8B/emd
```

推理直接读取原始数据。任一输入超长就跳过整对，不生成过滤后的输入文件。评估按题号匹配保留的样本，空回答计错。重新评分时会核对样本数，新版结果还会校验题号。

<a id="项目结构"></a>

## 🗂️ 项目结构

- [methods](methods) 包含 GRD、EMD、七个基线及共用的生成逻辑。
- [evaluation](evaluation) 实现答案归一化、精确匹配和词元级 F1。
- [scripts](scripts) 提供六个推理脚本和三个独立评估脚本。

<a id="致谢"></a>

## 🙏 致谢

本研究获得阿里巴巴集团 Alibaba Research Intern Program 支持。

<a id="引用"></a>

## 📝 引用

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
