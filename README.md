# FoMo: Language-Aligned Learning for Zero-Shot and Few-Shot Tabular Inference

Reference implementation for the IEEE ICDM 2026 paper.

Van The Le, Trung Nghia Duong, Quang Dan Tran, Tien Thinh Nguyen,
Nguyen Tu Duc Ngo, Thi Ha Yen Tang

Repository: <https://github.com/MoMo-FoMo/FoMo>

![FoMo overview](fig.png)

**Left:** a tabular encoder and a text encoder are aligned contrastively into one embedding
space, using LLM-written descriptions of each row. **Right:** once that space exists, a
downstream task is a piece of text - binary classification, regression and multi-class
classification are all answered by matching rows against class probes, with optional
few-shot adaptation on the frozen embeddings.

## Abstract

Tabular machine learning typically relies on task-specific supervised models, requiring
labeled data and retraining whenever prediction tasks change. This limits scalability in
dynamic environments where related tabular data support many evolving prediction tasks and
labels are scarce. We propose FoMo, a framework that reformulates tabular learning as
semantic matching between tabular instances and natural-language descriptions by learning a
shared embedding space through contrastive alignment using large language model
(LLM)-generated descriptions. This enables zero-shot inference on new downstream tasks
without task-specific retraining or inference-time LLM reasoning. The learned representation
is reusable across related tasks and supports lightweight few-shot adaptation on frozen
embeddings. To strengthen low-data prediction, we introduce FoMo-Pairwise, a text-guided
pairwise learning approach that converts language-based ranking signals into pairwise
objectives for binary classification and regression, calibrating continuous predictions
through language-defined anchors. Experiments on real-world datasets demonstrate strong
zero-shot and few-shot performance across both classification and regression, while enabling
efficient task switching through reusable embeddings. Initial experiments suggest that
cross-dataset transfer remains challenging, but few-shot adaptation can improve performance,
leaving cross-domain generalization as an open problem.

## Results

**Table II — LendingClub, AUC-ROC, mean over 5 seeds**

| Method | Loan default K=0 | K=32 | High interest rate K=0 | K=32 |
|---|---|---|---|---|
| Best baseline at K=32 | — | 0.624 | — | 0.713 |
| **FoMo-Zero** | **0.638** | — | **0.741** | — |
| **FoMo-Pairwise** | 0.637 | **0.660** | 0.738 | **0.766** |

With **zero** labels, FoMo beats every baseline given **32 labelled examples per class**.

## Quick start

```bash
git clone https://github.com/MoMo-FoMo/FoMo.git && cd FoMo
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Download `accepted_2007_to_2018Q4.csv` from
[Kaggle: Lending Club 2007-2020Q3](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
and put it at `data/lendingclub/accepted_2007_to_2018Q4.csv`. The repository ships code
only — no data, no weights.

```bash
python scripts/prepare_data.py                              # sample, split, template text
python scripts/train.py  --descriptions template --device cuda
python scripts/evaluate.py --descriptions template --device cuda
```

`prepare_data.py` draws 100,000 resolved loans from the first 200,000 rows (seed 42), takes
a stratified 80/20 split, and writes deterministic template descriptions — no API key, no
network.

Training runs at about **1.1 min/epoch** on one A100/H100 and stops early rather than running
all 200 epochs; the published runs ended at 31 epochs (Qwen3-8B, ~35 min) and 108 epochs
(template, ~2 h). Evaluation over the full grid — 3 classification tasks plus regression,
K in {1,2,4,8,16,32,64}, 5 seeds, all baselines — takes ~25 minutes on one H100, or under
two minutes with `--no-baselines`.

Sanity-check the setup first:

```bash
python scripts/evaluate.py --quick --tasks loan_default --no-regression
```

## LLM training descriptions (optional)

The paper's default generator is Qwen3-8B. Point the repo at any OpenAI-compatible endpoint:

```bash
export FOMO_LLM_BASE_URL=http://localhost:8000/v1   # vLLM, Ollama, TGI, OpenAI, ...
export FOMO_LLM_API_KEY=EMPTY
export FOMO_LLM_MODEL=Qwen/Qwen3-8B
python scripts/generate_descriptions.py --generator qwen3-8b
python scripts/train.py --descriptions qwen3-8b --device cuda
```


## Ablations

```bash
python scripts/ablation_probe.py                        # Table VI
python scripts/ablation_descriptions.py --device cuda   # Table VII, needs all three encoders
```

## See the idea in 30 seconds

```bash
python scripts/demo_zero_shot.py
python scripts/demo_zero_shot.py --probe "a borrower likely to repay early"
```

```
Concept                              time      AUC   top-ranked borrower
----------------------------------------------------------------------------------------
loan default (labelled)              79ms    0.638   grade E  dti=0.79  revol=0.67  inc=0.23
high interest rate (labelled)        79ms    0.741   grade B  dti=0.65  revol=0.66  inc=0.26
financially stretched                26ms        —   grade B  dti=0.83  revol=0.79  inc=0.23
thin credit file                     72ms        —   grade B  dti=0.80  revol=0.52  open_acc=0.19
consolidating debt                   20ms        —   grade C  dti=0.52  revol=0.69  inc=0.07
```

The last three concepts have no label anywhere in the dataset and nothing was trained for them.

## Method in brief

**Training** (Section III-C). Each row is rendered into a description built from *features
only* - never labels - with numeric values mapped to quantile-binned descriptors rather than
raw magnitudes, which keeps the text near the sentence encoder's pretraining distribution. A
symmetric InfoNCE loss aligns a 6-block residual-MLP tabular encoder with an
`all-mpnet-base-v2` text encoder whose last two layers are unfrozen. The tabular branch always
sees the full-precision feature vector; the binning affects only the alignment target.

**Zero-shot inference.** Encode a class probe, take the cosine similarity, rank.

**Few-shot inference.** Adaptation happens on frozen embeddings - Tip-Adapter, GDA and TIMO
are supported directly. FoMo-Pairwise adds a Bradley-Terry ranker fitted on pairwise
difference vectors whose preferences come from probe similarity, with the K labelled pairs
entering the same objective at higher weight. For regression the same ranker is calibrated
back onto the target scale through two text anchors of known approximate value, and a ridge
correction switches on at K >= 8.

## Repository layout

```
fomo/
  config.py                 all paths, seeds and hyperparameters in one place
  dataset.py                sample construction, split, description loading
  train.py                  contrastive training loop (Section III-C)
  evaluate.py               K-shot protocol behind Table II
  tables.py                 result JSON -> Markdown / LaTeX
  data/
    prepare_lendingclub.py  preprocessing and template descriptions
    descriptions.py         LLM description generation (env-configured)
    utils.py                feature-type-aware normalisation
  models/clip_model.py      residual-MLP tabular encoder + mpnet text encoder
  probes/lendingclub.py     the task definitions, in English
  fewshot/
    pairwise.py             FoMo-Pairwise (Section III-D)
    gda.py timo.py tip_adapter.py prototype.py lg_gda.py
    baselines.py            LogReg, XGBoost, LightGBM, CatBoost, TabPFN, kNN
  evaluation/metrics.py     AUC / AP / KS / Spearman / MAE / RMSE + timing
scripts/                    command-line entry points
results/paper/              the published numbers, for comparison
```

## Scope of this release

Included: LendingClub (100K rows, 3 classification tasks + interest-rate regression), the
main results table, and both LendingClub ablations.

Not included: the other nine datasets of the full paper (GMSC, UCI Credit, Porto Seguro,
Home Credit, Covertype, Wine Quality, Ames Housing, Beijing PM2.5, Medical Insurance), the
cross-dataset encoder of Section IV-E, the deployment-efficiency benchmark of Table V, and
two Table II baselines that each need their own pipeline — TabLLM (T0-3B serialisation) and
STUNT (a separate self-supervised pretraining stage). Their published numbers remain in
`results/paper/paper_tables.json` for reference.

## Citation

```bibtex
@inproceedings{le2026fomo,
  title     = {FoMo: Language-Aligned Learning for Zero-Shot and Few-Shot Tabular Inference},
  author    = {Le, Van The and Duong, Trung Nghia and Tran, Quang Dan and
               Nguyen, Tien Thinh and Ngo, Nguyen Tu Duc and Tang, Thi Ha Yen},
  booktitle = {IEEE International Conference on Data Mining (ICDM)},
  year      = {2026}
}
```

## Data and licence

Code is released under the MIT licence (see `LICENSE`).

