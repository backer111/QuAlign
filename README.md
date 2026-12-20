# QuAlign

QuAlign ranks candidate links in a knowledge graph using a two-hop subgraph and eight features computed from the support graph. The features describe how often a node takes part in the query relation, how active it is, and how closely its incoming and outgoing relations match those of the two endpoints.

This repository includes the data splits, candidate pools, training code and archived results for QuAlign and 11 baselines. The experiment logs use `QRA` or `GraIL-QRA` for QuAlign. Both `--model QuAlign` and `--model QRA` use the same checkpoints.

## Check the results without a GPU

From the repository root, run the following commands in a Python environment with NumPy.

```bash
python -m pip install numpy
python evaluate.py --verify
```

The check covers 102,212 validation and test queries in 48 candidate pools. It recomputes MRR and Hits@1/3/5/10 from individual ranks for 288 main results and 24 ablations, then checks all 36 macro summaries. AP and ROC-AUC are archived measurements. Recomputing them requires model scores.

| Scenario | QuAlign MRR | QuAlign Hits@10 | Highest baseline MRR | Highest baseline Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| Inductive | 75.33% | 88.88% | 71.54% (MoKGR) | 85.21% (REPORT) |
| Transductive | 76.63% | 91.04% | 72.50% (MoKGR) | 87.01% (REPORT) |

Each percentage gives equal weight to the 12 partitions in that scenario.

## Train and evaluate

The original runs used Linux, Python 3.8 and one visible NVIDIA GPU. Use a separate environment for each row. The pinned DGL packages require compatible legacy wheels and CUDA libraries. Set `LD_LIBRARY_PATH` for the active environment before launching Python.

| Models | Install command | Runtime |
| --- | --- | --- |
| QuAlign, GraIL | `python -m pip install --extra-index-url https://download.pytorch.org/whl/cu117 -r requirements.txt` | PyTorch 2.0.1, CUDA 11.7, DGL 0.4.3 |
| SNRI, ConGLR, LogCo, REPORT, REST, S2DN, MoKGR, HiMod, ILP-SAGE | `python -m pip install -r baselines/requirements.txt` | PyTorch 2.0.1, DGL 0.6.1 with CUDA 11.1 support |
| SiaILP | `python -m pip install -r baselines/requirements-tf.txt` | TensorFlow 2.13.1, CUDA 11.8, cuDNN 8.6 |

```bash
python train.py --model QuAlign --dataset nell_v1 --scenario both
python evaluate.py --model QuAlign --dataset nell_v1 --scenario inductive
python evaluate.py --model QuAlign --dataset nell_v1 --scenario transductive
```

Use `WN18RR_v1`, `fb237_v1` or `nell_v1`, replacing `v1` with `v2`, `v3` or `v4` as needed. The scenario selects the graph, so omit the `_ind` suffix. Evaluate one scenario per command.

Training writes to `runs/MODEL/DATASET` (for example, `runs/QRA/nell_v1`). Weights are generated locally. If you set `--work-dir`, use the same directory for evaluation. QuAlign and GraIL support `--resume`. External adapters train once with both validation scenarios and resume automatically. Keep their work directories inside the repository. Start a fresh directory after changing code or data.

To check an external baseline before a full run, use a separate work directory.

```bash
python train.py --model SNRI --dataset WN18RR_v1 --smoke --work-dir runs/smoke/SNRI
python train.py --model SNRI --dataset WN18RR_v1
python evaluate.py --model SNRI --dataset WN18RR_v1 --scenario inductive
```

## Evaluation protocol

For each test triple, the models predict the head and tail separately. Each query has one true answer and up to 49 filtered negatives. Scores are rounded to eight decimal places and tied candidates receive their mean rank. These are sampled rankings. Only `train.txt` for the selected graph supplies edges for message passing and relation counts. The adapters share the candidate pools in [baselines/inputs](baselines/inputs). QuAlign and GraIL regenerate their candidates and check the order against these pools.

QuAlign uses a fitted residual head on inductive WN18RR and the [role correction](arta/role_support.py) on inductive NELL-995. The remaining settings use the backbone score. The role coefficient of 18 was selected on NELL-995 v4 validation and held fixed across versions. Earlier benchmark results had already been reviewed when this extension was developed.

The [training schedules](protocol/schedules.json) and [baseline settings](protocol/baseline_configs.json) record model-specific budgets. REST on FB15K-237 v3/v4 and SNRI on FB15K-237 v4 use one epoch. Reruns can vary with hardware and software, especially for close scores. For example, replaying a LogCo checkpoint on inductive NELL-995 v1 changed MRR by about 0.88 percentage points while Hits@10 stayed the same. The archive retains the original runs.

## Result files

- [Main metrics](results/main/metrics.csv) use fractions. [Macro averages](results/main/macro_percent.csv) use percentages.
- [Ablations](results/ablation/metrics.csv) compare the original v1 model and three variants before the NELL-995 role correction.
- [Ranks](results/ranks.npz) store twice each rank to preserve half-ranks from ties.
- [Resource measurements](results/resources) separate isolated timings from concurrent training logs. Isolated scoring times exclude graph extraction.

## Sources

The datasets and base implementation derive from [GraIL](https://github.com/kkteru/grail). [Upstream sources](baselines/upstream) contain the model definitions and training settings used by the [adapters](baselines/adapters). These include [SNRI](https://github.com/Tebmer/SNRI), [ConGLR](https://github.com/qikalin/ConGLR), [LogCo](https://github.com/pyd418/LogCo), [REPORT](https://github.com/JiaangL/REPORT), [REST](https://github.com/smart-lty/REST), [SiaILP](https://github.com/canlinzhang/SiaILP), [S2DN](https://github.com/xiaomingaaa/SDN), [MoKGR](baselines/upstream/MoKGR), [HiMod](baselines/upstream/HiMod) and [ILP-SAGE](https://github.com/mohammadRahimi1993/ILP_SAGE). Third-party code and datasets remain subject to their original terms.
