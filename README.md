# Q-SLTH

PyTorch and PennyLane implementation of **[Strong Lottery Ticket Hypothesis for Quantum Neural Networks](https://doi.org/10.1145/3799682.3840880)**, CIKM 2026.

HongKyun Kwon, Hyun Kyu Lee, Joongheon Kim and Sung Whan Yoon

Q-Edge-popup searches for sparse quantum circuits while keeping the randomly initialized rotation angles frozen. It learns one score per rotation, applies a global top-k mask and preconditions score gradients with a diagonal quantum natural gradient (QNG) metric. The selected circuit can be evaluated immediately, fine-tuned with its mask fixed, or exported with inactive rotations removed.

## Quick start

Run these commands from the repository root in a fresh Python environment. The CPU checks used Python 3.14.3 on Windows. The four direct dependencies are pinned in [requirements.txt](requirements.txt).

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m qslth pipeline --profile smoke --out runs/demo
```

The unit tests run offline. The first training run uses torchvision to download MNIST into `data/` if needed. Use `--data-root PATH` to reuse a local directory containing `MNIST/raw/` or `FashionMNIST/raw/`.

The smoke run uses two layers, 20 training/validation images and 10 test images. At 50% retention the exporter should report **30 of 60 rotations** and **20 entanglers**. It compares the exported and masked circuits on four normalized inputs. The tiny run checks execution and circuit equivalence. Its classification accuracy has no benchmarking value.

## Run experiments

| Profile | Purpose | Layers | Search rounds | Fine-tuning |
| --- | --- | ---: | ---: | ---: |
| `smoke` | Quick CPU check, the default | 2 | 1 | 1 epoch |
| `paper` | Uniform protocol described in the paper | 128 | 15 | 5 epochs |
| `checkpoint` | Settings reconstructed from archived runs | 128 | 15 | 5 epochs, one 15-epoch exception |

The full profiles use 50,000 training, 10,000 validation and 10,000 test images. They are computationally expensive. Preview the exact commands with `--dry-run` before starting a full run.

```sh
python -m qslth pipeline --profile paper --dataset MNIST --keep 0.5 --seed 40 --dry-run
python -m qslth pipeline --profile checkpoint --dataset MNIST --keep 0.5 --seed 40 --out runs/mnist40
python -m qslth search --profile paper --dataset FashionMNIST --keep 0.25 --seed 41
python -m qslth dense --profile paper --dataset MNIST --seed 42
```

- `--keep` is the **active fraction** of rotations. For example, `--keep 0.25` keeps 960 of 3,840 rotations in a 128-layer circuit. The lower-level search flag `--target_sparsity` is the fraction removed.
- `--seed` controls model initialization. The preset data seed is 42. Use model seeds 40, 41 and 42 for the three-run comparison.
- The full profiles choose CUDA when available and otherwise use the CPU. Set `--device cpu` or `--device cuda:0` explicitly if needed. Only CPU execution was checked for this release.
- The launcher writes to a fresh directory under `runs/` or the path supplied with `--out`. Use another output directory when repeating a run.

See [experiment settings and archived results](EXPERIMENTS.md) for the learning-rate differences, initialization choices, ablations, noise evaluation and reference values.

## Outputs

| File | Contents |
| --- | --- |
| `search.pt` | Best validation mask, scores, frozen weights and test metrics |
| `latest.pt` | Last evaluated search state |
| `history.csv` | Per-round gate counts, accuracy, loss and estimated FLOPs |
| `finetuned.pt` | Best fixed-mask model with architecture metadata |
| `pruned.pt` | Retained rotation indices and angles, circuit metadata and verification errors |
| `dense.pt` | Dense baseline, produced by the `dense` task |
| `*_param_stats.json` | Parameter distributions and run metadata |

The data, feature cache, trained models and logs are generated locally and excluded from version control.

## Code map

| Module | Role |
| --- | --- |
| [`__main__.py`](qslth/__main__.py) | Experiment presets and command launcher |
| [`data.py`](qslth/data.py) | Seeded splits, amplitude encoding and caching for both datasets |
| [`dense.py`](qslth/dense.py) | Dense baseline, device selection and shared loss |
| [`edge_popup.py`](qslth/edge_popup.py) · [`search.py`](qslth/search.py) | Frozen angles, learnable scores, masks and iterative search |
| [`qng.py`](qslth/qng.py) | Diagonal Fubini–Study metric shared by search and fine-tuning |
| [`finetune.py`](qslth/finetune.py) | Fixed-mask fine-tuning |
| [`export.py`](qslth/export.py) · [`noise.py`](qslth/noise.py) | Gate removal, equivalence checks and noise experiments |
| [`stats.py`](qslth/stats.py) | Parameter and mask reports |

Use `python -m qslth --help` for the launcher and `python -m qslth.search --help` for the lower-level research options. The individual modules retain independent defaults. Use the launcher to apply a complete preset.

## Citation

```bibtex
@inproceedings{kwon2026qslth,
  title     = {Strong Lottery Ticket Hypothesis for Quantum Neural Networks},
  author    = {Kwon, HongKyun and Lee, Hyun Kyu and Kim, Joongheon and Yoon, Sung Whan},
  booktitle = {Proceedings of the 35th ACM International Conference on Information and Knowledge Management},
  year      = {2026},
  doi       = {10.1145/3799682.3840880}
}
```
