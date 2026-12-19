# Experiment settings

## Circuit and search

Each image is flattened, divided by 255, transformed with `sqrt(x + 1e-8)`, padded to 1,024 entries and L2-normalized. The input is prepared once on 10 qubits. Every layer applies RZ, RY and RZ to each qubit, followed by a CNOT ring. The 128-layer circuit has 3,840 rotation angles and 1,280 CNOTs. Masks apply only to the rotations.

The readout computes a marginal probability `p = (1 - <Z>)/2` for each qubit. Cross-entropy uses the ten marginal logits. Search freezes the random angles and updates the scores with AdamW at 0.0015. The default angles are uniform in [−0.175, 0.175] and the scores are uniform in [−0.01, 0.01].

Both full presets follow the original search schedule. A single dense score-update batch precedes global top-k selection. The search then runs 15 rounds of 98 batches at batch size 512. The training iterator cycles across rounds. A straight-through estimator lets all scores receive gradients, so the retained rotations can change at each update. The diagonal QNG metric uses eight samples per batch, squared frozen angles for the score pullback and damping of 0.001.

Search and fine-tuning select checkpoints by validation accuracy. Test metrics are logged for analysis. Final evaluation uses the full selected test split. Fine-tuning starts at the selected angles, keeps inactive rotations at zero and uses cosine learning-rate decay.

## Choosing a profile

The `paper` preset uses the common schedule described in the paper. Fine-tuning runs for five epochs with an initial learning rate of 0.0015. The dense baseline runs for 20 epochs. For details left unspecified in the paper, this preset uses norm-preserving score preconditioning, zero fine-tuning weight decay, and AdamW with cosine decay and 0.0001 weight decay for the dense baseline.

The `checkpoint` preset captures differences found in the archived configurations. Use it when comparing against the historical runs. The following settings apply to the main uniform-initialization experiments.

| Dataset | Model seed | Active fraction | Fine-tuning epochs | Initial LR | Weight decay |
| --- | --- | --- | ---: | ---: | ---: |
| Both | 40, 41 | All seven | 5 | 0.0005 | 0.0001 |
| Fashion-MNIST | 42 | All seven | 5 | 0.0015 | 0.0001 |
| MNIST | 42 | 0.5 | 15 | 0.0005 | 0.0001 |
| MNIST | 42 | Other six | 5 | 0.0015 | 0 |

For MNIST seed 42 at 50% retention, the archived export's active weights and test loss matched the 15-epoch training checkpoint. Its filename suggested five epochs. The preset follows the matching weights and training arguments.

Other differences in the checkpoint preset are listed below.

- Uniform MNIST seed 42 disables gradient norm preservation at active fractions 0.125, 0.25 and 0.875. At 0.625 it limits intermediate test snapshots to one batch. Final evaluation still covers the full test set.
- For the MNIST initialization sweep, seeds 40 and 41 use 0.0005 with 0.0001 weight decay for Normal and He, and 0.0015 with zero weight decay for Xavier. Seed 42 uses 0.0015 with 0.0001 weight decay for all three.
- Dense MNIST uses AdamW. Seeds 40 and 41 use a uniform range of ±0.1 with cosine decay and 0.0001 weight decay for 20 epochs. Seed 42 uses ±0.175 with a constant learning rate and zero weight decay for 15 epochs. Dense Fashion-MNIST uses Adam at 0.002 with ±0.1 initialization and zero weight decay for 20 epochs. These baseline settings are representative where the original per-seed training arguments were unavailable.

The profiles expose the available protocols. Software, hardware and top-k ties can affect new runs. A full three-seed retraining was outside the release checks.

## Reference accuracy

The values below were recomputed from the archived uniform-initialization checkpoint metrics for model seeds 40, 41 and 42. Each cell gives the mean test accuracy in percent ± sample standard deviation, rounded to two decimals. These values match the paper's appendix. FT denotes fixed-mask fine-tuning.

| Active rotations | MNIST | MNIST + FT | Fashion-MNIST | Fashion-MNIST + FT |
| ---: | ---: | ---: | ---: | ---: |
| 87.5% | 72.50 ± 2.33 | 80.31 ± 0.41 | 61.70 ± 0.76 | 63.81 ± 0.52 |
| 75.0% | 73.68 ± 0.55 | 79.72 ± 0.28 | 62.56 ± 0.84 | 64.72 ± 0.58 |
| 62.5% | 74.97 ± 2.03 | 78.76 ± 1.11 | 60.49 ± 2.27 | 63.08 ± 0.44 |
| 50.0% | 75.24 ± 1.35 | 79.35 ± 0.06 | 62.43 ± 0.28 | 64.31 ± 0.64 |
| 37.5% | 73.68 ± 0.54 | 76.30 ± 0.68 | 63.11 ± 1.14 | 63.33 ± 1.24 |
| 25.0% | 71.15 ± 1.21 | 76.19 ± 0.62 | 60.75 ± 1.15 | 62.93 ± 1.76 |
| 12.5% | 64.32 ± 1.08 | 71.42 ± 0.54 | 56.62 ± 3.41 | 61.71 ± 1.43 |

For each dataset, run the pipeline for each of the seven active fractions and three model seeds. The launcher prints the expanded commands. The example below previews one of the 42 combinations.

```sh
python -m qslth pipeline --profile checkpoint --dataset FashionMNIST --seed 41 --keep 0.375 --dry-run
```

## Ablations

Use `--init normal`, `--init he_normal` or `--init xavier_normal` for the initialization sweep. Normal uses a standard deviation of 0.1. He and Xavier follow the original PyTorch initializers on the flattened rotation tensor.

```sh
python -m qslth pipeline --profile paper --init normal --keep 0.5
python -m qslth pipeline --profile paper --search-update euclidean --keep 0.5
python -m qslth pipeline --profile paper --ft-update qng_diag --keep 0.5
```

The default pairs diagonal QNG score preconditioning with Euclidean AdamW fine-tuning. The two update flags can be varied independently. FLOP reports use analytical estimates and do not measure device latency.

## Export and noise

The pipeline exports the best fine-tuned checkpoint to `pruned.pt`. To export a ticket before fine-tuning, supply `search.pt` instead. For a dense baseline, add `--allow_dense_full_mask`.

```sh
python -m qslth.export --checkpoint_path runs/demo/search.pt --save_path runs/demo/before_ft.pt
python -m qslth.noise --pruned_checkpoint_path runs/demo/pruned.pt --noise_models none,depolarizing,amplitude_damping,bit_flip --train_per_class 2 --test_per_class 1 --batch_size 1 --max_batches 1 --output_csv runs/demo/noise.csv
```

Noise evaluation reads the dataset from the exported checkpoint. The example processes a single image as a functional check. Use `--test_per_class 100 --max_batches 0` for a balanced 1,000-image subset or `--test_per_class 0 --max_batches 0` for the full test split. Remove the training subset limit for the full protocol.

By default noise is applied after each active rotation. The optional `--noise_granularity layer` approximates grouped channels per layer. Use `--eval_mode both` to compare zero-angle gates against omitted rotations. The archived noise evaluator supports individual channels and amplitude-plus-phase decoherence. The original three-channel composite experiment and random-mask baseline scripts were unavailable and are outside this release.
