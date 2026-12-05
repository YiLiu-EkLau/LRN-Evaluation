# Training settings

Resume a run in its existing output directory with the same training and evaluation settings. Use a new output directory when changing the budget or when older results lack a protocol record.

## Five graph benchmarks

Roman-Empire and Amazon-Ratings use accuracy. Questions, Tolokers and Minesweeper use ROC AUC for the positive class. Each run uses all nodes in the public graph and the train, validation and test masks from the same official split column. For split indices 0 through 9, the model initialization and optimization seed equals the split index. All eight families share the input layer, output layer, propagation and normalization parameters of a diagonal template at initialization, wherever tensor shapes agree.

| Setting | DNSD primary audit |
|---|---|
| Model | Eight propagation layers, hidden width 64, stalk dimension 8, directional, odd and per-stalk gate options enabled |
| Families | Identity, Diagonal, Full, Capacity-F, Fixed-F, Resampled-F, Shared-F and Shared-C |
| Optimization | One full-graph Adam update per epoch with training-node cross-entropy, weight decay 0.0005, gradient norm clipped at 1 |
| Learning-rate candidates | 0.001, 0.003, 0.01, 0.03 per dataset, family and split |
| Schedule and stopping | ReduceLROnPlateau on validation score, factor 0.5, patience 20. Restore the first epoch attaining the best validation score. Stop after 100 consecutive epochs without improvement or after epoch 500. |
| Stochastic evaluation during fitting | Resampled-F draws a fresh assignment on each training pass and averages logits from eight passes at validation and test. The deterministic families use one forward pass. |
| Frozen interventions | Identity, fixed edge permutation, and layer mean, plus a native reference. The source/target maps travel together. The fixed permutation uses seed + 1009 * (layer + 1). |

`configs/selected_learning_rates.csv` contains the 400 selected rates, one row per dataset, split, seed and family. These are the validation winners from the 1,600 DNSD candidates. If learning rates tie for the highest validation score, selection keeps the first maximum in grid order. The NSD comparison on Roman-Empire and Minesweeper uses the same ten splits, seeds and epoch budget, with a fixed learning rate of 0.01 for Identity, Diagonal, Full and Capacity-F (80 fits).

The matched-retraining tables use independent Full and Resampled-F refits at their selected rates on all 50 dataset/split combinations. The other six families use their validation-selected grid fits. The frozen-checkpoint analysis uses the original Full grid run at 0.01 for Roman-Empire and Minesweeper, and the selected Full grid run on the other three datasets.

## Five-seed diagonal check in Appendix F

Train the eight-layer diagonal DNSD on official split 0 with seeds 0 through 4, hidden width 64, stalk dimension 8 and learning rate 0.01. Allow up to 500 epochs with early-stopping patience 100.

For each seed, select the checkpoint with the highest validation accuracy on Roman-Empire and the highest validation AUROC on Minesweeper. Evaluate that checkpoint on the test split using the same metric. Summarize the five test scores by their mean and sample standard deviation.

```bash
python datasets/benchmarks.py fetch --datasets roman-empire minesweeper
python -m experiments.run_upstream_dnsd_audit --upstream-root "$DNSD_ROOT" \
  --datasets roman-empire minesweeper --architectures dnsd --models diagonal --depths 8 \
  --protocol anchor --replicates 5 --epochs 500 --patience 100 --lr .01 --wd .0005 \
  --metric auto --data-root "$PWD/datasets/benchmarks" --out-dir results/fixed_split_diagonal --resume
```

## Assignment and optimization checks

`experiments/run_resampling_decomposition.py` refits both families from the paired template. It scores the native assignment, then seeds the inference draws with optimization seed + 1,000,003. It reports the mean and SD of 16 single-draw scores and the score from averaging the first 1, 2, 4, 8 or 16 probability vectors. On Roman-Empire it computes layerwise action statistics and four edge-subset interventions. Feature and degree correlations use up to 20,000 edges sampled with seed 1729.

For the optimization check, runs cross splits 0, 1 and 2 with seeds 101, 102 and 103 on each of Roman-Empire and Questions. Each of the 36 fits uses the learning rate selected for its dataset, split and family in the original grid. Paired differences compare Full and Resampled-F on the same split and optimization seed.

## Controlled frames

Both frame experiments cross alignment values 0, 0.25, 0.5, 0.75 and 1 with seeds 0 through 19. Each seed generates 1,000 balanced examples, eight frames of dimension six, signal magnitude 2 and Gaussian noise SD 0.75. A seeded permutation allocates 500 examples to training, 250 to validation and 250 to test. A fixed checkpoint shuffle uses seed + 991.

| Training objective | Settings |
|---|---|
| Correspondence calibration | Adam fits inverse frame maps to the targets using MSE for 200 steps at LR 0.05. Fit downstream heads on training labels with Adam at LR 0.03, weight decay 0.0001 and 300 steps. Select the head by validation accuracy checked every fifth step and on the last step, taking the latest tie. The nonlinear capacity control has 64 hidden units. |
| Label-only | Jointly fit maps and a linear classifier with binary cross-entropy. The identity replacement refits a linear classifier. Both use Adam at LR 0.02, weight decay 0.0001, 1,000 epochs maximum and patience 150 on validation accuracy, keeping the first best epoch. |

## Directed transfer

Texas uses folds 0 through 9 with the same integer as the Torch, CUDA, NumPy and Python seed. The upstream discrete BundleSheaf uses stalk dimension 3, four layers and 20 hidden channels, left and right weights, activation, normalization and a sparse learner. Input dropout is zero and dropout is 0.7. Train native, fixed and resampled assignment using Adam at LR 0.02 with weight decay 0.005. Keep the lowest validation negative log-likelihood, with patience 200 and 1,500 epochs maximum. Resampled assignment uses the mean probabilities of eight forward passes at validation and test. The full upstream model arguments are in `experiments/run_dsnn_assignment_audit.py`.

## Additional experiments

The [supplementary run instructions](../supplement/README.md) give commands for the additional graph controls, assignment-noise checks and nonlinear readout diagnostics.
