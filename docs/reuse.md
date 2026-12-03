# Evaluate your own sheaf model

Install the package from the repository root with `python -m pip install -e .`. The public API accepts PyTorch models and user-supplied prediction and scoring functions. The [CPU example](../examples/custom_sheaf.py) includes a complete one-layer sheaf model, split generation, checkpoint selection, map interventions and retraining.

## Track map learning

Select the parameters of the module that builds your restriction maps. Capture the same names at initialization and after restoring your validation-selected checkpoint.

```python
from lrn_evaluation import map_snapshot, map_movement

initial = map_snapshot(model.maps.named_parameters())
# Train the model and restore the checkpoint selected on validation.
final = map_snapshot(model.maps.named_parameters())
rms_change = map_movement(initial, final)
```

Snapshots own their tensors. The reported RMS weights each scalar parameter equally. For a model that has already been trained, an archived copy of its initialization also supplies the first snapshot.

## Intervene on a frozen checkpoint

Supply `predict(model, graph, mode)` and `score(predictions, graph)` to `audit_checkpoint`. The scorer returns a higher-is-better value on the same held-out examples in every mode. Use the scoring convention of your task. `node_score` implements accuracy and binary AUROC for node logits; you can supply a different scorer directly.

For custom models, insert the following call **after the layer predicts its source and target maps and before it propagates messages**:

```python
from lrn_evaluation import intervene_maps

source, target = intervene_maps(source, target, mode, permutation=permutation)
```

Use `permutation=None` for native, identity and mean. For shuffle, pass a fixed ordering of all edge indices for that graph and layer. The same permutation moves the source and target maps together. The helper accepts scalar maps `[E]`, diagonal maps `[E, d]` and dense maps `[E, d_out, d_in]`; dense identity replacement requires square maps. Restrict the `modes` argument of `audit_checkpoint` to the interventions supported by the architecture. With the checkpoint in evaluation mode, compare native logits from the adapter with those from the model's original forward pass.

```python
from lrn_evaluation import audit_checkpoint, node_score

def predict(model, graph, mode):
    return model(graph, mode)

def score(logits, graph):
    return node_score(logits, graph.y, graph.test_mask, "roc_auc")

report = audit_checkpoint(model, graph, predict=predict, score=score)
```

The returned DataFrame has columns `mode`, `score` and `drop`. A positive drop means that the intervention lowered the score on this checkpoint. The checkpoint can be evaluated independently of map snapshots and retraining.

### Existing DNSD or NSD checkpoint

For a fitted model from the pinned upstream source or a compatible Full model trained by the paper scripts, use the [DNSD adapter](../lrn_evaluation/dnsd.py) with an explicit benchmark metric:

```python
from lrn_evaluation.dnsd import audit_dnsd_checkpoint

report = audit_dnsd_checkpoint(model, graph, mask=graph.test_mask, metric="roc_auc", seed=0)
```

To evaluate the weights saved by the single-model command in the [paper training guide](core-audit.md), install the library in that environment and run from the repository root:

```bash
python examples/audit_dnsd.py --upstream-root "$DNSD_ROOT" --dataset minesweeper --split 0 \
  --checkpoint results/minesweeper_full/checkpoints/minesweeper_s0_seed0_full.pt
```

## Compare retrained model families

The training callback creates a fresh model for each candidate, selects its checkpoint by validation performance, and returns its validation score and a zero-argument function that evaluates that checkpoint on the test split. The runner calls the test function for the validation winner in each family. It also accepts a pair of scalar scores from an existing training routine.

```python
from lrn_evaluation import run_matched_retraining, summarize_pairs

# fit_score(dataset, split, seed, family, config) is your training routine.
selected = run_matched_retraining(
    dataset="my_graph", split_seeds=[(0, 0), (1, 1), (2, 2)],
    families=["full", "shared"], candidates=[{"lr": 0.01}, {"lr": 0.03}],
    fit_score=fit_score,
)
print(summarize_pairs(selected, baseline="full"))
```

Match the data masks, training budget, model-selection rules and shared backbone initialization across families. Set the supplied seed before each fit. The callback defines what the control changes in your architecture. A shared grid gives each family the same candidate settings. You can also pass one grid per family, or a single fixed configuration `[{}]`. Validation ties select the first candidate. For a minimized validation loss, set `maximize=False`. The reported test difference always uses baseline minus control in the test metric's own units.

### Summarize existing fits

Provide one validation-selected test score per `dataset, split, seed, family`. Any number of datasets and matched split/seed pairs can be used. Each dataset needs its baseline and at least one control. Analyze different metrics and training protocols separately.

```python
import pandas as pd
from lrn_evaluation import summarize_pairs

scores = pd.read_csv("selected_test_scores.csv")
summary = summarize_pairs(scores, baseline="full")
```

The input columns are `dataset, split, seed, family, test_score`. From the command line, the equivalent is `lrn-pairs selected_test_scores.csv --baseline full`. The summary averages paired seed differences within each split before averaging over splits. It reports the number of observations and splits, each family's mean score and the signed difference. The default individual 95% Student t interval uses splits as the statistical units. Simultaneous bounds use a Bonferroni correction across the tested controls within a dataset. With one split, means and differences are available and interval endpoints are undefined.
