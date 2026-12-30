# RFC: histogram gradient boosting in `std.ml`

* Status: implemented
* Pull request: #43
* Issues: telvax/telvax#499
* Implementation: telvax/telvax#610

## Summary

Add a histogram-based gradient boosting decision tree (GBDT) to `std.ml` for binary
classification, multiclass classification and regression over typed `Table` / `Features`, with
log loss and AUC, early stopping, deterministic seeds, feature importances and a model that
`std.model.save` can write.

## Motivation

`std.ml` has linear and logistic models, SVM, KNN, Naive Bayes and random forests, and `std.nn`
(#490) covers small neural networks. None of them wins tabular competitions: the winning
solutions of Playground S6E12, House Prices and most Kaggle tabular tasks use LightGBM, XGBoost
or CatBoost. A forest or a logistic regression cannot match them, so a "Telvax scores better"
claim is not defensible today.

The program we want to write:

```telvax
type Row:
    age: Float
    income: Float
    zone: Text
    churned: Bool

fn fit_and_score(path: Text) -> Text:
    let t: Table[Row] = std.table.read_csv(path)
    let (train, valid) = std.ml.split(t, 0.2, 42)
    let f = std.ml.Features.fit(train, "churned", ["age", "income"], ["zone"])
    let model = std.ml.GBDT.fit(f.transform(train), train.churned, {
        "objective": "binary", "learning_rate": 0.1, "n_estimators": 200,
        "max_depth": 3, "min_child_weight": 1.0, "reg_lambda": 1.0,
        "max_bins": 64, "seed": 42, "early_stopping_rounds": 10,
        "validation": f.transform(valid), "validation_target": valid.churned,
    })
    let p = model.predict_proba(f.transform(valid))
    f"{model.best_iteration()} {std.ml.roc_auc(valid.churned, p):.3f} {model.importances()}"
```

The model is an opaque `std.ml.GBDT` value like the existing `std.ml.Scaler`. Its parameters and
tree structure are plain values (tensors and lists), so `std.model.save(model, path)` writes the
fitted preprocessing together with the trees and the serving program loads both.

## Design

### 1. Inputs and fitting contract

`GBDT.fit(x, y, params)` takes a typed `Tensor[f32, N, D]` (the output of `Features.transform`)
and a label tensor or list. Like the rest of `std.ml`, it fits only on the rows it is given and
applies what it learned to other rows; `Features.fit` already refuses a target passed as a
feature. A convenience `GBDT.fit_table(train: Table[Row], target: Text, numeric: List[Text],
categorical: List[Text], params)` fits the `Features` step and the trees in one call and keeps
the preprocessing inside the model. Both forms are diagnostic-supported.

### 2. Histogram split search

Each feature is discretized into at most `max_bins` quantile bins, computed once on the training
rows and stored in the model. For each node, one histogram per class (or one for regression) of
the gradient and the Hessian is built over the binned features; the best split is the one with
the largest gain:

```
gain = 0.5 * (GL² / (HL + λ) + GR² / (HR + λ) - (GL+GR)² / (HL+HR+λ)) - γ
```

Missing values go to the side with the larger gain, as in LightGBM; `min_child_weight` and
`max_depth` limit growth. Columns are considered in a deterministic order derived from the seed,
so the same seed gives the same trees on every run. GPU training is out of scope (see #487);
the split search reuses the native table path of #409 when it is available.

### 3. Objectives

* `binary`: logistic loss, gradient `p - y`, Hessian `p*(1-p)`, one tree per iteration,
  `predict_proba` returns the probability of the positive class.
* `multiclass`: softmax cross entropy, one tree per class per iteration; labels are encoded in
  sorted order by `LabelEncoder`.
* `regression`: squared error, gradient `pred - y`, Hessian 1.

`log_loss(y, p)` and `roc_auc(y, score)` work on the model's outputs with the existing `std.ml`
metric definitions. `early_stopping_rounds` watches the validation log loss (or RMSE) and keeps
the best iteration; without a validation split all `n_estimators` trees are kept.

### 4. Outputs and model value

* `predict(x) -> Tensor[f32, N]` — labels for classification, values for regression.
* `predict_proba(x) -> Tensor[f32, N]` for binary, `Tensor[f32, N, C]` for multiclass.
* `importances() -> Map[Text, Float]` — normalized split gain per feature, in the order of the
  `Features` names.
* `best_iteration() -> Int`, `n_trees() -> Int`, `feature_names() -> List[Text]`.

The opaque handle holds the bin edges, the trees, the classes and the best iteration. Its fields
are plain values that `std.model` already knows how to write; loading checks the shape and
version of the file before it is used. No pickle-like execution of model files.

### 5. Verification

* Determinism: two fits with the same seed produce byte-identical predictions and importances;
  a different seed changes them.
* Contract: fitting refuses a target used as a feature, an unknown objective, non-finite or
  empty data, and a validation split with a class absent from training.
* Parity: `tests/sklearn` data and the Playground S6E12 sample are scored with LightGBM under the
  fixed parameters above; Telvax's log loss, AUC and RMSE match to three decimals. The Python
  script that produces the reference numbers is checked in with the fixture, so the comparison
  is reproducible without network access.
* Benchmark: a `benchmarks/gbdt` case follows #408 and reports train and predict time against
  Python LightGBM on the same data and the same core count.

## Alternatives

* **Wrap LightGBM as a capability.** Exact parity, but reintroduces a Python/C++ dependency and
  does not give a native path or typed `Table` inputs; #0036 covers that pattern for ONNX.
* **Use the random forest of `std.ml`.** Already present, but averaging trees without boosting
  gradients loses the accuracy that makes tabular competitions interesting.
* **Exact split search.** Simpler to reason about but too slow on the datasets the issue targets;
  histogramming is what the winning libraries do.
* **CatBoost-style target statistics and GPU training.** Explicitly out of scope; both need their
  own design and hardware we cannot test here.

## Open questions

* Should missing values be a separate bin or always go to one side? The first implementation
  picks the better side, matching LightGBM's default; the separate bin can follow.
* Should `min_data_in_leaf` count rows or Hessian weight? The first implementation counts rows,
  while `min_child_weight` counts Hessian.
* Multi-thread split search is useful but would make seeds harder to reproduce; the first
  implementation is single-threaded and deterministic.
