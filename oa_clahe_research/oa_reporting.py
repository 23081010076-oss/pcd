"""Build validation and test evidence from checked prediction CSVs."""

from datetime import datetime, timezone
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from oa_training import (
    apply_scenario,
    artifact_lock,
    atomic_json,
    atomic_output,
    infer_test,
    read_image,
    resize_grayscale,
    sha256_file,
    validate_complete_run,
)


GRADES = tuple(range(5))
PROBABILITIES = [f"prob_{grade}" for grade in GRADES]
PREDICTION_COLUMNS = ["sample_id", "y_true", "y_pred", *PROBABILITIES]
METRIC_COLUMNS = ["macro_f1", "accuracy", "loss"]
TOLERANCE = 1e-6


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(frame, path, *, index=False):
    with atomic_output(path) as temporary:
        frame.to_csv(temporary, index=index)


def _save_figure(fig, path):
    try:
        with atomic_output(path) as temporary:
            fig.savefig(temporary, format="png", dpi=170, bbox_inches="tight")
    finally:
        plt.close(fig)


def _validated_predictions(path, manifest, subset):
    """Require one probability vector and the manifest label for every sample."""
    predictions = pd.read_csv(path, dtype={"sample_id": str}, float_precision="round_trip")
    missing = set(PREDICTION_COLUMNS) - set(predictions.columns)
    if missing:
        raise ValueError(f"{path} tidak memiliki kolom {sorted(missing)}.")
    expected = manifest.loc[manifest["split"].eq(subset), ["sample_id", "label"]]
    if expected.empty or expected["sample_id"].duplicated().any():
        raise ValueError(f"Manifest subset {subset} kosong atau memiliki sample_id ganda.")
    ids = predictions["sample_id"]
    if ids.isna().any() or ids.duplicated().any() or set(ids) != set(expected["sample_id"]):
        raise ValueError(f"sample_id di {path} tidak cocok dengan manifest subset {subset}.")

    truth = pd.to_numeric(expected.set_index("sample_id").loc[ids, "label"], errors="raise").to_numpy()
    reported_truth = pd.to_numeric(predictions["y_true"], errors="raise").to_numpy()
    predicted = pd.to_numeric(predictions["y_pred"], errors="raise").to_numpy()
    probabilities = predictions[PROBABILITIES].to_numpy(dtype=np.float64)
    if not np.array_equal(reported_truth, truth) or not np.isin(truth, GRADES).all():
        raise ValueError(f"y_true di {path} tidak cocok dengan label KL 0–4 pada manifest.")
    if not (
        np.isfinite(probabilities).all()
        and ((probabilities >= 0) & (probabilities <= 1)).all()
        and np.allclose(probabilities.sum(axis=1), 1, atol=TOLERANCE, rtol=0)
        and np.array_equal(predicted, probabilities.argmax(axis=1))
    ):
        raise ValueError(f"Probabilitas atau y_pred di {path} tidak valid.")

    predictions[PROBABILITIES] = probabilities
    return predictions.assign(y_true=truth.astype(np.int64), y_pred=predicted.astype(np.int64))[PREDICTION_COLUMNS]


def _prediction_metrics(path, manifest, subset):
    predictions = _validated_predictions(path, manifest, subset)
    truth = predictions["y_true"].to_numpy()
    predicted = predictions["y_pred"].to_numpy()
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=GRADES, zero_division=0
    )
    counts = confusion_matrix(truth, predicted, labels=GRADES)
    if counts.sum() != len(predictions) or not np.array_equal(counts.sum(axis=1), support):
        raise ValueError(f"Support dan matriks kebingungan di {path} tidak konsisten.")
    per_class = pd.DataFrame(
        {
            "label": GRADES,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "prediction_count": counts.sum(axis=0),
            "no_predictions": counts.sum(axis=0) == 0,
        }
    )
    metrics = {"macro_f1": float(f1.mean()), "accuracy": float(accuracy_score(truth, predicted))}
    return metrics, per_class, counts


def _check_scores(metrics, recorded, path):
    for name in ("macro_f1", "accuracy"):
        if not np.isclose(metrics[name], recorded[name], atol=TOLERANCE, rtol=0):
            raise ValueError(f"{name} dari {path} berbeda dengan metadata run.")


def _plot_confusion(counts, output_dir, subset, scenario, seed):
    frame = pd.DataFrame(counts, index=GRADES, columns=[f"pred_KL{n}" for n in GRADES])
    frame.index.name = "aktual_KL"
    frame = frame.assign(subset=subset, scenario=scenario, seed=seed)
    _write_csv(frame, output_dir / "confusion_matrix.csv", index=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.7), layout="constrained")
    img = ax.imshow(counts, cmap="Blues")
    half_max = counts.max() / 2
    for actual, predicted in np.ndindex(counts.shape):
        count = counts[actual, predicted]
        color = "white" if count > half_max else "black"
        ax.text(predicted, actual, str(count), ha="center", va="center", color=color)
    labels = [f"KL {grade}" for grade in GRADES]
    ax.set(xticks=GRADES, yticks=GRADES, xticklabels=labels, yticklabels=labels)
    ax.set(xlabel="Grade prediksi", ylabel="Grade aktual")
    ax.set_title(f"Matriks kebingungan pada {subset} · {scenario} · seed {seed}")
    fig.colorbar(img, ax=ax, label="Jumlah citra")
    _save_figure(fig, output_dir / "confusion_matrix.png")


def _pairs(config):
    return [(scenario, seed) for scenario in config["scenarios"] for seed in config["seeds"]]


def _run_name(scenario, seed):
    return f"{scenario}_seed{seed}"


def _validation_runs(experiment_dir, config, provenance):
    expected = {_run_name(*pair): pair for pair in _pairs(config)}
    runs = {}
    for run_dir in sorted(experiment_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        metadata_path = run_dir / "settings.json"
        if not metadata_path.is_file():
            continue
        metadata = _read_json(metadata_path)
        pair = (metadata["scenario"], metadata["seed"])
        if pair in runs:
            raise ValueError(f"Pasangan skenario dan seed ganda pada {runs[pair].name}, {run_dir.name}.")
        runs[pair] = run_dir
    unexpected = sorted(run_dir.name for pair, run_dir in runs.items() if expected.get(run_dir.name) != pair)
    missing = [name for name in expected if not (experiment_dir / name / "status.json").is_file()]
    incomplete = []
    for name in expected.keys() - set(missing):
        if _read_json(experiment_dir / name / "status.json").get("status") != "complete":
            incomplete.append(name)
    if unexpected or missing or incomplete:
        raise ValueError(
            f"Matriks run tidak lengkap. Hilang={missing}, belum selesai={sorted(incomplete)}, "
            f"di luar konfigurasi atau salah nama={unexpected}."
        )
    for name, (scenario, seed) in expected.items():
        run_dir = experiment_dir / name
        yield scenario, seed, run_dir, validate_complete_run(run_dir, provenance, scenario, seed)


def _trace(experiment_dir, run_dir, path, provenance, subset, scenario, seed, epoch):
    checkpoint = run_dir / "best.pt"
    return {
        "subset": subset,
        "scenario": scenario,
        "seed": seed,
        "epoch": epoch,
        "checkpoint": checkpoint.relative_to(experiment_dir).as_posix(),
        "checkpoint_sha256": sha256_file(checkpoint),
        "predictions": path.relative_to(experiment_dir).as_posix(),
        "predictions_sha256": sha256_file(path),
        **_tabular_provenance(provenance),
    }


def _tabular_provenance(provenance):
    return {
        key: value for key, value in provenance.items()
        if key.endswith("_sha256") or key == "experiment_id"
    }


def _annotate_classes(per_class, trace):
    return per_class.assign(**trace)[[*trace, *per_class.columns]]


def _aggregate(frame, group_columns, metric_columns):
    grouped = frame.groupby(group_columns, sort=False, dropna=False)
    mean = grouped[metric_columns].mean().add_suffix("_mean")
    sd = grouped[metric_columns].std(ddof=1).add_suffix("_sd")
    return grouped.size().rename("seed_count").to_frame().join([mean, sd]).reset_index()


def _plot_validation(comparison, summary, config, experiment_dir):
    scenarios = list(config["scenarios"])
    x = np.array([0, *(config["scenarios"][scenario] for scenario in scenarios[1:])])
    fig, ax = plt.subplots(figsize=(8.4, 4.7), layout="constrained")
    offsets = np.linspace(-0.12, 0.12, len(config["seeds"])) if len(config["seeds"]) > 1 else [0]
    for seed, offset in zip(config["seeds"], offsets, strict=True):
        scores = comparison.loc[comparison["seed"].eq(seed)].set_index("scenario").loc[scenarios, "macro_f1"]
        ax.scatter(x + offset, scores, s=36, label=f"Seed {seed}", zorder=3)
    statistics = summary.set_index("scenario").loc[scenarios]
    mean = statistics["macro_f1_mean"].to_numpy()
    sd = statistics["macro_f1_sd"].to_numpy()
    has_sd = np.isfinite(sd)
    if has_sd.any():
        ax.errorbar(x[has_sd], mean[has_sd], yerr=sd[has_sd], fmt="none", color="black", capsize=4)
    ax.plot(x[1:], mean[1:], color="black", alpha=0.55, zorder=1)
    ax.scatter(x, mean, color="black", marker="D", s=19, label="Rerata ± SD" if has_sd.any() else "Rerata")
    ax.axvline(0.5, color="0.8", linestyle="--", linewidth=1)
    clahe_labels = [f"{scenario}\n{value:g}" for scenario, value in zip(scenarios[1:], x[1:], strict=True)]
    tick_labels = ["B0\nBaseline", *clahe_labels]
    ax.set(xticks=x, xticklabels=tick_labels, xlabel="Clip limit CLAHE", ylabel="Macro-F1")
    mode = " (pilot)" if config["mode"] == "pilot" else ""
    ax.set_title(f"Macro-F1 validasi B0 dan empat skenario CLAHE{mode}")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="best")
    _save_figure(fig, experiment_dir / "validation_macro_f1.png")


def report_validation(experiment_dir, manifest, config, provenance):
    """Verify every expected run and export validation comparisons and KL metrics."""
    experiment_dir = Path(experiment_dir)
    with artifact_lock(experiment_dir / ".selection.lock"):
        return _report_validation(experiment_dir, manifest, config, provenance)


def _report_validation(experiment_dir, manifest, config, provenance):
    comparison = []
    classes = []
    for scenario, seed, run_dir, best in list(_validation_runs(experiment_dir, config, provenance)):
        path = run_dir / "val" / "predictions.csv"
        scores, per_class, counts = _prediction_metrics(path, manifest, "val")
        _check_scores(scores, {name: best[f"val_{name}"] for name in scores}, path)
        trace = _trace(experiment_dir, run_dir, path, provenance, "val", scenario, seed, best["epoch"])
        comparison.append({
            **trace, "clip_limit": config["scenarios"][scenario], **scores, "loss": best["val_loss"],
        })
        classes.append(_annotate_classes(per_class, trace))
        _plot_confusion(counts, path.parent, "val", scenario, seed)
    comparison = pd.DataFrame(comparison)

    baseline = comparison.loc[comparison["scenario"].eq("B0")].set_index("seed")["macro_f1"]
    comparison["delta_macro_f1_vs_b0"] = comparison["macro_f1"] - comparison["seed"].map(baseline)
    summary = _aggregate(
        comparison, ["subset", "scenario", "clip_limit"], [*METRIC_COLUMNS, "delta_macro_f1_vs_b0"],
    )
    delta_columns = ["subset", "scenario", "seed", "clip_limit", "macro_f1", "delta_macro_f1_vs_b0"]
    deltas = comparison.loc[comparison["scenario"].ne("B0"), delta_columns].copy()
    deltas["b0_macro_f1"] = deltas["seed"].map(baseline)

    _write_csv(comparison, experiment_dir / "validation_comparison.csv")
    _write_csv(summary, experiment_dir / "validation_summary.csv")
    _write_csv(deltas, experiment_dir / "validation_delta.csv")
    per_class = pd.concat(classes, ignore_index=True)
    _write_csv(per_class, experiment_dir / "validation_per_class.csv")
    _plot_validation(comparison, summary, config, experiment_dir)
    return comparison


def freeze_selection(experiment_dir, validation, config, provenance):
    """Choose one scenario from validation and persist an immutable selection."""
    if config["mode"] != "final":
        raise ValueError("Seleksi checkpoint untuk test memerlukan mode final.")
    experiment_dir = Path(experiment_dir)
    with artifact_lock(experiment_dir / ".selection.lock"):
        return _freeze_selection(experiment_dir, validation, config, provenance)


def _freeze_selection(experiment_dir, validation, config, provenance):
    comparison_path = experiment_dir / "validation_comparison.csv"
    persisted = pd.read_csv(
        comparison_path,
        dtype={key: str for key in _tabular_provenance(provenance)},
        float_precision="round_trip",
    )
    try:
        pd.testing.assert_frame_equal(persisted, validation, check_dtype=False, check_exact=True)
    except AssertionError as exc:
        raise ValueError(f"Tabel validasi tidak cocok dengan {comparison_path}.") from exc
    pairs = list(zip(validation["scenario"], validation["seed"], strict=True))
    if len(pairs) != len(set(pairs)) or set(pairs) != set(_pairs(config)):
        raise ValueError("Seleksi memerlukan tepat satu hasil validasi untuk setiap pasangan final.")
    if set(validation["subset"]) != {"val"} or any(
        not validation[name].eq(value).all() for name, value in _tabular_provenance(provenance).items()
    ):
        raise ValueError("Subset atau identitas eksperimen pada tabel seleksi tidak cocok.")

    order = list(config["scenarios"])
    means = validation.groupby("scenario")[["macro_f1", "loss"]].mean()
    # Stable sorting retains the configured scenario order when both scores tie.
    ranking = sorted(order, key=lambda name: (-means.at[name, "macro_f1"], means.at[name, "loss"]))
    selected = ranking[0]
    rows = validation.loc[validation["scenario"].eq(selected)].set_index("seed")
    checkpoint_columns = [
        "epoch", "checkpoint", "checkpoint_sha256", "predictions", "predictions_sha256", "macro_f1", "loss",
    ]
    checkpoints = rows.loc[config["seeds"], checkpoint_columns].reset_index().to_dict("records")
    payload = {
        **provenance,
        "subset": "val",
        "scenario": selected,
        "rule": ["macro_f1_mean_desc", "loss_mean_asc", "scenario_order"],
        "scenario_order": order,
        "ranking": [
            {
                "scenario": name,
                "macro_f1_mean": float(means.at[name, "macro_f1"]),
                "loss_mean": float(means.at[name, "loss"]),
            }
            for name in ranking
        ],
        "validation_comparison_sha256": sha256_file(comparison_path),
        "checkpoints": checkpoints,
    }
    path = experiment_dir / "selection.json"
    if path.is_file():
        frozen = _read_json(path)
        if "frozen_at_utc" not in frozen or frozen != {**payload, "frozen_at_utc": frozen["frozen_at_utc"]}:
            raise ValueError(f"Seleksi yang dibekukan di {path} berbeda dengan hasil validasi saat ini.")
    else:
        frozen = {**payload, "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        atomic_json(path, frozen)
    return frozen


def _checked_checkpoint(experiment_dir, scenario, checkpoint, provenance):
    seed = checkpoint["seed"]
    run_dir = experiment_dir / _run_name(scenario, seed)
    best = validate_complete_run(run_dir, provenance, scenario, seed)
    checkpoint_path = run_dir / "best.pt"
    if (
        checkpoint["checkpoint"] != checkpoint_path.relative_to(experiment_dir).as_posix()
        or checkpoint["checkpoint_sha256"] != sha256_file(checkpoint_path)
        or checkpoint["epoch"] != best["epoch"]
    ):
        raise ValueError(f"Checkpoint {scenario} seed {seed} tidak cocok dengan selection.json.")
    return run_dir


def classification_examples(experiment_dir, manifest, dataset_root, config, scenario, seed, subset):
    """Show one deterministic example per actual KL grade from a completed run."""
    if subset not in {"val", "test"}:
        raise ValueError("Contoh klasifikasi memerlukan subset val atau test.")
    if (scenario, seed) not in _pairs(config):
        raise ValueError(f"Pasangan skenario {scenario}, seed {seed} di luar konfigurasi.")
    required_columns = {"sample_id", "label", "split", "relative_path"}
    missing = required_columns - set(manifest.columns)
    if missing:
        raise ValueError(f"Manifest contoh klasifikasi tidak memiliki kolom {sorted(missing)}.")

    experiment_dir = Path(experiment_dir)
    metadata = _read_json(experiment_dir / "experiment.json")
    provenance = metadata["provenance"]
    saved_config = metadata["config"]
    run_dir = experiment_dir / _run_name(scenario, seed)
    predictions_path = run_dir / subset / "predictions.csv"
    if subset == "val":
        validate_complete_run(run_dir, provenance, scenario, seed)
    else:
        selection_path = experiment_dir / "selection.json"
        selection = _read_json(selection_path)
        checkpoint = next((row for row in selection["checkpoints"] if row["seed"] == seed), None)
        if selection["scenario"] != scenario or checkpoint is None:
            raise ValueError(f"Tidak ada checkpoint test terpilih untuk {scenario}, seed {seed}.")
        _checked_checkpoint(experiment_dir, scenario, checkpoint, provenance)
        status = _read_json(predictions_path.parent / "status.json")
        expected = {
            **provenance, "status": "complete", "subset": subset, "scenario": scenario, "seed": seed,
            "selection_sha256": sha256_file(selection_path), "checkpoint_sha256": checkpoint["checkpoint_sha256"],
            predictions_path.name: sha256_file(predictions_path),
        }
        if any(status.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Prediksi test belum selesai atau berubah di {predictions_path}.")

    predictions = _validated_predictions(predictions_path, manifest, subset)
    examples = predictions.sort_values(["y_true", "sample_id"]).drop_duplicates("y_true").reset_index(drop=True)
    paths = manifest.loc[manifest["split"].eq(subset)].set_index("sample_id")["relative_path"]
    root = Path(dataset_root).resolve()
    figure = Figure(figsize=(2.45 * len(examples), 3.25), layout="constrained")
    figure.suptitle(f"Contoh klasifikasi CNN · {subset} · {scenario} · seed {seed}")
    axes = figure.subplots(1, len(examples), squeeze=False)[0]
    for axis, example in zip(axes, examples.itertuples(index=False), strict=True):
        relative_path = paths.at[example.sample_id]
        if not isinstance(relative_path, str) or not relative_path or Path(relative_path).anchor:
            raise ValueError(f"Path citra contoh tidak relatif untuk {example.sample_id}: {relative_path}")
        image_path = (root / relative_path).resolve()
        if not image_path.is_relative_to(root) or not image_path.is_file():
            raise ValueError(f"Path citra contoh tidak valid untuk {example.sample_id}: {image_path}")
        image = resize_grayscale(read_image(image_path), saved_config["image_size"])
        image = apply_scenario(image, saved_config["scenarios"][scenario], saved_config["tile_grid"])
        confidence = getattr(example, f"prob_{example.y_pred}")
        axis.imshow(image, cmap="gray", vmin=0, vmax=255)
        axis.set_axis_off()
        axis.set_title(f"Aktual KL {example.y_true} · Prediksi KL {example.y_pred}\nProbabilitas {confidence:.1%}")
    return examples, figure, predictions_path


def _test_predictions(experiment_dir, run_dir, scenario, checkpoint, manifest, dataset_root, config, provenance):
    seed = checkpoint["seed"]
    output_dir = run_dir / "test"
    pred_path = output_dir / "predictions.csv"
    meta_path = output_dir / "metrics.json"
    status_path = output_dir / "status.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    context = {
        **provenance,
        "subset": "test",
        "scenario": scenario,
        "seed": seed,
        "selection_sha256": sha256_file(experiment_dir / "selection.json"),
        "checkpoint_sha256": checkpoint["checkpoint_sha256"],
    }
    recorded = _read_json(status_path) if status_path.is_file() else {}
    if recorded.get("status") == "complete":
        if any(recorded.get(name) != value for name, value in context.items()) or any(
            not path.is_file() or recorded.get(path.name) != sha256_file(path) for path in (pred_path, meta_path)
        ):
            raise ValueError(f"Artefak test yang sudah selesai berubah di {output_dir}.")
        saved = _read_json(meta_path)
    else:
        atomic_json(status_path, {**context, "status": "running"})
        predictions, saved = infer_test(manifest, dataset_root, config, run_dir, provenance)
        _write_csv(predictions, pred_path)

    scores, per_class, counts = _prediction_metrics(pred_path, manifest, "test")
    _check_scores(scores, saved, pred_path)
    loss = saved["loss"]
    if not np.isfinite(loss) or loss < 0:
        raise ValueError(f"Loss test tidak valid di {output_dir}.")

    trace = _trace(experiment_dir, run_dir, pred_path, provenance, "test", scenario, seed, checkpoint["epoch"])
    record = {**trace, **scores, "loss": float(loss)}
    if recorded.get("status") != "complete":
        atomic_json(meta_path, record)
        atomic_json(status_path, {
            **context,
            "status": "complete",
            pred_path.name: sha256_file(pred_path),
            meta_path.name: sha256_file(meta_path),
        })
    _plot_confusion(counts, output_dir, "test", scenario, seed)
    return record, _annotate_classes(per_class, trace)


def report_test(experiment_dir, selection, manifest, dataset_root, config, provenance):
    """Evaluate only the frozen final checkpoints and reuse verified test predictions."""
    if config["mode"] != "final":
        raise ValueError("Evaluasi test memerlukan mode final.")
    experiment_dir = Path(experiment_dir)
    with artifact_lock(experiment_dir / ".selection.lock"), artifact_lock(experiment_dir / ".test.lock"):
        frozen = _read_json(experiment_dir / "selection.json")
        if frozen != selection or any(frozen.get(name) != value for name, value in provenance.items()):
            raise ValueError("Seleksi test tidak cocok dengan selection.json dan identitas eksperimen.")
        if frozen["validation_comparison_sha256"] != sha256_file(experiment_dir / "validation_comparison.csv"):
            raise ValueError("Tabel validasi telah berubah sejak seleksi test dibekukan.")
        checkpoints = frozen["checkpoints"]
        scenario = frozen["scenario"]
        if scenario not in config["scenarios"] or [row["seed"] for row in checkpoints] != config["seeds"]:
            raise ValueError("selection.json tidak memuat satu skenario dan semua seed final.")

        run_dirs = [_checked_checkpoint(experiment_dir, scenario, row, provenance) for row in checkpoints]
        evidence = [
            _test_predictions(experiment_dir, run_dir, scenario, row, manifest, dataset_root, config, provenance)
            for run_dir, row in zip(run_dirs, checkpoints, strict=True)
        ]
        runs, classes = zip(*evidence, strict=True)
        metrics = pd.DataFrame(runs)
        per_class = pd.concat(classes, ignore_index=True)
        summary = _aggregate(metrics, ["subset", "scenario"], METRIC_COLUMNS)
        class_summary = _aggregate(
            per_class, ["subset", "scenario", "label"], ["precision", "recall", "f1", "support"],
        )
        if not class_summary["support_sd"].eq(0).all():
            raise ValueError("Support per grade berubah antarseed pada manifest test yang sama.")
        _write_csv(metrics, experiment_dir / "test_summary.csv")
        _write_csv(summary, experiment_dir / "test_aggregate.csv")
        _write_csv(per_class, experiment_dir / "per_class.csv")
        _write_csv(class_summary, experiment_dir / "test_per_class_aggregate.csv")
    return metrics
