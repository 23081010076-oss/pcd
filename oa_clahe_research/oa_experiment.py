"""Configuration and provenance for the CLAHE research notebook."""

from __future__ import annotations

import hashlib
from importlib import import_module
import importlib.metadata as metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import sys


PROJECT_ROOT = Path(__file__).resolve().parent
MODES = {"preview", "pilot", "final"}
SCENARIOS = {"B0": None, "C1": 1.0, "C2": 2.0, "C3": 3.0, "C5": 5.0}
FIXED_PARAMETERS = {
    "seeds": [42, 123, 2026],
    "split_ratios": [0.7, 0.1, 0.2],
    "image_size": 224,
    "tile_grid": [8, 8],
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "rotation": 5,
    "horizontal_flip": 0.5,
    "dropout": 0.3,
    "learning_rate": 0.0001,
    "weight_decay": 0.00001,
    "batch_size": 32,
    "epochs": 150,
    "patience": 12,
    "weights": "IMAGENET1K_V1",
}
CODE_FILES = (
    "oa_experiment.py", "oa_data.py", "oa_training.py", "oa_reporting.py", "oa_notebook.py",
    "penelitian_oa_clahe_full_code.ipynb",
)
DEPENDENCIES = (
    "opencv-python-headless", "numpy", "pandas", "scikit-learn", "Pillow",
    "matplotlib", "torch", "torchvision", "ipykernel",
)


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"kunci JSON ganda: {key}")
        result[key] = value
    return result


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_keys)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Tidak dapat membaca {path}: {exc}") from exc


def json_sha256(value):
    canonical = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _keys(value, expected, field):
    if not isinstance(value, dict):
        raise ValueError(f"{field} harus berupa objek JSON")
    missing, extra = set(expected) - value.keys(), value.keys() - set(expected)
    if missing or extra:
        raise ValueError(f"{field}: parameter kurang {sorted(missing)}, parameter tidak dikenal {sorted(extra)}")


def _integer(value, minimum, maximum, field):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{field} harus bilangan bulat antara {minimum} dan {maximum}")


def _choice(value, choices, field):
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{field} harus salah satu dari {sorted(choices)}")


def _probability(value, field):
    if type(value) not in (int, float) or not 0 <= value <= 1 or not math.isfinite(value):
        raise ValueError(f"{field} harus angka hingga antara 0 dan 1")


def _relative_path(value, root, field, *, optional=False):
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} harus diisi dengan path relatif")
    path = Path(value)
    if path.anchor:
        raise ValueError(f"{field} harus relatif terhadap config.json: {path}")
    return (root / path).resolve()


def _validate_audit(audit):
    thresholds = {
        "native_ratio_tolerance", "near_duplicate_max_mae", "near_duplicate_min_correlation",
        "near_review_max_mae", "near_review_min_correlation",
    }
    _keys(audit, thresholds | {"filename_patient_regex", "patient_metadata", "duplicate_review", "near_hash_distance"}, "audit")
    for field in sorted(thresholds):
        _probability(audit[field], f"audit.{field}")
    _integer(audit["near_hash_distance"], 0, 7, "audit.near_hash_distance")
    if (audit["near_duplicate_max_mae"] > audit["near_review_max_mae"]
            or audit["near_duplicate_min_correlation"] < audit["near_review_min_correlation"]):
        raise ValueError("Ambang audit.near_duplicate harus setidaknya seketat audit.near_review")
    pattern = audit["filename_patient_regex"]
    if pattern is not None:
        if not isinstance(pattern, str):
            raise ValueError("audit.filename_patient_regex harus string regex atau null")
        try:
            if "patient_id" not in re.compile(pattern).groupindex:
                raise ValueError("audit.filename_patient_regex memerlukan grup bernama patient_id")
        except re.error as exc:
            raise ValueError(f"audit.filename_patient_regex: {exc}") from exc


def _validate_pilot(pilot):
    limits = {"epochs": (1, 150), "batch_size": (2, 32), "train_per_class": (1, 10_000), "val_per_class": (1, 10_000)}
    _keys(pilot, limits.keys() | {"seeds"}, "pilot")
    for field, (minimum, maximum) in limits.items():
        _integer(pilot[field], minimum, maximum, f"pilot.{field}")
    seeds = pilot["seeds"]
    if (not isinstance(seeds, list) or not seeds
            or any(type(seed) is not int or seed not in FIXED_PARAMETERS["seeds"] for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("pilot.seeds harus berisi seed unik dari [42, 123, 2026]")


def load_config(path=PROJECT_ROOT / "config.json"):
    """Return the validated config, resolved paths and source description."""
    path = Path(path).resolve()
    config = read_json(path)
    path_fields = ("dataset_root", "results_dir", "dataset_provenance", "weights_cache")
    _keys(config, set(FIXED_PARAMETERS) | set(path_fields) | {
        "mode", "device", "deterministic", "num_workers", "threads", "scenarios", "split_seed", "audit", "pilot",
    }, str(path))
    _choice(config["mode"], MODES, "mode")
    _choice(config["device"], {"auto", "cpu", "cuda"}, "device")
    if type(config["deterministic"]) is not bool:
        raise ValueError("deterministic harus true atau false")
    _integer(config["num_workers"], 0, 64, "num_workers")
    _integer(config["threads"], 1, 128, "threads")
    _integer(config["split_seed"], 0, 2**32 - 1, "split_seed")
    scenarios = config["scenarios"]
    _keys(scenarios, SCENARIOS, "scenarios")
    if list(scenarios) != list(SCENARIOS) or any(
        scenarios[name] != limit or type(scenarios[name]) is bool for name, limit in SCENARIOS.items()
    ):
        raise ValueError("scenarios harus B0=null, C1=1, C2=2, C3=3, C5=5 dalam urutan tersebut")
    for field, expected in FIXED_PARAMETERS.items():
        value = config[field]
        if value != expected or (type(expected) is int and type(value) is not int):
            raise ValueError(f"{field} pada protokol PRD harus {expected!r}")
        if field in {"seeds", "tile_grid"} and any(type(item) is not int for item in value):
            raise ValueError(f"{field} harus berisi bilangan bulat")
    _validate_audit(config["audit"])
    _validate_pilot(config["pilot"])
    paths = {key: _relative_path(config[key], path.parent, key) for key in path_fields}
    for key in ("patient_metadata", "duplicate_review"):
        paths[key] = _relative_path(config["audit"][key], path.parent, f"audit.{key}", optional=True)
    dataset = paths["dataset_root"]
    if not dataset.is_dir():
        raise FileNotFoundError(f"dataset_root tidak ditemukan: {dataset}. Ekstrak arsip dataset sesuai README.")
    for key in ("results_dir", "weights_cache"):
        destination = paths[key]
        if destination == dataset or dataset in destination.parents or destination in dataset.parents:
            raise ValueError(f"{key} harus berada di luar pohon dataset_root: {destination}")
        if destination.exists() and not destination.is_dir():
            raise ValueError(f"{key} bukan direktori: {destination}")
    for key in ("patient_metadata", "duplicate_review"):
        if paths[key] is not None and not paths[key].is_file():
            raise FileNotFoundError(f"audit.{key} tidak ditemukan: {paths[key]}")
    source = read_json(paths["dataset_provenance"])
    if (not isinstance(source, dict) or any(not isinstance(source.get(key), str) or not source[key].strip()
            for key in ("source", "source_url", "sha256"))):
        raise ValueError(f"dataset_provenance perlu source, source_url dan sha256: {paths['dataset_provenance']}")
    if re.fullmatch(r"[0-9a-fA-F]{64}", source["sha256"]) is None:
        raise ValueError(f"dataset_provenance.sha256 harus 64 digit heksadesimal: {paths['dataset_provenance']}")
    return config, paths, source


def describe_environment():
    versions = {}
    for name in DEPENDENCIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": versions}


def check_notebook_dependencies(project, mode):
    """Check imports in the selected kernel and report how to repair it."""
    modules = {
        "cv2": "opencv-python-headless", "numpy": "numpy", "pandas": "pandas",
        "PIL": "Pillow", "matplotlib": "matplotlib",
    }
    if mode in {"pilot", "final"}:
        modules.update(sklearn="scikit-learn", torch="torch", torchvision="torchvision")

    for module, package in modules.items():
        try:
            import_module(module)
        except (ImportError, OSError, RuntimeError) as exc:
            venv = Path(project) / ".venv"
            interpreter = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            if interpreter.is_file() and Path(sys.prefix).resolve() != venv.resolve():
                hint = f"Di VS Code, pilih Select Kernel → OA CLAHE Research (.venv) atau interpreter {interpreter}."
            else:
                hint = f"Pasang ulang dependensi .venv dari {Path(project) / 'requirements.txt'} sesuai README.md."
            raise RuntimeError(
                f"Kernel {sys.executable} gagal memuat {package} ({module}).\n{hint}\nDetail: {exc}"
            ) from None


def effective_config(config):
    if config["mode"] != "pilot":
        return config.copy()
    return {**config, **{key: config["pilot"][key] for key in ("seeds", "epochs", "batch_size")}}


def experiment_samples(included, config):
    """Return the data each scenario and seed may use in this experiment."""
    ordered = included.sort_values("sample_id").reset_index(drop=True)
    if config["mode"] != "pilot":
        return ordered
    rng = random.Random(config["split_seed"])
    selected = []
    for split in ("train", "val"):
        for label in range(5):
            indices = ordered.index[(ordered["split"] == split) & (ordered["label"] == label)].tolist()
            limit = config["pilot"][f"{split}_per_class"]
            selected.extend(rng.sample(indices, min(len(indices), limit)))
    return ordered.loc[sorted(selected)].reset_index(drop=True)


def _code_sha256(root):
    from oa_training import sha256_file

    sources = {name: sha256_file(root / name) for name in CODE_FILES[:-1]}
    notebook = read_json(root / CODE_FILES[-1])
    sources[CODE_FILES[-1]] = json_sha256([
        {"cell_type": cell["cell_type"], "source": "".join(cell["source"])} for cell in notebook["cells"]
    ])
    return json_sha256(sources)


def prepare_experiment(config, paths, source, samples, manifest_sha256, environment):
    """Freeze exact experiment settings, sample list and runtime in a content-addressed directory."""
    from oa_training import artifact_lock, atomic_json, atomic_output, runtime_info

    if config["mode"] not in {"pilot", "final"}:
        raise ValueError("prepare_experiment memerlukan mode pilot atau final")
    if environment["packages"]["torch"] is None or environment["packages"]["torchvision"] is None:
        raise RuntimeError("PyTorch dan Torchvision wajib untuk pilot/final. Instal requirements.txt pada kernel proyek.")
    os.environ["TORCH_HOME"] = str(paths["weights_cache"])
    runtime = runtime_info(config)
    sample_csv = samples.to_csv(index=False, lineterminator="\n")
    identity = {
        "config_sha256": json_sha256(config),
        "manifest_sha256": manifest_sha256,
        "experiment_samples_sha256": hashlib.sha256(sample_csv.encode("utf-8")).hexdigest(),
        "code_sha256": _code_sha256(PROJECT_ROOT),
        "dataset_provenance_sha256": json_sha256(source),
        "environment": environment,
        "runtime": runtime,
    }
    experiment_id = f"{config['mode']}-{json_sha256(identity)[:20]}"
    provenance = {"experiment_id": experiment_id, **identity}
    directory = paths["results_dir"] / "runs_terstruktur" / config["mode"] / experiment_id
    directory.mkdir(parents=True, exist_ok=True)
    settings = {"provenance": provenance, "config": config, "dataset_provenance": source}
    with artifact_lock(directory / ".experiment.lock"):
        config_path = directory / "experiment.json"
        samples_path = directory / "experiment_samples.csv"
        if config_path.exists():
            if read_json(config_path) != settings:
                raise RuntimeError(f"Metadata eksperimen berbeda pada {config_path}")
            if not samples_path.is_file() or hashlib.sha256(samples_path.read_bytes()).hexdigest() != identity["experiment_samples_sha256"]:
                raise RuntimeError(f"Daftar sampel eksperimen berubah atau hilang: {samples_path}")
        else:
            with atomic_output(samples_path) as tmp:
                tmp.write_bytes(sample_csv.encode("utf-8"))
            atomic_json(config_path, settings)
    return directory, provenance
