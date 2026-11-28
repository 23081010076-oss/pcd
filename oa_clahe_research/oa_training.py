"""Prapemrosesan, pelatihan, dan inferensi EfficientNet untuk eksperimen CLAHE."""

from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import tempfile
from urllib.parse import urlsplit


LABELS = tuple(range(5))
PROBABILITY_COLUMNS = tuple(f"prob_{label}" for label in LABELS)
WEIGHT_DIGESTS = {
    "IMAGENET1K_V1": "7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934",
}
RUN_ARTIFACTS = (
    "settings.json", "history.csv", "best.pt", "best_metrics.json",
    "val/predictions.csv", "verification.json",
)


def sha256_file(path):
    digest = sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_hash(payload):
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(serialized.encode("utf-8")).hexdigest()


@contextmanager
def atomic_output(path):
    """Tulis artefak ke file sementara pada volume yang sama, kemudian ganti atomik."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}.",
                                     suffix=path.suffix, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path, payload):
    with atomic_output(path) as temporary:
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                             encoding="utf-8")


def atomic_csv(path, frame):
    with atomic_output(path) as temporary:
        frame.to_csv(temporary, index=False)


@contextmanager
def artifact_lock(path):
    """Cegah dua proses menulis artefak yang sama. Sistem melepas kunci saat proses berhenti."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        # Windows mengunci rentang byte yang dimulai pada posisi file saat ini.
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            def acquire():
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)

            def release():
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            def acquire():
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

            def release():
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

        try:
            acquire()
        except OSError as exc:
            raise RuntimeError(f"Artefak sedang dikunci oleh proses lain: {path}") from exc
        try:
            yield
        finally:
            release()


def read_image(path, *, grayscale=True):
    """Dekode citra dari path Unicode. Grayscale menghasilkan uint8 H × W, dalam [0,255]."""
    import cv2
    import numpy as np

    path = Path(path)
    flag = cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION if grayscale else cv2.IMREAD_UNCHANGED
    try:
        encoded = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(encoded, flag) if encoded.size else None
    except (OSError, cv2.error) as exc:
        raise ValueError(f"Gagal mendekode citra {path}: {exc}") from exc
    if image is None:
        raise ValueError(f"Gagal mendekode citra: {path}")
    return image


def resize_grayscale(image, image_size):
    """Resize linear citra grayscale uint8 ke image_size × image_size."""
    import cv2

    if image.ndim != 2 or image.dtype.name != "uint8":
        raise ValueError("Resize membutuhkan citra grayscale uint8 H × W")
    return cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_LINEAR)


def apply_scenario(image, clip_limit, tile_grid):
    """Perlakuan eksperimental pada citra uint8. Clip limit None berarti identitas B0."""
    if clip_limit is None:
        return image

    import cv2

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tuple(tile_grid))
    return clahe.apply(image)


def write_preview(manifest, dataset_root, output_dir, config):
    """Simpan contoh asli/resized dan panel CLAHE untuk sampel latih yang sama."""
    import cv2
    from matplotlib.figure import Figure

    training = manifest.loc[manifest["split"].eq("train")].sort_values("relative_path")
    examples = training.drop_duplicates("label").set_index("label")
    if not set(LABELS).issubset(examples.index):
        raise ValueError("Panel membutuhkan setidaknya satu sampel train untuk tiap grade KL 0–4")

    scenarios = config["scenarios"]
    panel = Figure(figsize=(12, 10), layout="constrained")
    axes = panel.subplots(5, len(scenarios), squeeze=False)
    panel.suptitle("Subset train · CLAHE pada citra yang sama untuk tiap grade KL")
    preprocessing = Figure(figsize=(12, 5), layout="constrained")
    before_after = preprocessing.subplots(2, 5)
    preprocessing.suptitle("Subset train · citra asli dan prapemrosesan B0")

    for label in LABELS:
        path = Path(dataset_root) / examples.loc[label, "relative_path"]
        original = read_image(path, grayscale=False)
        if original.ndim == 3:
            conversion = cv2.COLOR_BGRA2RGBA if original.shape[2] == 4 else cv2.COLOR_BGR2RGB
            original = cv2.cvtColor(original, conversion)
        resized = resize_grayscale(read_image(path), config["image_size"])
        before_after[0, label].imshow(original, cmap="gray")
        before_after[0, label].set_title(f"KL {label} · asli")
        before_after[1, label].imshow(resized, cmap="gray", vmin=0, vmax=255)
        size = config["image_size"]
        before_after[1, label].set_title(f"B0 · {size} × {size}")
        for axis in before_after[:, label]:
            axis.set_axis_off()

        for column, (scenario, clip_limit) in enumerate(scenarios.items()):
            axis = axes[label, column]
            treated = apply_scenario(resized, clip_limit, config["tile_grid"])
            axis.imshow(treated, cmap="gray", vmin=0, vmax=255)
            axis.set(xticks=[], yticks=[])
            if label == 0:
                title = "B0 · identitas" if clip_limit is None else f"{scenario} · clip {clip_limit:g}"
                axis.set_title(title)
        axes[label, 0].set_ylabel(f"KL {label}")

    output_dir = Path(output_dir)
    panel_path = output_dir / "perbandingan_clahe.png"
    with atomic_output(panel_path) as temporary:
        panel.savefig(temporary, dpi=140)
    with atomic_output(output_dir / "prapemrosesan_train.png") as temporary:
        preprocessing.savefig(temporary, dpi=140)
    return panel_path


def _augment(image, rng, rotation, horizontal_flip):
    """Rotasi linear dengan isian 0 lalu flip. Citra float32 tetap dalam [0,1]."""
    import cv2
    import numpy as np

    angle = rng.uniform(-rotation, rotation)
    height, width = image.shape
    matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), angle, 1)
    image = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if rng.random() < horizontal_flip:
        image = np.fliplr(image)
    return image


class KneeDataset:
    """Menghasilkan tensor float32 (3, H, W), label int64, dan sample_id."""

    def __init__(self, rows, dataset_root, config, scenario, *, training=False, seed=0):
        import numpy as np

        self.rows = list(rows[["relative_path", "label", "sample_id"]].itertuples(index=False, name=None))
        self.dataset_root = Path(dataset_root)
        self.image_size = config["image_size"]
        self.tile_grid = config["tile_grid"]
        self.clip_limit = config["scenarios"][scenario]
        self.mean = np.asarray(config["mean"], dtype=np.float32)[:, None, None]
        self.std = np.asarray(config["std"], dtype=np.float32)[:, None, None]
        self.rotation = config["rotation"]
        self.horizontal_flip = config["horizontal_flip"]
        self.training = training
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        import numpy as np
        import torch

        relative_path, label, sample_id = self.rows[index]
        image = resize_grayscale(read_image(self.dataset_root / relative_path), self.image_size)
        image = apply_scenario(image, self.clip_limit, self.tile_grid)
        image = image.astype(np.float32) / np.float32(255)
        if self.training:
            # RNG per sampel/epoch membuat augmentasi tetap identik antar skenario dan jumlah worker.
            rng = np.random.default_rng([self.seed, self.epoch, index])
            image = _augment(image, rng, self.rotation, self.horizontal_flip)
        # Broadcasting menyalin grayscale ke tiga kanal sekaligus menstandardisasi tiap kanal.
        normalized = (image[None, :, :] - self.mean) / self.std
        return torch.from_numpy(np.ascontiguousarray(normalized)), int(label), str(sample_id)


def _select_rows(manifest, split):
    rows = manifest.loc[manifest["split"].eq(split)].sort_values("sample_id", kind="stable")
    if rows["sample_id"].isna().any() or rows["sample_id"].duplicated().any():
        raise ValueError(f"Subset {split} memiliki sample_id kosong atau ganda")
    if set(rows["label"]) != set(LABELS):
        raise ValueError(f"Subset {split} harus memuat tepat kelima grade KL 0–4")
    return rows


def _torch_modules():
    try:
        import torch
        import torchvision
    except (ImportError, OSError, RuntimeError) as exc:
        raise RuntimeError(f"Gagal memuat PyTorch/torchvision. Periksa pasangan paket di requirements.txt: {exc}") from exc
    return torch, torchvision


def _research_weights(torchvision, config):
    try:
        weights = torchvision.models.EfficientNet_B0_Weights[config["weights"]]
    except KeyError as exc:
        raise ValueError(f"Bobot EfficientNet-B0 tidak dikenal: {config['weights']}") from exc
    if weights.name not in WEIGHT_DIGESTS:
        raise ValueError(f"Bobot {weights.name} belum memiliki SHA-256 yang dibekukan")
    preprocessing = weights.transforms()
    if list(config["mean"]) != list(preprocessing.mean) or list(config["std"]) != list(preprocessing.std):
        raise ValueError(f"mean/std harus sesuai bobot {weights.name}")
    return weights


def _pretrained_checkpoint(config):
    torch, torchvision = _torch_modules()
    weights = _research_weights(torchvision, config)
    filename = Path(urlsplit(weights.url).path).name
    expected = WEIGHT_DIGESTS[weights.name]
    path = Path(torch.hub.get_dir()) / "checkpoints" / filename
    if not path.is_file():
        with artifact_lock(path.with_suffix(".lock")):
            if not path.is_file():
                try:
                    torch.hub.download_url_to_file(weights.url, str(path), hash_prefix=expected)
                except (OSError, RuntimeError) as exc:
                    raise RuntimeError(f"Unduhan bobot {weights.name} gagal dari {weights.url} ke {path}: {exc}") from exc
    if sha256_file(path) != expected:
        raise ValueError(f"SHA-256 bobot {weights.name} tidak cocok. Ganti file rusak: {path}")
    return path


def runtime_info(config):
    """Identitas backend yang digunakan untuk mengulang dan memeriksa eksperimen."""
    from importlib.metadata import version
    import cv2

    if config.get("deterministic", True):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch, torchvision = _torch_modules()
    device = config.get("device", "auto")
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        device = "cuda:0"
    device = torch.device(device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError(f"Perangkat harus auto, cpu, atau cuda: {device}")
    if device.type == "cuda" and (not torch.cuda.is_available() or device.index >= torch.cuda.device_count()):
        build = f"CUDA {torch.version.cuda}" if torch.version.cuda else "CPU"
        raise RuntimeError(
            f"Perangkat {device} tidak tersedia pada {sys.executable}. "
            f"PyTorch {torch.__version__} memakai build {build}. "
            "Di VS Code, pilih Select Another Kernel → Jupyter Kernels → OA CLAHE Research (GPU RTX 3050)."
        )
    weights = _research_weights(torchvision, config)
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "opencv": cv2.__version__,
        "numpy": version("numpy"),
        "pandas": version("pandas"),
        "scikit_learn": version("scikit-learn"),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "cuda": torch.version.cuda if device.type == "cuda" else None,
        "cudnn": torch.backends.cudnn.version() if device.type == "cuda" else None,
        "deterministic": config.get("deterministic", True),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG") if device.type == "cuda" else None,
        "num_workers": config.get("num_workers", 0),
        "threads": config.get("threads", 4),
        "weights": weights.name,
        "weights_url": weights.url,
        "weights_sha256": WEIGHT_DIGESTS[weights.name],
    }


def _configure_runtime(runtime):
    import cv2
    import torch

    torch.set_num_threads(runtime["threads"])
    torch.use_deterministic_algorithms(runtime["deterministic"])
    torch.backends.cudnn.deterministic = runtime["deterministic"]
    torch.backends.cudnn.benchmark = False
    cv2.setNumThreads(1)


def _reset_seed(seed, device):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def _seed_worker(worker_id):
    import cv2
    import numpy as np
    import torch

    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)
    cv2.setNumThreads(1)


def _loader(rows, dataset_root, config, scenario, seed, device, *, training):
    import torch

    dataset = KneeDataset(rows, dataset_root, config, scenario, training=training, seed=seed)
    return torch.utils.data.DataLoader(
        dataset, batch_size=config["batch_size"], shuffle=training, drop_last=False,
        num_workers=config.get("num_workers", 0), pin_memory=device.type == "cuda",
        worker_init_fn=_seed_worker, generator=torch.Generator().manual_seed(seed),
    )


def build_model(config, *, pretrained, checkpoint_path=None):
    torch, torchvision = _torch_modules()
    model = torchvision.models.efficientnet_b0(weights=None)
    if pretrained:
        if checkpoint_path is None:
            checkpoint_path = _pretrained_checkpoint(config)
        parameters = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(parameters, strict=True)

    class GlobalAveragePool(torch.nn.Module):
        def forward(self, images):
            return images.mean(dim=(-2, -1), keepdim=True)

    # Rerata spasial setara dengan adaptive pooling 1×1 dan mendukung backward deterministik di CUDA.
    for module in model.modules():
        for name, child in module.named_children():
            if isinstance(child, torch.nn.AdaptiveAvgPool2d) and child.output_size in {1, (1, 1)}:
                setattr(module, name, GlobalAveragePool())
    in_features = model.classifier[1].in_features
    model.classifier = torch.nn.Sequential(
        torch.nn.Dropout(p=config["dropout"]),
        torch.nn.Linear(in_features, len(LABELS)),
    )
    return model


def train_one_epoch(model, loader, optimizer, criterion, device, *, verify_update=False):
    """Hitung rerata loss berbobot per sampel dan perbarui seluruh parameter model."""
    import torch

    model.train()
    loss_totals = torch.zeros(2, dtype=torch.float64, device=device)
    for batch_index, (images, labels, _) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        if verify_update and batch_index == 0:
            if logits.shape != (len(labels), len(LABELS)) or not torch.isfinite(loss).item():
                raise RuntimeError(f"Batch awal menghasilkan bentuk logit/loss tidak valid: {logits.shape}")
            before = model.classifier[1].weight.detach().clone()
        loss.backward()
        optimizer.step()
        if verify_update and batch_index == 0:
            after = model.classifier[1].weight.detach()
            if torch.equal(before, after) or not torch.isfinite(after).all().item():
                raise RuntimeError("Batch awal gagal memperbarui bobot classifier secara valid")
        mass = criterion.weight[labels].sum().to(torch.float64)
        loss_totals[0] += loss.detach() * mass
        loss_totals[1] += mass
    return _mean_loss(loss_totals, "train")


def _mean_loss(loss_totals, split):
    numerator, denominator = loss_totals.tolist()
    if not math.isfinite(numerator) or not math.isfinite(denominator) or denominator <= 0:
        raise RuntimeError(f"Loss {split} tidak valid atau subset kosong")
    return numerator / denominator


def evaluate(model, loader, criterion, device, *, return_predictions=False):
    """Evaluasi satu loader train-independent dengan label KL 0–4 dalam urutan tetap."""
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.metrics import accuracy_score, f1_score

    model.eval()
    loss_totals = torch.zeros(2, dtype=torch.float64, device=device)
    sample_ids, targets, classifications, probabilities = [], [], [], []
    with torch.inference_mode():
        for images, labels_cpu, batch_ids in loader:
            images = images.to(device, non_blocking=True)
            labels = labels_cpu.to(device, non_blocking=True)
            logits = model(images)
            loss = criterion(logits, labels)
            mass = criterion.weight[labels].sum().to(torch.float64)
            loss_totals[0] += loss * mass
            loss_totals[1] += mass
            targets.append(labels_cpu.numpy())
            probability = torch.softmax(logits, dim=1)
            classifications.append(probability.argmax(dim=1).cpu().numpy())
            if return_predictions:
                probabilities.append(probability.cpu().numpy())
                sample_ids.extend(batch_ids)
    loss = _mean_loss(loss_totals, "evaluasi")
    y_true = np.concatenate(targets)
    y_pred = np.concatenate(classifications)
    metrics = {
        "loss": loss,
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }
    if not return_predictions:
        return None, metrics
    probability = np.concatenate(probabilities)
    if (len(sample_ids) != len(loader.dataset) or len(set(sample_ids)) != len(sample_ids)
            or not np.isfinite(probability).all()
            or not np.allclose(probability.sum(axis=1), 1, rtol=0, atol=1e-6)):
        raise RuntimeError("Prediksi tidak meliputi tepat satu baris valid untuk setiap sampel")
    predictions = pd.DataFrame(probability, columns=PROBABILITY_COLUMNS)
    predictions.insert(0, "y_pred", y_pred)
    predictions.insert(0, "y_true", y_true)
    predictions.insert(0, "sample_id", sample_ids)
    return predictions, metrics


def _rank_epoch(row):
    return -row["val_macro_f1"], row["val_loss"], row["epoch"]


def _timestamp():
    return datetime.now(timezone.utc).isoformat()


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_complete_run(run_dir, provenance, scenario=None, seed=None):
    """Pastikan bukti dan metadata run lengkap. Kembalikan metrik checkpoint terbaik."""
    import pandas as pd

    run_dir = Path(run_dir)
    try:
        status = _read_json(run_dir / "status.json")
        if status["status"] != "complete":
            raise ValueError(f"status {status['status']}")
        if set(status["artifacts"]) != set(RUN_ARTIFACTS):
            raise ValueError("daftar artefak berbeda")
        for name, digest in status["artifacts"].items():
            if sha256_file(run_dir / name) != digest:
                raise ValueError(f"hash {name} berbeda")
        settings = _read_json(run_dir / "settings.json")
        if status["signature"] != json_hash(settings) or settings["provenance"] != provenance:
            raise ValueError("identitas konfigurasi, manifest, atau kode berbeda")
        if scenario is not None and settings["scenario"] != scenario:
            raise ValueError("skenario berbeda")
        if seed is not None and settings["seed"] != seed:
            raise ValueError("seed berbeda")
        best = _read_json(run_dir / "best_metrics.json")
        if (best["scenario"], best["seed"]) != (settings["scenario"], settings["seed"]):
            raise ValueError("metadata epoch terbaik berasal dari run berbeda")
        verification = _read_json(run_dir / "verification.json")
        if verification != {"checkpoint_reload": True, "first_batch_weight_update": True}:
            raise ValueError("checkpoint atau pembaruan bobot belum terverifikasi")
        history = pd.read_csv(run_dir / "history.csv", float_precision="round_trip")
        completed_epochs = history["epoch"].tolist()
        if not completed_epochs or completed_epochs != list(range(1, len(history) + 1)):
            raise ValueError("urutan epoch tidak lengkap")
        metric_fields = ("epoch", "train_loss", "val_loss", "val_macro_f1", "val_accuracy")
        rows = history.to_dict(orient="records")
        if any(not math.isfinite(row[field]) for row in rows for field in metric_fields):
            raise ValueError("riwayat epoch memuat metrik tidak hingga")
        selected = min(rows, key=_rank_epoch)
        if any(best[field] != selected[field] for field in metric_fields):
            raise ValueError("epoch/checkpoint terbaik tidak sesuai riwayat")
        return best
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"Run tidak dapat dipakai {run_dir}: {exc}") from exc


def _load_checkpoint(path, config, device, signature, epoch):
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["signature"] != signature or checkpoint["epoch"] != epoch:
        raise ValueError(f"Identitas checkpoint tidak cocok: {path}")
    model = build_model(config, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device)


def _fit_run(run_dir, train_rows, val_rows, dataset_root, config, settings, pretrained_path):
    import pandas as pd
    import torch

    scenario, seed = settings["scenario"], settings["seed"]
    device = torch.device(settings["runtime"]["device"])
    signature = json_hash(settings)
    _reset_seed(seed, device)
    train_loader = _loader(train_rows, dataset_root, config, scenario, seed, device, training=True)
    val_loader = _loader(val_rows, dataset_root, config, scenario, seed, device, training=False)
    model = build_model(config, pretrained=True, checkpoint_path=pretrained_path).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"])
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(settings["class_weights"], device=device,
                                                              dtype=torch.float32))
    history = []
    best = None
    top_f1 = -math.inf
    stale = 0
    for epoch in range(1, config["epochs"] + 1):
        train_loader.dataset.epoch = epoch
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, verify_update=epoch == 1)
        _, metrics = evaluate(model, val_loader, criterion, device)
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": metrics["loss"],
               "val_macro_f1": metrics["macro_f1"], "val_accuracy": metrics["accuracy"]}
        history.append(row)
        atomic_csv(run_dir / "history.csv", pd.DataFrame(history))
        if best is None or _rank_epoch(row) < _rank_epoch(best):
            best = row
            with atomic_output(run_dir / "best.pt") as temporary:
                torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "signature": signature,
                            "scenario": scenario, "seed": seed, "weights": settings["runtime"]["weights"]},
                           temporary)

        print(f"{scenario} seed {seed} · epoch {epoch:03d} · train loss {train_loss:.4f} · "
              f"val loss {row['val_loss']:.4f} · val macro-F1 {row['val_macro_f1']:.4f}", flush=True)
        if metrics["macro_f1"] > top_f1:
            top_f1 = metrics["macro_f1"]
            stale = 0
        else:
            stale += 1
        if stale >= config["patience"]:
            break

    del model, optimizer
    model = _load_checkpoint(run_dir / "best.pt", config, device, signature, best["epoch"])
    predictions, metrics = evaluate(model, val_loader, criterion, device, return_predictions=True)
    for metric, value in metrics.items():
        if not math.isclose(value, best[f"val_{metric}"], rel_tol=0, abs_tol=1e-6):
            raise RuntimeError(f"Metrik validasi {metric} tidak konsisten setelah reload checkpoint")
    atomic_csv(run_dir / "val" / "predictions.csv", predictions)
    atomic_json(run_dir / "best_metrics.json", {**best, "scenario": scenario, "seed": seed})
    atomic_json(run_dir / "verification.json", {"checkpoint_reload": True, "first_batch_weight_update": True})


def run_matrix(manifest, dataset_root, experiment_dir, config, mode, provenance):
    """Latih matriks efektif pilot/final. Cache valid hanya untuk artefak dengan identitas sama."""
    import torch

    if mode not in {"pilot", "final"}:
        raise ValueError(f"Mode tidak mendukung pelatihan: {mode}")
    experiment_dir = Path(experiment_dir)
    train_rows, val_rows = (_select_rows(manifest, split) for split in ("train", "val"))
    counts = train_rows["label"].value_counts()
    class_weights = [len(train_rows) / (len(LABELS) * int(counts[label])) for label in LABELS]
    split_samples = {split: {"count": len(rows), "sha256": json_hash(rows["sample_id"].tolist())}
                     for split, rows in (("train", train_rows), ("val", val_rows))}
    runtime = runtime_info(config)
    _configure_runtime(runtime)
    pretrained_path = None
    run_dirs = []
    with artifact_lock(experiment_dir / ".selection.lock"):
        frozen = mode == "final" and (experiment_dir / "selection.json").exists()
        for scenario in config["scenarios"]:
            for seed in config["seeds"]:
                run_dir = experiment_dir / f"{scenario}_seed{seed}"
                run_dirs.append(run_dir)
                settings = {"scenario": scenario, "seed": seed, "mode": mode, "provenance": provenance,
                            "runtime": runtime, "class_weights": class_weights, "samples": split_samples,
                            "weights_sha256": runtime["weights_sha256"]}
                signature = json_hash(settings)
                status_path = run_dir / "status.json"
                with artifact_lock(run_dir / ".training.lock"):
                    try:
                        validate_complete_run(run_dir, provenance, scenario, seed)
                        reusable = _read_json(status_path)["signature"] == signature
                    except ValueError:
                        reusable = False
                    if reusable:
                        print(f"{scenario} seed {seed} · artefak terverifikasi, gunakan hasil yang sudah selesai", flush=True)
                        continue
                    if frozen:
                        raise ValueError(f"Seleksi final telah dibekukan. Pulihkan artefak asli untuk run {run_dir}.")

                    if pretrained_path is None:
                        pretrained_path = _pretrained_checkpoint(config)
                    run_status = {"status": "running", "signature": signature, "started_at": _timestamp()}
                    atomic_json(status_path, run_status)
                    try:
                        atomic_json(run_dir / "settings.json", settings)
                        _fit_run(run_dir, train_rows, val_rows, dataset_root, config, settings, pretrained_path)
                        artifacts = {name: sha256_file(run_dir / name) for name in RUN_ARTIFACTS}
                        atomic_json(status_path, {**run_status, "status": "complete", "finished_at": _timestamp(),
                                                  "artifacts": artifacts})
                    except BaseException as exc:
                        atomic_json(status_path, {**run_status, "status": "interrupted", "finished_at": _timestamp(),
                                                  "error": f"{type(exc).__name__}: {exc}"})
                        if isinstance(exc, torch.cuda.OutOfMemoryError):
                            raise RuntimeError(f"Memori CUDA habis pada batch_size={config['batch_size']}. "
                                               "Bebaskan memori GPU atau gunakan device=cpu pada eksperimen baru.") from exc
                        raise
    return run_dirs


def infer_test(manifest, dataset_root, config, run_dir, provenance):
    """Jalankan evaluasi test untuk satu checkpoint yang dipilih tahap pelaporan."""
    import torch

    run_dir = Path(run_dir)
    with artifact_lock(run_dir / ".training.lock"):
        best = validate_complete_run(run_dir, provenance)
        settings = _read_json(run_dir / "settings.json")
        if settings["mode"] != "final":
            raise ValueError(f"Inferensi test membutuhkan checkpoint final: {run_dir}")
        runtime = runtime_info(config)
        if runtime != settings["runtime"]:
            raise ValueError(f"Lingkungan inferensi berbeda dari lingkungan pelatihan: {run_dir}")
        _configure_runtime(runtime)
        device = torch.device(runtime["device"])
        _reset_seed(settings["seed"], device)
        rows = _select_rows(manifest, "test")
        loader = _loader(rows, dataset_root, config, settings["scenario"], settings["seed"], device, training=False)
        model = _load_checkpoint(run_dir / "best.pt", config, device, json_hash(settings), best["epoch"])
        criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(settings["class_weights"], device=device,
                                                                  dtype=torch.float32))
        return evaluate(model, loader, criterion, device, return_predictions=True)
