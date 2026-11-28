"""Dataset inventory, duplicate decisions, and a reproducible locked split."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path, PurePosixPath
import re

import cv2
import numpy as np
import pandas as pd
from PIL import Image, __version__ as pillow_version

from oa_training import artifact_lock, atomic_output, read_image


LABELS = tuple(range(5))
SPLITS = ('train', 'val', 'test')
SOURCE_SPLITS = (*SPLITS, 'auto_test')
EXTENSIONS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.webp'}
INVENTORY_FIELDS = (
    'sample_id', 'relative_path', 'original_split', 'label_folder', 'label',
    'width', 'height', 'channels', 'dtype', 'mode', 'readable', 'orientation',
    'orientation_source', 'exif_orientation', 'sha256', 'pixel_hash',
    'perceptual_hash', 'patient_id', 'patient_source', 'issue',
)
MANIFEST_FIELDS = (
    'sample_id', 'relative_path', 'label', 'group_id', 'split', 'included',
    'reason', 'original_split', 'patient_id', 'patient_source', 'sha256',
)
DUPLICATE_FIELDS = (
    'relative_path_a', 'relative_path_b', 'label_a', 'label_b', 'kind',
    'hash_distance', 'mean_absolute_error', 'correlation', 'detail_correlation', 'decision', 'reason',
)
AUDIT_ARTIFACTS = {'audit.json', 'manifest.csv', 'inventory.csv', 'corrupt.csv', 'invalid_labels.csv', 'duplicates.csv'}
NEAR_DETAIL_DUPLICATE_MIN = .92
NEAR_DETAIL_REVIEW_MIN = .65
NEAR_DETAIL_CONFLICT_MIN = .85
LATERALITY = {'L': 'L', 'LEFT': 'L', 'KIRI': 'L', 'R': 'R', 'RIGHT': 'R', 'KANAN': 'R'}
DEFAULTS = {
    'native_ratio_tolerance': .025,
    'filename_patient_regex': None,
    'near_hash_distance': 7,
    'near_duplicate_max_mae': .032,
    'near_duplicate_min_correlation': .99,
    'near_review_max_mae': .06,
    'near_review_min_correlation': .97,
}


@dataclass(frozen=True)
class AuditResult:
    """The manifest includes excluded rows and has a stable SHA-256 digest."""

    manifest: pd.DataFrame
    manifest_hash: str
    audit: dict

    @property
    def included(self) -> pd.DataFrame:
        table = self.manifest.loc[self.manifest['included']].copy()
        table['label'] = table['label'].astype(int)
        return table.reset_index(drop=True)

    def validate(self, dataset_root: Path) -> None:
        """Check manifest integrity, split invariants and every retained file."""
        if _digest(_csv(self.manifest)) != self.manifest_hash:
            raise ValueError('Manifest di memori berbeda dari hash manifest terkunci.')
        issues = _manifest_issues(self.manifest)
        if issues:
            raise ValueError('Manifest tidak dapat digunakan. ' + ' '.join(issues))
        root = Path(dataset_root).resolve(strict=True)
        for row in self.included.itertuples(index=False):
            path = _inside(root, row.relative_path)
            if not path.is_file():
                raise FileNotFoundError(f'Path manifest hilang: {row.relative_path}')
            if _digest(path.read_bytes()) != row.sha256:
                raise ValueError(f'Isi citra berubah sejak audit: {row.relative_path}')


class _Groups:
    def __init__(self, size: int):
        self.parent = list(range(size))

    def find(self, index: int) -> int:
        while self.parent[index] != index:
            self.parent[index] = self.parent[self.parent[index]]
            index = self.parent[index]
        return index

    def union(self, first: int, second: int) -> None:
        first, second = sorted((self.find(first), self.find(second)))
        self.parent[second] = first

    def members(self, indices) -> dict[int, list[int]]:
        members = defaultdict(list)
        for index in indices:
            members[self.find(index)].append(index)
        return dict(members)


def _digest(content: bytes) -> str:
    return sha256(content).hexdigest()


def _json(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8')


def _csv(table: pd.DataFrame) -> bytes:
    return table.to_csv(index=False, lineterminator='\n').encode('utf-8')


def _inside(root: Path, relative_path: str) -> Path:
    path = PurePosixPath(relative_path)
    if path.is_absolute() or '..' in path.parts or '\\' in relative_path or ':' in relative_path:
        raise ValueError(f'Path relatif tidak aman: {relative_path}')
    resolved = root.joinpath(*path.parts).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f'Path mengarah ke luar dataset: {relative_path}')
    return resolved


def _settings(config: dict) -> tuple[dict, re.Pattern | None]:
    options = {**DEFAULTS, **config.get('audit', {})}
    supported = {*DEFAULTS, 'patient_metadata', 'duplicate_review'}
    unknown = options.keys() - supported
    if unknown:
        raise ValueError(f'Opsi config audit tidak dikenal: {sorted(unknown)}')
    settings = {name: options[name] for name in DEFAULTS}
    seed = config['split_seed']
    if type(seed) is not int or seed < 0:
        raise ValueError('split_seed harus bilangan bulat nonnegatif.')
    ratios = config['split_ratios']
    if (
        not isinstance(ratios, (list, tuple)) or len(ratios) != len(SPLITS)
        or any(type(ratio) not in (float, int) or not 0 < ratio < 1 for ratio in ratios)
        or not math.isclose(sum(ratios), 1.0, abs_tol=1e-9)
    ):
        raise ValueError('split_ratios harus berisi tiga proporsi positif dengan total 1.')
    settings.update(split_seed=seed, split_ratios=list(ratios))
    for name in ('native_ratio_tolerance', 'near_duplicate_max_mae', 'near_duplicate_min_correlation',
                 'near_review_max_mae', 'near_review_min_correlation'):
        value = settings[name]
        if type(value) not in (float, int) or not 0 <= value <= 1:
            raise ValueError(f'audit.{name} harus berada di antara 0 dan 1.')
    distance = settings['near_hash_distance']
    if type(distance) is not int or not 0 <= distance <= 7:
        raise ValueError('audit.near_hash_distance harus berupa bilangan bulat 0–7.')
    if (settings['near_review_max_mae'] < settings['near_duplicate_max_mae']
            or settings['near_review_min_correlation'] > settings['near_duplicate_min_correlation']):
        raise ValueError('Ambang kandidat review harus meliputi ambang konfirmasi duplikat.')
    expression = settings['filename_patient_regex']
    if expression is None:
        return settings, None
    if not isinstance(expression, str):
        raise ValueError('audit.filename_patient_regex harus string atau null.')
    try:
        pattern = re.compile(expression, re.IGNORECASE)
    except re.error as error:
        raise ValueError(f'audit.filename_patient_regex tidak valid: {error}') from error
    if 'patient_id' not in pattern.groupindex:
        raise ValueError('audit.filename_patient_regex membutuhkan grup bernama patient_id.')
    return settings, pattern


def _read_csv(path: Path | None, required: set[str]) -> list[dict]:
    if path is None:
        return []
    with Path(path).open(encoding='utf-8-sig', newline='') as file:
        reader = csv.DictReader(file)
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f'Kolom wajib CSV {path}: {sorted(required)}')
        rows = []
        for line, row in enumerate(reader, 2):
            if None in row or any(row[name] is None for name in required):
                raise ValueError(f'Baris CSV tidak lengkap: {path}:{line}')
            rows.append({key: (value or '').strip() for key, value in row.items()})
    return rows


def _scan(root: Path) -> tuple[list[tuple[str, str, str]], dict]:
    files = []
    ignored = Counter()
    for path in sorted(root.rglob('*')):
        if not (path.is_file() or path.is_symlink()):
            continue
        name = path.relative_to(root).as_posix()
        if path.suffix.lower() not in EXTENSIONS:
            ignored[path.suffix.lower() or '(tanpa ekstensi)'] += 1
            continue
        try:
            content_hash = _digest(_inside(root, name).read_bytes())
            issue = ''
        except (ValueError, OSError) as error:
            content_hash = ''
            issue = f'{type(error).__name__}: {error}'
        files.append((name, content_hash, issue))
    files.sort()
    structure = {
        'missing_primary_folders': [split for split in SPLITS if not (root / split).is_dir()],
        'auto_test_present': (root / 'auto_test').is_dir(),
        'missing_grade_folders': [f'{split}/{label}' for split in SOURCE_SPLITS for label in LABELS
                                  if (root / split).is_dir() and not (root / split / str(label)).is_dir()],
        'ignored_files_by_extension': dict(ignored),
        'unexpected_root_folders': sorted(path.name for path in root.iterdir()
                                          if path.is_dir() and path.name not in SOURCE_SPLITS),
    }
    return files, structure


def _perceptual_hash(gray: np.ndarray) -> int:
    horizontal = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    vertical = cv2.resize(gray, (8, 9), interpolation=cv2.INTER_AREA)
    signs = np.concatenate(((horizontal[:, 1:] > horizontal[:, :-1]).ravel(),
                            (vertical[1:, :] > vertical[:-1, :]).ravel()))
    return int.from_bytes(np.packbits(signs).tobytes(), byteorder='big')


def _read_inventory(root: Path, files: list, patients: dict, pattern) -> tuple[list[dict], dict]:
    inventory = []
    descriptors = {}
    for name, content_hash, scan_issue in files:
        path = PurePosixPath(name)
        split = path.parts[0] if len(path.parts) >= 2 else ''
        label_dir = path.parts[1] if len(path.parts) >= 3 else ''
        patient = patients.get(name, {})
        patient_id = patient.get('patient_id', '')
        orientation = patient.get('orientation', '')
        patient_source = 'metadata' if patient_id else ''
        orientation_source = 'metadata' if orientation else ''
        match = pattern.fullmatch(path.stem) if pattern else None
        if match:
            if not patient_id and match['patient_id']:
                patient_id = match['patient_id']
                patient_source = 'filename_heuristic'
            if not orientation and match.groupdict().get('orientation'):
                orientation = match['orientation'].upper()
                orientation_source = 'filename_heuristic'
        record = dict.fromkeys(INVENTORY_FIELDS, '')
        record.update(
            sample_id=_digest(name.encode('utf-8')), relative_path=name, original_split=split,
            label_folder=label_dir, label=int(label_dir) if label_dir in tuple(map(str, LABELS)) else None,
            readable=False, orientation=orientation, orientation_source=orientation_source,
            sha256=content_hash, patient_id=patient_id, patient_source=patient_source, issue=scan_issue,
        )
        inventory.append(record)
        if scan_issue:
            continue
        try:
            content = _inside(root, name).read_bytes()
        except OSError as error:
            raise ValueError(f'Dataset berubah saat audit: {name}') from error
        if _digest(content) != content_hash:
            raise ValueError(f'Isi berubah saat audit: {name}. Jalankan audit kembali.')
        try:
            encoded = np.frombuffer(content, dtype=np.uint8)
            original = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
            if original is None:
                raise ValueError('OpenCV gagal mendekode piksel asli.')
            gray = original
            if original.ndim != 2 or original.dtype != np.uint8:
                gray = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
            if gray is None or gray.ndim != 2 or gray.dtype != np.uint8:
                raise ValueError('OpenCV gagal menghasilkan citra grayscale uint8.')
            with Image.open(BytesIO(content)) as image:
                record['mode'] = image.mode
                has_orientation_metadata = image.format != 'PNG' or b'eXIf' in content or 'exif' in image.info
                image.verify()
            if has_orientation_metadata:
                with Image.open(BytesIO(content)) as image:
                    record['exif_orientation'] = image.getexif().get(274, '')
        except (cv2.error, OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
            record['issue'] = f'{type(error).__name__}: {error}'
            continue
        shape_and_dtype = f'{original.shape}:{original.dtype.str}\n'.encode('ascii')
        pixel_hash = sha256(shape_and_dtype)
        pixel_hash.update(original.tobytes())
        perceptual = _perceptual_hash(gray)
        record.update(
            width=original.shape[1], height=original.shape[0],
            channels=1 if original.ndim == 2 else original.shape[2], dtype=str(original.dtype),
            readable=True, pixel_hash=pixel_hash.hexdigest(), perceptual_hash=f'{perceptual:032x}',
        )
        thumbnail = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA)
        descriptors[len(inventory) - 1] = (perceptual, thumbnail)
    return inventory, descriptors


def _pair_row(inventory: list, left: int, right: int, kind: str, decision: str, reason: str, **metrics) -> dict:
    first, second = inventory[left], inventory[right]
    return {
        'relative_path_a': first['relative_path'], 'relative_path_b': second['relative_path'],
        'label_a': first['label'], 'label_b': second['label'], 'kind': kind,
        'decision': decision, 'reason': reason, **metrics,
    }


def _near_pairs(descriptors: dict, threshold: int):
    """At distance up to seven of 128 bits, one of eight 16-bit blocks matches."""
    buckets = [defaultdict(list) for _ in range(8)]
    for right, (fingerprint, _) in descriptors.items():
        possible = set()
        for block, table in enumerate(buckets):
            members = table[(fingerprint >> (16 * block)) & 0xFFFF]
            possible.update(members)
            members.append(right)
        for left in sorted(possible):
            distance = (fingerprint ^ descriptors[left][0]).bit_count()
            if distance <= threshold:
                yield left, right, distance


def _thumbnail_similarity(first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
    first = first.ravel().astype(np.float64)
    second = second.ravel().astype(np.float64)
    mae = float(np.abs(first - second).mean() / 255)
    first -= first.mean()
    second -= second.mean()
    denominator = math.sqrt(float(np.dot(first, first) * np.dot(second, second)))
    correlation = float(np.clip(np.dot(first, second) / denominator, -1, 1)) if denominator else 0.0
    return mae, correlation


def _duplicate_graph(root: Path, inventory: list, descriptors: dict, reviews: list[dict], settings: dict):
    exact, duplicates, groups = (_Groups(len(inventory)) for _ in range(3))
    path_index = {row['relative_path']: i for i, row in enumerate(inventory)}
    manual = {}
    for review in reviews:
        first = review['relative_path_a']
        second = review['relative_path_b']
        if first not in path_index or second not in path_index:
            raise ValueError(f'Path pada review duplikat tidak ada di inventaris: {first}, {second}')
        left, right = sorted((path_index[first], path_index[second]))
        if left == right or left not in descriptors or right not in descriptors:
            raise ValueError(f'Pasangan review membutuhkan dua citra terbaca: {first}, {second}')
        if review['decision'] not in {'duplicate', 'group', 'distinct'} or not review['reason']:
            raise ValueError(f'Review duplikat membutuhkan decision dan reason yang valid: {first}, {second}')
        if (left, right) in manual:
            raise ValueError(f'Pasangan ganda pada review duplikat: {first}, {second}')
        manual[left, right] = review

    report = []
    pixels = {}
    patient_reps = {}
    for index, row in enumerate(inventory):
        if row['readable']:
            left = pixels.setdefault(row['pixel_hash'], index)
            if left != index:
                for index_set in (exact, duplicates, groups):
                    index_set.union(left, index)
                report.append(_pair_row(inventory, left, index, 'exact', 'duplicate',
                                        'same_decoded_pixel_sha256', hash_distance=0))
        if row['patient_id']:
            left = patient_reps.setdefault(row['patient_id'], index)
            groups.union(left, index)

    for (left, right), review in manual.items():
        decision = review['decision']
        if exact.find(left) == exact.find(right) and decision != 'duplicate':
            raise ValueError('Review bertentangan dengan hash piksel identik: '
                             f'{review["relative_path_a"]}, {review["relative_path_b"]}')
        if decision == 'duplicate':
            duplicates.union(left, right)
        if decision in {'duplicate', 'group'}:
            groups.union(left, right)
        distance = (descriptors[left][0] ^ descriptors[right][0]).bit_count()
        mae, corr = _thumbnail_similarity(descriptors[left][1], descriptors[right][1])
        report.append(_pair_row(inventory, left, right, 'manual', decision, review['reason'],
                                hash_distance=distance, mean_absolute_error=mae, correlation=corr))

    @lru_cache(maxsize=256)
    def spatial_details(index):
        path = _inside(root, inventory[index]['relative_path'])
        gray = read_image(path)
        scaled = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA).astype(np.float32)
        return scaled - cv2.GaussianBlur(scaled, (5, 5), 0)

    possible_duplicates = _Groups(len(inventory))
    for index in descriptors:
        possible_duplicates.union(index, duplicates.find(index))
    near = []
    for left, right, distance in _near_pairs(descriptors, settings['near_hash_distance']):
        if exact.find(left) == exact.find(right) or (left, right) in manual:
            continue
        mae, corr = _thumbnail_similarity(descriptors[left][1], descriptors[right][1])
        candidate = (mae <= settings['near_review_max_mae']
                     and corr >= settings['near_review_min_correlation'])
        detail_corr = None
        decision, reason = 'distinct', 'near_hash_without_sufficient_intensity_similarity'
        if candidate:
            _, detail_corr = _thumbnail_similarity(spatial_details(left), spatial_details(right))
            decision, reason = 'distinct', 'near_match_without_sufficient_spatial_detail_agreement'
        duplicate = (candidate and detail_corr >= NEAR_DETAIL_DUPLICATE_MIN
                     and mae <= settings['near_duplicate_max_mae']
                     and corr >= settings['near_duplicate_min_correlation'])
        review_candidate = candidate and detail_corr >= NEAR_DETAIL_REVIEW_MIN
        if duplicate:
            possible_duplicates.union(left, right)
        near.append((left, right, distance, mae, corr, detail_corr, duplicate, review_candidate, reason))

    # Resolve identity ambiguity across the whole high-similarity component before
    # accepting any link. An unknown side cannot bridge known left and right knees.
    patient_sets = defaultdict(set)
    side_sets = defaultdict(set)
    for index in descriptors:
        component = possible_duplicates.find(index)
        row = inventory[index]
        if row['patient_id']:
            patient_sets[component].add(row['patient_id'])
        if side := LATERALITY.get(row['orientation'].upper()):
            side_sets[component].add(side)

    for left, right, distance, mae, corr, detail_corr, duplicate, review_candidate, reason in near:
        first_id, second_id = (inventory[index]['patient_id'] for index in (left, right))
        same_known_id = bool(first_id and first_id == second_id)
        first_component, second_component = (possible_duplicates.find(index) for index in (left, right))
        identity_compatible = all(len(values[first_component] | values[second_component]) <= 1
                                  for values in (patient_sets, side_sets))
        decision = 'distinct'
        if duplicate and identity_compatible:
            duplicates.union(left, right)
            groups.union(left, right)
            decision, reason = 'duplicate', 'near_match_confirmed_by_intensity_and_detail_thresholds'
        elif review_candidate or (detail_corr is not None and same_known_id):
            groups.union(left, right)
            decision = 'group'
            if not identity_compatible:
                reason = 'different_patient_id_or_laterality_near_match_kept_in_same_split'
            elif review_candidate:
                reason = 'borderline_similarity_kept_in_same_split'
            else:
                reason = 'coarse_similarity_with_shared_patient_id_needs_review'
        report.append(_pair_row(inventory, left, right, 'near', decision, reason,
                                hash_distance=distance, mean_absolute_error=mae, correlation=corr,
                                detail_correlation=detail_corr))

    issues = [f'Review distinct masih terhubung melalui duplikat lain: '
              f'{review["relative_path_a"]}, {review["relative_path_b"]}.'
              for (left, right), review in manual.items()
              if review['decision'] == 'distinct' and duplicates.find(left) == duplicates.find(right)]
    return exact, duplicates, groups, report, issues


def _manifest_issues(manifest: pd.DataFrame) -> list[str]:
    used = manifest.loc[manifest['included']]
    issues = []
    for column in ('sample_id', 'relative_path'):
        if manifest[column].duplicated().any() or (manifest[column] == '').any():
            issues.append(f'Manifest memiliki {column} kosong atau ganda.')
    if not used['split'].isin(SPLITS).all() or not used['label'].isin(LABELS).all():
        issues.append('Manifest memiliki split atau grade tidak valid pada citra terpakai.')
    if (used['group_id'] == '').any() or not used['sha256'].str.fullmatch('[a-f0-9]{64}').all():
        issues.append('Manifest memiliki group_id atau hash yang tidak valid pada citra terpakai.')
    if (used.groupby('group_id')['split'].nunique() > 1).any():
        issues.append('Manifest memiliki kelompok yang melintasi subset.')
    if (used.groupby('patient_id')['split'].nunique().drop('', errors='ignore') > 1).any():
        issues.append('Manifest memiliki ID pasien yang melintasi subset.')
    counts = used.groupby(['split', 'label']).size()
    missing = [f'{split}/KL{grade}' for split in SPLITS for grade in LABELS
               if not counts.get((split, grade), 0)]
    if missing:
        issues.append(f'Kelas kosong pada manifest: {", ".join(missing)}.')
    return issues


def _split_statistics(manifest: pd.DataFrame, ratios: list[float]) -> dict:
    rows = manifest.loc[manifest['included']]
    tallies = rows.groupby(['split', 'label']).size()
    totals = rows['label'].value_counts()
    summary = {}
    for split, target in zip(SPLITS, ratios, strict=True):
        counts = {str(label): int(tallies.get((split, label), 0)) for label in LABELS}
        count = sum(counts.values())
        ratio = count / len(rows) if len(rows) else 0.0
        summary[split] = {
            'count': count, 'target_ratio': target, 'observed_ratio': ratio,
            'ratio_deviation': ratio - target, 'class_counts': counts,
            'grade_ratio_deviation': {
                str(label): counts[str(label)] / totals[label] - target if label in totals else None
                for label in LABELS
            },
        }
    return summary


def _score(counts: np.ndarray, targets: np.ndarray) -> np.ndarray:
    grades = np.square(counts - targets) / np.maximum(targets, 1.0)
    sample_target = targets.sum(axis=1)
    samples = np.square(counts.sum(axis=1) - sample_target) / np.maximum(sample_target, 1.0)
    return grades.sum(axis=1) + samples


def _group_split(manifest: pd.DataFrame, settings: dict) -> dict[str, str]:
    used = manifest.loc[manifest['included']]
    histograms = pd.crosstab(used['group_id'], used['label']).reindex(columns=LABELS, fill_value=0)
    groups = histograms.index.to_numpy()
    matrix = histograms.to_numpy(dtype=int)
    present = matrix > 0
    grade_groups = present.sum(axis=0)
    scarce = [f'KL{label} ({grade_groups[label]} kelompok)' for label in LABELS
              if grade_groups[label] < len(SPLITS)]
    if scarce:
        raise ValueError('Pembagian berkelompok membutuhkan tiga kelompok independen per grade. '
                         + ', '.join(scarce) + '.')
    targets = np.outer(settings['split_ratios'], matrix.sum(axis=0))
    rarity = np.where(present, grade_groups, len(groups) + 1).min(axis=1)
    size = matrix.sum(axis=1)
    rng = np.random.default_rng(settings['split_seed'])
    best = None
    best_score = math.inf
    for attempt in range(8):
        tie = rng.random(len(groups))
        order = np.lexsort((tie, -size, rarity)) if attempt < 4 else np.lexsort((-size, tie, rarity))
        priorities = rng.permutation(len(SPLITS))
        counts = np.zeros_like(targets, dtype=int)
        remaining = grade_groups.copy()
        assignments = np.full(len(groups), -1, dtype=int)
        for index in order:
            remaining -= present[index]
            proposed = counts + matrix[index]
            gaps = (counts == 0).sum(axis=0) - ((counts == 0) & (proposed > 0))
            possible = (gaps <= remaining).all(axis=1)
            options = priorities[possible[priorities]]
            if not len(options):
                break
            score = _score(proposed, targets) - _score(counts, targets)
            selection = options[np.argmin(score[options])]
            counts[selection] = proposed[selection]
            assignments[index] = selection
        if (assignments < 0).any():
            continue
        total_score = _score(counts, targets).sum()
        if total_score < best_score:
            best, best_score = assignments, total_score
    if best is None:
        raise ValueError('Tidak ditemukan split tetap yang mencakup lima kelas di setiap subset dengan '
                         'kelompok pasien dan duplikat yang tersedia.')
    return {group: SPLITS[index] for group, index in zip(groups, best, strict=True)}


def _assemble_manifest(inventory: list, duplicates: _Groups, groups: _Groups, report: list,
                       settings: dict) -> tuple[pd.DataFrame, dict, list[str]]:
    valid = [i for i, row in enumerate(inventory) if row['readable'] and row['label'] in LABELS
             and row['original_split'] in SOURCE_SPLITS]
    components = duplicates.members(valid)
    conflicts = {
        group: members for group, members in components.items()
        if len({inventory[index]['label'] for index in members}) > 1
    }
    by_path = {row['relative_path']: i for i, row in enumerate(inventory)}
    borderline_conflicts = set()
    for pair in report:
        if (pair['reason'] == 'borderline_similarity_kept_in_same_split'
                and pair['detail_correlation'] >= NEAR_DETAIL_CONFLICT_MIN
                and pair['label_a'] in LABELS and pair['label_b'] in LABELS
                and pair['label_a'] != pair['label_b']):
            borderline_conflicts.update(duplicates.find(by_path[pair[f'relative_path_{side}']])
                                        for side in ('a', 'b'))
            pair['decision'] = 'quarantine'
            pair['reason'] = 'borderline_similarity_with_conflicting_labels_needs_review'
    representative = {}
    for group, members in components.items():
        primary = [i for i in members if inventory[i]['original_split'] in SPLITS]
        if primary:
            representative[group] = min(primary, key=lambda i: (SPLITS.index(inventory[i]['original_split']),
                                                                inventory[i]['relative_path']))

    rows = []
    for index, image in enumerate(inventory):
        group = duplicates.find(index)
        split = image['original_split']
        if not image['readable']:
            reason = 'unreadable_image'
        elif image['label'] not in LABELS:
            reason = 'invalid_grade_folder'
        elif split not in SOURCE_SPLITS:
            reason = 'outside_protocol_folders'
        elif group in conflicts:
            reason = 'duplicate_component_conflicting_labels'
        elif group in borderline_conflicts:
            reason = 'unreviewed_near_duplicate_conflicting_labels'
        elif split == 'auto_test':
            reason = 'auto_test_reconciliation_only'
        elif representative[group] != index:
            reason = 'duplicate_of:' + inventory[representative[group]]['relative_path']
        else:
            reason = 'retained'
        included = reason == 'retained'
        row = {name: image[name] for name in ('sample_id', 'relative_path', 'label', 'original_split',
                                             'patient_id', 'patient_source', 'sha256')}
        row.update(group_id=inventory[groups.find(index)]['sample_id'], split=split if included else '',
                   included=included, reason=reason)
        rows.append(row)
    manifest = pd.DataFrame(rows, columns=MANIFEST_FIELDS)
    manifest['label'] = manifest['label'].astype('Int64')
    manifest['included'] = manifest['included'].astype(bool)
    original = _split_statistics(manifest, settings['split_ratios'])
    native_issues = _manifest_issues(manifest)
    if any(abs(item['ratio_deviation']) > settings['native_ratio_tolerance'] for item in original.values()):
        native_issues.append('Proporsi split bawaan melebihi audit.native_ratio_tolerance.')
    summary = {
        'strategy': 'native', 'native_split_issues': native_issues,
        'native_after_exclusion': original,
        'conflicting_duplicate_components': [
            [inventory[index]['relative_path'] for index in members] for members in conflicts.values()
        ],
        'borderline_conflicting_components': sorted(inventory[group]['relative_path']
                                                     for group in borderline_conflicts),
    }
    split_issues = []
    if native_issues:
        summary['strategy'] = 'grouped_rebuild'
        try:
            assignment = _group_split(manifest, settings)
        except ValueError as error:
            summary['strategy'] = 'blocked'
            split_issues.append(str(error))
            manifest.loc[manifest['included'], ['included', 'reason', 'split']] = [False, 'split_not_available', '']
        else:
            used = manifest['included']
            manifest.loc[used, 'split'] = manifest.loc[used, 'group_id'].map(assignment)
    summary['final_split'] = _split_statistics(manifest, settings['split_ratios'])
    return manifest, summary, split_issues


def _reconcile_auxiliary(inventory: list, exact: _Groups, duplicates: _Groups, groups: _Groups) -> dict:
    auxiliary = [i for i, row in enumerate(inventory) if row['original_split'] == 'auto_test']
    primary = [i for i, row in enumerate(inventory) if row['original_split'] in SPLITS and row['readable']]
    readable_auxiliary = [i for i in auxiliary if inventory[i]['readable']]
    exact_primary = {exact.find(i) for i in primary}
    duplicate_primary = {duplicates.find(i) for i in primary}
    groups_primary = {groups.find(i) for i in primary}
    primary_patient_ids = {inventory[i]['patient_id'] for i in primary} - {''}
    auxiliary_patient_ids = {inventory[i]['patient_id'] for i in readable_auxiliary} - {''}
    overlapping = [i for i in readable_auxiliary if duplicates.find(i) in duplicate_primary]
    overlapping_set = set(overlapping)
    exclusive = [i for i in readable_auxiliary if i not in overlapping_set]
    return {
        'policy': 'reconciliation_only', 'total': len(auxiliary), 'readable': len(readable_auxiliary),
        'unreadable': len(auxiliary) - len(readable_auxiliary),
        'exact_overlap_images': sum(exact.find(i) in exact_primary for i in readable_auxiliary),
        'confirmed_duplicate_overlap_images': len(overlapping),
        'confirmed_duplicate_overlap_paths': [inventory[i]['relative_path'] for i in overlapping],
        'without_confirmed_duplicate_in_primary_images': len(exclusive),
        'without_confirmed_duplicate_in_primary_groups': len({duplicates.find(i) for i in exclusive}),
        'without_confirmed_duplicate_in_primary_paths': [inventory[i]['relative_path'] for i in exclusive],
        'linked_to_primary_group_images': sum(groups.find(i) in groups_primary for i in readable_auxiliary),
        'patient_id_overlap': len(primary_patient_ids & auxiliary_patient_ids),
        'patient_id_only_in_auto_test': len(auxiliary_patient_ids - primary_patient_ids),
        'patient_id_available_images': sum(bool(inventory[i]['patient_id']) for i in readable_auxiliary),
    }


def _source_counts(inventory: list) -> dict:
    counts = {split: Counter({str(label): 0 for label in LABELS}) for split in SOURCE_SPLITS}
    for row in inventory:
        split = row['original_split'] or '(root)'
        label = str(row['label']) if row['label'] in LABELS else 'invalid'
        counts.setdefault(split, Counter())[label] += 1
    return {split: dict(counter) for split, counter in counts.items()}


def _patient_summary(manifest: pd.DataFrame) -> dict:
    used = manifest.loc[manifest['included']]
    return {
        'retained_images_without_patient_id': int((used['patient_id'] == '').sum()),
        'retained_images_with_metadata_id': int((used['patient_source'] == 'metadata').sum()),
        'retained_images_with_heuristic_id': int((used['patient_source'] == 'filename_heuristic').sum()),
        'unique_metadata_ids': int(used.loc[used['patient_source'] == 'metadata', 'patient_id'].nunique()),
        'unique_heuristic_ids': int(used.loc[used['patient_source'] == 'filename_heuristic', 'patient_id'].nunique()),
        'unique_known_or_inferred_ids': int(used.loc[used['patient_id'] != '', 'patient_id'].nunique()),
        'limitation': ('Independensi antarsubset hanya dapat diperiksa untuk ID pasien yang tersedia. '
                       'ID dari nama file adalah dugaan dan membutuhkan konfirmasi sumber.'),
    }


def _load_cached(output_dir: Path, key: str, dataset_root: Path) -> AuditResult | None:
    try:
        lock = json.loads((output_dir / 'manifest.lock.json').read_text(encoding='utf-8'))
        if lock['audit_key'] != key or lock['artifacts'].keys() != AUDIT_ARTIFACTS:
            return None
        artifacts = {name: (output_dir / name).read_bytes() for name in lock['artifacts']}
        if any(_digest(content) != lock['artifacts'][name] for name, content in artifacts.items()):
            return None
        audit = json.loads(artifacts['audit.json'])
        if (audit['dataset_root'] != str(dataset_root) or audit['audit_key'] != key
                or lock['ready'] != (not audit['blocking_issues'])):
            return None
        types = {column: str for column in MANIFEST_FIELDS}
        types.update(label='Int64', included=bool)
        manifest = pd.read_csv(BytesIO(artifacts['manifest.csv']), dtype=types, keep_default_na=False)
        manifest_hash = lock['artifacts']['manifest.csv']
        if _digest(_csv(manifest)) != manifest_hash or audit['manifest_sha256'] != manifest_hash:
            return None
    except (OSError, KeyError, AttributeError, TypeError, ValueError):
        return None
    return AuditResult(manifest, manifest_hash, audit)


def _result_or_raise(result: AuditResult, output_dir: Path) -> AuditResult:
    issues = result.audit['blocking_issues']
    if issues:
        raise ValueError(f'Audit menghentikan eksperimen. Lihat {output_dir / "audit.json"}. '
                         + ' '.join(issues))
    return result


def prepare_data(dataset_root: Path, output_dir: Path, config: dict, *, provenance: dict | None = None,
                 patient_metadata: Path | None = None, duplicate_review: Path | None = None) -> AuditResult:
    """Audit images and load or build one manifest shared by every training seed.

    Relative paths in manifests and optional inputs use POSIX separators. Patient metadata
    takes precedence over the optional filename regex. Raw source files are read only.
    """
    root = Path(dataset_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'dataset_root tidak ditemukan atau bukan direktori: {root}')
    output_dir = Path(output_dir).resolve()
    if output_dir == root or output_dir.is_relative_to(root):
        raise ValueError('Direktori keluaran audit harus berada di luar dataset_root.')
    settings, pattern = _settings(config)
    files, structure = _scan(root)
    patient_rows = _read_csv(patient_metadata, {'relative_path', 'patient_id'})
    reviews = _read_csv(duplicate_review, {'relative_path_a', 'relative_path_b', 'decision', 'reason'})
    patients = {row['relative_path']: row for row in patient_rows}
    candidates = {name for name, _, _ in files}
    if len(patients) != len(patient_rows):
        raise ValueError('Metadata pasien memiliki relative_path ganda.')
    unknown_metadata = patients.keys() - candidates
    if unknown_metadata:
        raise ValueError(f'Path metadata pasien tidak ada di inventaris: {sorted(unknown_metadata)[:5]}')
    if any(not row['patient_id'] and not row.get('orientation') for row in patient_rows):
        raise ValueError('Setiap baris metadata pasien membutuhkan patient_id atau orientation.')
    provenance = provenance if provenance is not None else {'status': 'not_provided'}
    versions = {'opencv': cv2.__version__, 'pillow': pillow_version, 'numpy': np.__version__,
                'pandas': pd.__version__, 'audit_module_sha256': _digest(Path(__file__).read_bytes())}
    input_digest = _digest(_json({'candidate_files': files, 'structure': structure}))
    key = _digest(_json({'raw_data': input_digest, 'patient_metadata': patient_rows, 'duplicate_review': reviews,
                         'settings': settings, 'provenance': provenance, 'versions': versions}))
    if cached := _load_cached(output_dir, key, root):
        return _result_or_raise(cached, output_dir)

    inventory, descriptors = _read_inventory(root, files, patients, pattern)
    exact, duplicates, groups, pair_report, review_issues = _duplicate_graph(root, inventory, descriptors, reviews, settings)
    manifest, split_summary, split_issues = _assemble_manifest(inventory, duplicates, groups, pair_report, settings)
    corrupt = [item for item in inventory if not item['readable']]
    invalid = [item for item in inventory if item['label'] not in LABELS]
    manifest_issues = _manifest_issues(manifest) if not split_issues else []
    structure_issues = [f'Folder subset utama hilang: {split}.' for split in structure['missing_primary_folders']]
    exclusion_reasons = Counter(reason.split(':', 1)[0] for reason in manifest.loc[~manifest['included'], 'reason'])
    manifest_file = _csv(manifest)
    manifest_hash = _digest(manifest_file)
    audit = {
        'audit_key': key, 'manifest_sha256': manifest_hash, 'dataset_content_sha256': input_digest,
        'dataset_root': str(root), 'provenance': provenance, 'versions': versions, 'settings': settings,
        'structure': structure, 'candidate_images': len(inventory), 'readable_images': len(descriptors),
        'unreadable_images': len(corrupt), 'invalid_label_images': len(invalid),
        'unique_decoded_pixel_hashes': len({inventory[index]['pixel_hash'] for index in descriptors}),
        'confirmed_duplicate_components': len(duplicates.members(descriptors)),
        'retained_images': int(manifest['included'].sum()), 'exclusion_reasons': dict(exclusion_reasons),
        'source_class_counts': _source_counts(inventory), 'split': split_summary,
        'auto_test': _reconcile_auxiliary(inventory, exact, duplicates, groups),
        'patients': _patient_summary(manifest),
        'duplicate_pairs_by_decision': dict(Counter(pair['decision'] for pair in pair_report)),
        'near_duplicate_method': {
            'algorithm': ('dHash horizontal dan vertikal 128 bit, MAE dan korelasi Pearson pada thumbnail '
                          '48 x 48, dan korelasi detail frekuensi tinggi pada thumbnail 96 x 96.'),
            'detail_correlation_min_duplicate': NEAR_DETAIL_DUPLICATE_MIN,
            'detail_correlation_min_review': NEAR_DETAIL_REVIEW_MIN,
            'detail_correlation_min_conflict_quarantine': NEAR_DETAIL_CONFLICT_MIN,
            'identity_policy': ('Pasangan dengan ID pasien berbeda atau sisi lutut berlawanan '
                                'dipertahankan sebagai citra terpisah dalam satu kelompok bila '
                                'detail spasial mendukung tinjauan. Pasangan yang mirip secara kasar '
                                'dan memiliki ID sama dicatat untuk tinjauan.'),
        },
        'blocking_issues': [*structure_issues, *review_issues, *split_issues, *manifest_issues],
    }

    artifacts = {'audit.json': _json(audit), 'manifest.csv': manifest_file}
    for name, rows in (('inventory.csv', inventory), ('corrupt.csv', corrupt), ('invalid_labels.csv', invalid)):
        table = pd.DataFrame(rows, columns=INVENTORY_FIELDS)
        table['label'] = table['label'].astype('Int64')
        artifacts[name] = _csv(table)
    pair_table = pd.DataFrame(pair_report, columns=DUPLICATE_FIELDS)
    pair_table[['label_a', 'label_b', 'hash_distance']] = pair_table[['label_a', 'label_b', 'hash_distance']].astype('Int64')
    artifacts['duplicates.csv'] = _csv(pair_table)
    lock_content = _json({
        'audit_key': key, 'ready': not audit['blocking_issues'],
        'artifacts': {name: _digest(content) for name, content in artifacts.items()},
    })
    with artifact_lock(output_dir / '.audit.lock'):
        for name, content in {**artifacts, 'manifest.lock.json': lock_content}.items():
            with atomic_output(output_dir / name) as temporary:
                temporary.write_bytes(content)
    return _result_or_raise(AuditResult(manifest, manifest_hash, audit), output_dir)
