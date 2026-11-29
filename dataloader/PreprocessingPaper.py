# dataloader/PreprocessingPaper.py
# Shared preprocessing for ALL models, matching Dental_Springer_BMC_Adjusted_v3.pdf
# Algorithm 1 / Section 6.1:
#   - read 6-D vertex features (xyz + rgb)
#   - random Z-rotation within +/-10 deg (pi/18), scale in [0.9, 1.1], color jitter
#   - ElasticDistortion (training only)
#   - centre on centroid and unit-vector normalisation (max distance = 1)
#   - FDI -> [0, 52] label remapping (53 classes)
#   - sample to 65,536 points
#   - class weights w_c = (1 / log(1.02 + |C_c|)) / sum(...) * num_classes  (Eq. 2)
import json
import os
import random

import numpy as np
import torch
from torch_geometric.data import Data

from utils.elastic_distortion import ElasticDistortion


def patient_key(path):
    """Идентификатор пациента (case) по пути к .obj.

    В датасете 3DTeethSeg'22 один case = один пациент, а сканы хранятся как
    <case_id>/<case_id>_lower.obj и <case_id>/<case_id>_upper.obj
    (см. Split_Data_900.py, который пишет "<case>_lower"/"<case>_upper").
    "_lower"/"_upper" отбрасываются, чтобы обе челюсти одного пациента
    попали в одну и ту же выборку.

    Раньше эта логика жила только в DataLoader_HybridTransformer.py и была
    недоступна базовым моделям -> их сплит был по файлам, т.е. обе челюсти
    одного пациента могли оказаться и в train, и в val (утечка по пациенту).
    """
    stem = os.path.splitext(os.path.basename(str(path)))[0]
    for suffix in ('_lower', '_upper'):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


PAPER_NUM_POINTS = 65536
PAPER_ROT_MAX = np.pi / 18.0      # +/- 10 degrees
PAPER_SCALE_MIN = 0.9
PAPER_SCALE_MAX = 1.1
PAPER_MAX_VERTICES = 100000       # cap before the N=65,536 sampling (same setting as the Hybrid pipeline)
PAPER_TRAIN_RATIO = 0.7
PAPER_VAL_RATIO = 0.2
PAPER_TEST_RATIO = 0.1


def read_obj_features(obj_path):
    """Return (N, 6) float32 features [xyz, rgb]. Files carrying only xyz get rgb = 0."""
    rows = []
    with open(obj_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if parts and parts[0] == 'v':
                try:
                    values = list(map(float, parts[1:7]))
                except (ValueError, IndexError):
                    continue
                if len(values) == 6:
                    rows.append(values)
    features = np.asarray(rows, dtype=np.float32)
    if len(features) == 0:
        raise ValueError(f"No 6-column vertices found in {obj_path}")
    return features


def read_ground_truth(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)
    return np.asarray(data['labels'], dtype=np.int64)


def remap_labels_fdi(labels, num_classes=53):
    """FDI two-digit notation -> [0, 52] (53 classes). Same mapping as the Hybrid pipeline."""
    if num_classes != 53:
        remapped = np.where(labels == 0, 0, labels)
        remapped = np.where((labels >= 11) & (labels <= 28), labels - 10, remapped)
        remapped = np.where((labels >= 31) & (labels <= 48), labels - 30 + 17, remapped)
        return np.clip(remapped, 0, num_classes - 1)

    remapped = np.full_like(labels, -1)
    remapped = np.where(labels == 0, 0, remapped)
    for fdi in range(11, 19):
        remapped = np.where(labels == fdi, fdi - 10, remapped)
    for fdi in range(21, 29):
        remapped = np.where(labels == fdi, fdi - 20 + 8, remapped)
    for fdi in range(31, 39):
        remapped = np.where(labels == fdi, fdi - 30 + 16, remapped)
    for fdi in range(41, 49):
        remapped = np.where(labels == fdi, fdi - 40 + 24, remapped)
    for fdi in range(51, 56):
        remapped = np.where(labels == fdi, fdi - 50 + 32, remapped)
    for fdi in range(61, 66):
        remapped = np.where(labels == fdi, fdi - 60 + 37, remapped)
    for fdi in range(71, 76):
        remapped = np.where(labels == fdi, fdi - 70 + 42, remapped)
    for fdi in range(81, 86):
        remapped = np.where(labels == fdi, fdi - 80 + 47, remapped)

    unmapped = remapped < 0
    if unmapped.any():
        print(f"Warning: {unmapped.sum()} labels could not be remapped. "
              f"Unique: {np.unique(labels[unmapped])}")
    return np.clip(remapped, 0, num_classes - 1)


def augment_features(features):
    """Random Z-rotation +/-10 deg, scale [0.9, 1.1], color jitter +/-(+-0.1)."""
    pos = features[:, :3].copy()
    if random.random() > 0.5:
        angle = np.random.uniform(-PAPER_ROT_MAX, PAPER_ROT_MAX)
        rot_matrix = np.array([[np.cos(angle), -np.sin(angle), 0],
                               [np.sin(angle), np.cos(angle), 0],
                               [0, 0, 1]], dtype=np.float32)
        pos = pos @ rot_matrix.T
    if random.random() > 0.5:
        pos *= np.random.uniform(PAPER_SCALE_MIN, PAPER_SCALE_MAX)

    colors = features[:, 3:].copy()
    if random.random() > 0.5:
        colors += np.random.uniform(-0.1, 0.1, 3)
    colors = np.clip(colors, 0, 1)

    return np.hstack([pos, colors])


def elastic_distort(features, elastic_distortion=None):
    """
    ElasticDistortion applied to the point positions (training only).

    Defensive: some torch_points3d builds, when called on a bare `Data(pos=...)`
    object (no `Batch`/`num_nodes` bookkeeping), return a `pos` tensor whose
    shape does not match the input -- historically a 2-element array -- which
    triggers a NumPy broadcast error of the form
    `operands could not be broadcast together with shapes (N,3) (2,)` and
    cascades across the entire validation pass on HF jobs. We validate the
    returned shape and fall back to the un-distorted positions if anything
    looks wrong, so one bad augmentation never stalls training.
    """
    from utils.elastic_distortion import ElasticDistortion
    if elastic_distortion is None:
        elastic_distortion = ElasticDistortion(apply_distorsion=True,
                                               granularity=[0.2, 0.8],
                                               magnitude=[0.4, 1.6])
    try:
        src_pos = features[:, :3].copy()
        data_obj = Data(pos=torch.from_numpy(src_pos))
        distorted = elastic_distortion(data_obj)
        new_pos = distorted.pos.numpy()
        if new_pos.shape == src_pos.shape:
            features[:, :3] = new_pos
        else:
            print(f"Warning: ElasticDistortion returned shape {new_pos.shape}, "
                  f"expected {src_pos.shape}. Skipping distortion for this sample.")
    except Exception as e:
        print(f"Warning: ElasticDistortion failed ({e}). Skipping distortion for this sample.")
    return features


def normalize_pos(pos):
    """Centroid-centre and unit-radius normalisation (max distance = 1)."""
    pos = pos - np.mean(pos, axis=0)
    max_dist = np.max(np.sqrt(np.sum(pos ** 2, axis=1)))
    if max_dist > 1e-8:
        pos = pos / max_dist
    return pos


def apply_point_noise(features, sigma=0.0, rng=None):
    """Гауссов шум по координатам (после нормализации).

    Работает в НОРМАЛИЗОВАННЫХ координатах: 1.0 = максимальный радиус скана.
    Так параметр не зависит от физического размера челюсти (у разных пациентов
    он разный) и становится сопоставимым между сканами.

    Шум действует как регуляризатор: модель не может «выучить» точные
    координаты вершин, поэтому меньше запоминает конкретные сканы.
    При sigma = 0 (по умолчанию) поведение не меняется.

    Args:
        features: (N, 6) — xyz + rgb.
        sigma: СКО шума по каждой координате (в нормализованных единицах).
        rng: генератор np.random (для воспроизводимости).
    """
    if sigma is None or sigma <= 0:
        return features
    rng = rng if rng is not None else np.random
    noise = rng.normal(0.0, sigma, size=features[:, :3].shape).astype(np.float32)
    features[:, :3] += noise
    return features


def drop_points(features, labels, p=0.0, rng=None, instances=None):
    """Случайный дропаут вершин (тренировочная регуляризация).

    Имитирует неполный скан (окклюзия, пропущенные участки) и заставляет
    сеть не полагаться на «все точки всегда на месте».
    При p = 0 (по умолчанию) ничего не меняется.

    Returns:
        (features, labels) или (features, labels, instances), если instances
        передан.
    """
    if p is None or p <= 0:
        return (features, labels, instances) if instances is not None else (features, labels)
    rng = rng if rng is not None else np.random
    n = len(features)
    keep = max(1, int(round(n * (1.0 - p))))
    if keep >= n:
        return (features, labels, instances) if instances is not None else (features, labels)
    idx = rng.choice(n, keep, replace=False)
    idx.sort()
    if instances is not None:
        return features[idx], labels[idx], instances[idx]
    return features[idx], labels[idx]


def sample_fixed(features, labels, num_points):
    if len(features) < num_points:
        indices = np.random.choice(len(features), num_points, replace=True)
    else:
        indices = np.random.choice(len(features), num_points, replace=False)
    return features[indices], labels[indices]


def preprocess_sample(features, labels, num_points=PAPER_NUM_POINTS,
                      augment=True, max_vertices=PAPER_MAX_VERTICES,
                      elastic_distortion=None, noise_sigma=0.0,
                      point_dropout=0.0):
    """Full Algorithm-1 preprocessing for one sample (same order as the Hybrid pipeline).

    Дополнительно (только при augment=True, т.е. только на train):
      * point_dropout - доля случайно выброшенных вершин;
      * noise_sigma  - СКО гауссова шума по координатам в нормализованных
        единицах (1.0 = максимальный радиус скана).
    Оба параметра по умолчанию 0 - поведение не меняется.
    """
    min_len = min(len(features), len(labels))
    features, labels = features[:min_len], labels[:min_len]

    if max_vertices and len(features) > max_vertices:
        indices = np.random.choice(len(features), max_vertices, replace=False)
        features, labels = features[indices], labels[indices]

    if augment:
        features = augment_features(features)
        features = elastic_distort(features, elastic_distortion)

    features[:, :3] = normalize_pos(features[:, :3])

    if augment and point_dropout > 0:
        features, labels = drop_points(features, labels, point_dropout)
    if augment and noise_sigma > 0:
        features = apply_point_noise(features, noise_sigma)

    labels = remap_labels_fdi(labels)

    features, labels = sample_fixed(features, labels, num_points)
    return features, labels


def paper_class_weights(json_files, num_classes=53):
    """Eq. 2: w_c = (1 / log(1.02 + |C_c|)) / sum_c(...) * num_classes."""
    counts = np.zeros(num_classes, dtype=np.float64)
    for json_path in json_files:
        labels = remap_labels_fdi(read_ground_truth(json_path), num_classes)
        for c in range(num_classes):
            counts[c] += int(np.sum(labels == c))
    counts = np.where(counts == 0, 1, counts)
    weights = 1.0 / np.log(1.02 + counts)
    weights = weights / np.sum(weights) * num_classes
    return weights.astype(np.float32)


def paper_split(n_samples, train_ratio=PAPER_TRAIN_RATIO,
                val_ratio=PAPER_VAL_RATIO, test_ratio=PAPER_TEST_RATIO,
                seed=42, groups=None):
    """70 / 20 / 10 deterministic split. Returns (train_idx, val_idx, test_idx).

    groups (опционально) - список идентификаторов пациента (по одному на
    образец). Если он задан, сплит делается ПО ПАЦИЕНТАМ: обе челюсти одного
    case попадают в одну и ту же часть. Без groups поведение прежнее (по
    файлам) - именно из-за него базовые модели в Table 2 получали завышенную
    метрику: ~70% валидационных сканов имели «вторую челюсть» в train.
    """
    rng = np.random.RandomState(seed)
    indices = np.arange(n_samples)
    rng.shuffle(indices)
    if groups is None:
        n_train = int(n_samples * train_ratio)
        n_val = int(n_samples * val_ratio)
        n_test = n_samples - n_train - n_val
        return (indices[:n_train], indices[n_train:n_train + n_val],
                indices[n_train + n_val:])

    # группировка по пациенту
    uniq = sorted(set(groups))
    rng.shuffle(uniq)
    n_pat_train = int(len(uniq) * train_ratio)
    n_pat_val = int(len(uniq) * val_ratio)
    part = {}
    for i, g in enumerate(uniq):
        if i < n_pat_train:
            part[g] = 0
        elif i < n_pat_train + n_pat_val:
            part[g] = 1
        else:
            part[g] = 2
    buckets = [[], [], []]
    for idx in indices:
        buckets[part[groups[idx]]].append(idx)
    return (np.array(buckets[0], dtype=np.int64),
            np.array(buckets[1], dtype=np.int64),
            np.array(buckets[2], dtype=np.int64))


def patient_groups(dataset):
    """Идентификатор пациента для каждого образца датасета (obj_files)."""
    obj_files = getattr(dataset, 'obj_files', None)
    if obj_files is None:
        pairs = getattr(dataset, 'pairs', None)
        if pairs is None:
            return None
        obj_files = [p[0] for p in pairs]
    return [patient_key(p) for p in obj_files]