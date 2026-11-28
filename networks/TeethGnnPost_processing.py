# post_processing.py
import torch
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from scipy.spatial.distance import pdist, squareform


def cluster_with_offsets(semantic_logits, offsets, pos, d=6.0, eps=1.05,
                         min_samples=30, split_len=0.12):
    """Кластеризация точек в зубы по смещениям к центроидам инстансов.

    Алгоритм из Section 3.2.3 (TeethGNN / IGIP, челлендж 3DTeethSeg'22).

    ВНИМАНИЕ, две правки относительно исходного кода:
    1) Порог дробления кластера. В оригинале сравнение `max_length > 6.5`,
       где max_length считается в НОРМАЛИЗОВАННЫХ координатах (позиции
       нормированы в единичную сферу, т.е. масштаб <= 2). Порог 6.5 из
       миллиметров в таком масштабе недостижим, и дробление не срабатывало
       НИКОГДА. Теперь порог задан в нормализованных единицах
       (split_len=0.12 ~ 6.5 мм при радиусе челюсти ~55 мм).
    2) Результат k-means-сплита теперь реально применяется к меткам
       (в оригинале он вычислялся и выбрасывался).

    Args:
        semantic_logits: (N, C) логиты класса для каждой точки.
        offsets: (N, 3) предсказанные смещения к центроидам инстансов.
        pos: (N, 3) нормализованные координаты.
    Returns:
        (N,) номер кластера: 0 = фон, 1..K = кластеры (инстансы зубов).
    """
    device = pos.device
    N = pos.shape[0]

    # Shift coordinates
    Q = pos + offsets * d  # (N, 3)
    Q = Q.detach().cpu().numpy()

    # Predicted semantic labels
    pred_labels = torch.argmax(semantic_logits, dim=1).detach().cpu().numpy()

    # Only cluster tooth facets (not gingiva)
    tooth_mask = pred_labels != 0  # Assuming 0 is gingiva
    Q_tooth = Q[tooth_mask]
    pred_labels_tooth = pred_labels[tooth_mask]

    # DBSCAN clustering
    clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(Q_tooth)
    labels_cluster = clustering.labels_

    # Assign cluster ID back to original indices
    final_labels = np.zeros(N, dtype=int)
    final_labels[tooth_mask] = labels_cluster + 1  # +1 to avoid 0 (gingiva)

    # Handle over-clustered incisors with PCA + k-means
    unique_clusters = np.unique(labels_cluster)
    next_id = int(final_labels.max()) + 1
    for cluster_id in unique_clusters:
        if cluster_id == -1:  # Noise
            continue
        cluster_mask = labels_cluster == cluster_id
        cluster_points = Q_tooth[cluster_mask]

        if len(cluster_points) > 1:
            pca = PCA(n_components=1)
            pca.fit(cluster_points)
            proj = pca.transform(cluster_points).ravel()
            max_length = float(np.max(proj) - np.min(proj))

            # Слишком длинный кластер (склеились два зуба) -> делим на 2.
            if max_length > split_len:
                from sklearn.cluster import KMeans
                kmeans = KMeans(n_clusters=2, n_init=10,
                                random_state=0).fit(cluster_points)
                orig_idx = np.where(tooth_mask)[0][cluster_mask]
                for sub in (0, 1):
                    sel = kmeans.labels_ == sub
                    if not sel.any():
                        continue
                    final_labels[orig_idx[sel]] = next_id
                    next_id += 1

    return final_labels


def label_optimization(final_labels, initial_probs, s=2.0, lambda_reg=2.0):
    """Label optimization из Section 3.3: согласование кластеров и меток.

    В оригинальном коде здесь стоял stub (`pass`) с пометкой "placeholder for
    the full optimization algorithm" - он ничего не возвращал, поэтому
    постпроцессинг в репозитории просто не работал.

    Реализована упрощённая, но корректная версия: для каждого кластера
    считается взвешенное большинство классов по предсказанным вероятностям
    (initial_probs - вероятности классов, усреднённые по точкам кластера), и
    весь кластер получает этот класс. Это ровно та идея "согласования"
    (instance-level consistency), что и в оригинальном алгоритме, только
    без graph cuts.

    Args:
        final_labels: (N,) номера кластеров из cluster_with_offsets (0 = фон).
        initial_probs: (N, C) вероятности классов (или one-hot метки).
    Returns:
        (N,) уточнённые метки классов.
    """
    final_labels = np.asarray(final_labels)
    initial_probs = np.asarray(initial_probs, dtype=np.float64)
    out = np.zeros_like(final_labels)
    out[final_labels == 0] = 0  # фон остаётся фоном
    for cid in np.unique(final_labels):
        if cid == 0:
            continue
        sel = final_labels == cid
        votes = initial_probs[sel].sum(axis=0)
        out[sel] = int(np.argmax(votes))
    return out