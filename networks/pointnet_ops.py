"""Базовые pointcloud-операции в формате (B, C, N).

Раньше эти функции лежали в самом конце networks/PointNetPlusPlus.py.
Они НЕ были мёртвым кодом: SA- и FP-слои PointNet++ вызывают их напрямую,
поэтому они вынесены в отдельный общий модуль, чтобы их могли использовать
и другие сети из репозитория без копипасты.

Все функции реализованы на чистом PyTorch (без CUDA-расширений), поэтому
работают на CPU и на GPU одинаково.

Layout точек здесь — «каналы вперёд»: xyz имеет форму (B, 3, N),
признаки — (B, C, N). Это отличается от раскладки (B, N, C) в
networks/HybridTransformerPointnet2_utils.py — там используется CUDA-версия
pointnet2 для основной модели.
"""

import torch


def farthest_point_sample(xyz, npoint):
    """Farthest Point Sampling.

    Args:
        xyz: (B, 3, N) — координаты точек.
        npoint: число центроидов.

    Returns:
        (B, npoint) — индексы выбранных точек.
    """
    B, _, N = xyz.shape
    device = xyz.device
    centroids = torch.zeros(B, npoint, dtype=torch.long, device=device)
    distance = torch.ones(B, N, device=device) * 1e10
    farthest = torch.randint(0, N, (B,), device=device)
    batch_indices = torch.arange(B, device=device)

    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, :, farthest].unsqueeze(-1)  # (B, 3, 1)
        dist = torch.sum((xyz - centroid) ** 2, dim=1)  # (B, N)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.argmax(distance, dim=1)
    return centroids


def index_points(points, idx):
    """Сборка точек по индексам.

    Args:
        points: (B, C, N) — признаки/координаты.
        idx: (B, S) или (B, S, K) — индексы.

    Returns:
        (B, C, S) или (B, C, S, K).
    """
    device = points.device
    B, C, N = points.shape
    idx_shape = idx.shape
    idx = idx.reshape(B, -1)  # (B, S) или (B, S*K)
    batch_indices = torch.arange(B, device=device).view(B, 1).expand(B, idx.size(1))
    new_points = points[batch_indices, :, idx]  # (B, S или S*K, C)
    if len(idx_shape) == 3:  # idx был (B, S, K)
        new_points = new_points.reshape(B, idx_shape[1], idx_shape[2], C).permute(0, 3, 1, 2)
    else:  # idx был (B, S)
        new_points = new_points.permute(0, 2, 1)  # (B, C, S)
    return new_points


def square_distance(src, dst):
    """Квадрат расстояний между всеми парами точек.

    Args:
        src: (B, 3, N1).
        dst: (B, 3, N2).

    Returns:
        (B, N1, N2).
    """
    B, C, N1 = src.shape
    _, _, N2 = dst.shape
    assert C == 3, f"Expected 3 channels, got {C}"

    src_expanded = src.unsqueeze(3)  # (B, 3, N1, 1)
    dst_expanded = dst.unsqueeze(2)  # (B, 3, 1, N2)
    diff = src_expanded - dst_expanded
    dist = torch.sum(diff ** 2, dim=1)  # (B, N1, N2)
    return dist


def ball_query(new_xyz, xyz, radius, nsample):
    """Группировка точек в шар заданного радиуса вокруг каждого центроида.

    Args:
        new_xyz: (B, 3, npoint) — центроиды.
        xyz: (B, 3, N) — все точки.
        radius: радиус шара.
        nsample: сколько соседей брать.

    Returns:
        (B, npoint, nsample) — индексы соседей.
    """
    B, C, npoint = new_xyz.shape
    _, _, N = xyz.shape
    assert C == 3, f"Expected 3 channels, got {C}"
    sqrdists = square_distance(new_xyz, xyz)  # (B, npoint, N)
    device = sqrdists.device

    group_idx = torch.arange(N, device=device).view(1, 1, N).repeat(B, npoint, 1)  # (B, npoint, N)
    mask = sqrdists > radius ** 2
    group_idx[mask] = N  # помечаем точки вне радиуса
    group_idx = group_idx.sort(dim=-1)[0][:, :, :nsample]  # берём ближайшие

    mask = group_idx == N
    if mask.any():
        random_idx = torch.randint(0, N, (B, npoint, nsample), device=device)
        group_idx[mask] = random_idx[mask]
    return group_idx


def three_nn(xyz1, xyz2):
    """Три ближайших соседа из xyz2 для каждой точки xyz1.

    Args:
        xyz1: (B, 3, N1).
        xyz2: (B, 3, N2).

    Returns:
        dists: (B, N1, k), idx: (B, N1, k), где k = min(3, N2).
    """
    dists = square_distance(xyz1, xyz2)  # (B, N1, N2)
    N2 = xyz2.shape[2]
    k = min(3, N2)
    dists, idx = dists.topk(k, dim=-1, largest=False)
    return dists, idx


def three_interpolate(points, idx, weights):
    """Интерполяция признаков по трём ближайшим соседям (Inverse Distance Weighting).

    Args:
        points: (B, C, N2).
        idx: (B, N1, k).
        weights: (B, N1, k).

    Returns:
        (B, C, N1).
    """
    grouped_points = index_points(points, idx)  # (B, C, N1, k)
    result = torch.sum(grouped_points * weights.unsqueeze(1), dim=3)  # (B, C, N1)
    return result
