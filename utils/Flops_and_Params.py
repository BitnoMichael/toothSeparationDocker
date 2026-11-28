"""Подсчёт FLOPs (MACs) и числа параметров для моделей репозитория.

Что было в оригинале
--------------------
`utils/Flops_and_Params.py` у авторов измерял `MeshSegNet` — модель из
другого проекта (ThisNet), в нашем репозитории её нет, поэтому скрипт был
мёртвым и даже не запускался (`ImportError` на `networks.MeshSegNet`).

Что здесь
---------
Измерение для реально используемых моделей:
    hybrid      — HybridPointTransformer (основная модель)
    pointnet    — PointNetSegmentation
    pointnetpp  — PointNetPlusPlus
    dgcnn       — DGCNN_Dilated
    transformer — EfficientPointTransformer

Запуск:

    python utils/Flops_and_Params.py                       # все модели, 65536 точек
    python utils/Flops_and_Params.py --model hybrid --num_points 65536

FLOPs считаются через `thop` (есть в requirements.txt) и означают число
multiply-accumulate операций. Операции поиска ближайших соседей (FPS,
kNN) в них НЕ входят — считаются только свёртки/линейные слои.
Если `thop` недоступен, выводится только число параметров.
"""

import argparse

import torch

from networks.HybridTransformer import HybridPointTransformer
from networks.PointNet import PointNetSegmentation
from networks.PointNetPlusPlus import PointNetPlusPlus
from networks.Cust_DGCNN_Dilated import DGCNN_Dilated
from networks.TransformerNet import EfficientPointTransformer


def _hybrid_inputs(n, device):
    pos = torch.randn(1, 3, n, device=device)
    x = torch.randn(1, 6, n, device=device)
    return (pos, x)


def _pointnet_inputs(n, device):
    return (torch.randn(1, 6, n, device=device),)


def _pointnetpp_inputs(n, device):
    return (torch.randn(1, 6, n, device=device),)


def _dgcnn_inputs(n, device):
    # DGCNN_Dilated сам транспонирует (B, N, 6) -> (B, 6, N)
    return (torch.randn(1, n, 6, device=device),)


def _transformer_inputs(n, device):
    return (torch.randn(1, 3, n, device=device),)


MODELS = {
    'hybrid': (lambda nc, d_model, nhead: HybridPointTransformer(
        num_classes=nc, d_model=d_model, nhead=nhead), _hybrid_inputs),
    'pointnet': (lambda nc, d_model, nhead: PointNetSegmentation(
        num_classes=nc), _pointnet_inputs),
    'pointnetpp': (lambda nc, d_model, nhead: PointNetPlusPlus(
        num_classes=nc), _pointnetpp_inputs),
    'dgcnn': (lambda nc, d_model, nhead: DGCNN_Dilated(
        num_classes=nc), _dgcnn_inputs),
    'transformer': (lambda nc, d_model, nhead: EfficientPointTransformer(
        num_classes=nc), _transformer_inputs),
}


def count_params(model):
    """Число обучаемых параметров."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_flops(model, inputs):
    """MACs через thop. Возвращает None, если thop недоступен."""
    try:
        from thop import profile
    except Exception as exc:
        print(f"⚠️ thop недоступен ({exc}) — FLOPs не считаем")
        return None
    try:
        macs, _ = profile(model, inputs=inputs, verbose=False)
        return float(macs)
    except Exception as exc:
        print(f"⚠️ thop не смог измерить модель: {exc}")
        return None


def describe_model(model, inputs):
    """Краткое описание модели: параметры + MACs.

    Используется из Train_Hybrid.py (флаг --print_complexity), чтобы при
    старте обучения видеть сложность реально обучаемой сети.
    """
    n_params = count_params(model)
    macs = count_flops(model, inputs)
    return {
        'params': n_params,
        'macs': macs,
        'macs_g': (macs / 1e9) if macs is not None else None,
    }


def main():
    p = argparse.ArgumentParser(description='FLOPs и число параметров моделей репозитория')
    p.add_argument('--model', default='all',
                   choices=['all'] + sorted(MODELS.keys()),
                   help='какую модель измерять (по умолчанию — все)')
    p.add_argument('--num_classes', type=int, default=53)
    p.add_argument('--num_points', type=int, default=65536)
    p.add_argument('--d_model', type=int, default=256)
    p.add_argument('--nhead', type=int, default=4)
    p.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    args = p.parse_args()

    device = torch.device(args.device if args.device == 'cpu' or torch.cuda.is_available() else 'cpu')
    names = sorted(MODELS.keys()) if args.model == 'all' else [args.model]

    print(f"{'модель':<14}{'параметры':>14}{'MACs (G)':>14}{'MACs/точка':>14}")
    print('-' * 56)
    for name in names:
        builder, input_fn = MODELS[name]
        model = builder(args.num_classes, args.d_model, args.nhead).to(device).eval()
        n_params = count_params(model)
        inputs = input_fn(args.num_points, device)
        macs = count_flops(model, inputs)
        macs_g = macs / 1e9 if macs is not None else float('nan')
        per_point = (macs / max(args.num_points, 1)) if macs is not None else float('nan')
        print(f"{name:<14}{n_params:>14,}{macs_g:>14.3f}{per_point:>14.1f}")
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    print(f"\nТочек на образец: {args.num_points}; классов: {args.num_classes}")
    print("MACs не включают поиск соседей (FPS/kNN) — только свёртки и линейные слои.")


if __name__ == '__main__':
    main()
