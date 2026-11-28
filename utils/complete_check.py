"""Полнота сегментации зубов: доля «полных» зубов (метрика авторов, наш формат).

Что было в оригинале репозитория
--------------------------------
`utils/complete_check.py` у авторов был скриптом с жёстко зашитыми путями
(`/home/lipengcheng/Codes/ThisNet/3D-BoNet/log_split2/...`), который читал
`.ply`-файлы с цветовой разметкой, сравнивал предсказание с GT и считал
долю зубов, сегментированных с IoU > 0.90 ("complete teeth ratio").
В нашем репозитории этот скрипт не запускался вообще (мёртвый код), а его
логика на формате .ply к нашим данным неприменима: у нас .obj + .json с
FDI-кодами, а предсказание — это массив классов на вершину.

Что здесь
---------
Тот же смысл перенесён на наш формат:
  * для каждого зуба (класс > 0, присутствующий в GT) считается IoU между
    маской GT и маской предсказания того же класса;
  * «полный» зуб = IoU >= порога (по умолчанию 0.9, как у авторов);
  * агрегаты по набору: доля полных зубов, средний IoU зуба, доля зубов
    с IoU >= 0.5 (объединение/пересечение).

Использование
-------------
1) Из кода (основной путь) — `Test_Hybrid.py` вызывает `complete_check()`
   для каждого скана и печатает агрегированные значения.
2) Из CLI — для готовых предсказаний, сохранённых как .npy:

    python utils/complete_check.py --gt_path <gt_dir> --pred_path <pred_dir> \
        --out complete_check.csv
"""

import argparse
import csv
import os

import numpy as np


def tooth_iou_per_class(gt_labels, pred_labels, num_classes=53, ignore_background=True):
    """IoU по каждому зубу (классу), присутствующему в GT.

    Args:
        gt_labels: (N,) — истинные метки (уже в remap-виде 0..52).
        pred_labels: (N,) — предсказанные метки.
        num_classes: число классов (53 для FDI-схемы).
        ignore_background: не учитывать класс 0 (фон) как «зуб».

    Returns:
        list of dict: {'cls', 'iou', 'gt_points', 'pred_points', 'intersection'}.
    """
    gt_labels = np.asarray(gt_labels).reshape(-1)
    pred_labels = np.asarray(pred_labels).reshape(-1)
    if gt_labels.shape != pred_labels.shape:
        raise ValueError(f"Разные длины: gt={gt_labels.shape}, pred={pred_labels.shape}")

    records = []
    for cls in np.unique(gt_labels):
        cls = int(cls)
        if ignore_background and cls == 0:
            continue
        if cls >= num_classes:
            continue
        gt_mask = gt_labels == cls
        pred_mask = pred_labels == cls
        intersection = int(np.logical_and(gt_mask, pred_mask).sum())
        union = int(np.logical_or(gt_mask, pred_mask).sum())
        records.append({
            'cls': cls,
            'iou': intersection / (union + 1e-6),
            'gt_points': int(gt_mask.sum()),
            'pred_points': int(pred_mask.sum()),
            'intersection': intersection,
        })
    return records


def summarize_tooth_ious(records, thresholds=(0.5, 0.7, 0.8, 0.9)):
    """Агрегирует per-зуб IoU в сводку.

    Returns dict: mean_iou, n_teeth, complete_ratio@<t> для каждого порога,
    а также mean_iou_detected (по зубам, для которых модель что-то предсказала).
    """
    if not records:
        return {'n_teeth': 0, 'mean_iou': 0.0, 'mean_iou_detected': 0.0}

    ious = np.array([r['iou'] for r in records], dtype=np.float64)
    out = {
        'n_teeth': int(len(records)),
        'mean_iou': float(ious.mean()),
        'mean_iou_detected': float(ious[ious > 0].mean()) if (ious > 0).any() else 0.0,
    }
    for t in thresholds:
        out[f'complete_ratio@{t:.2f}'] = float((ious >= t).mean())
    return out


def complete_check(gt_labels, pred_labels, num_classes=53,
                   thresholds=(0.5, 0.7, 0.8, 0.9)):
    """Считает полноту зубов для одного скана.

    Returns (records, summary).
    """
    records = tooth_iou_per_class(gt_labels, pred_labels, num_classes=num_classes)
    return records, summarize_tooth_ious(records, thresholds=thresholds)


def _load_gt(path):
    """Читает GT из .json (формат набора данных) или .npy."""
    if path.endswith('.json'):
        import json
        with open(path, 'r') as f:
            data = json.load(f)
        labels = np.asarray(data['labels'], dtype=np.int64)
    else:
        labels = np.load(path)
    # GT в датасете хранится в FDI-нотации (11..85), приводим к 0..52.
    from dataloader.PreprocessingPaper import remap_labels_fdi
    return remap_labels_fdi(labels)


def check_dataset_completeness(obj_dir, gt_dir, check_geometry=True, num_classes=53):
    """Проверка комплектности датасета: .obj <-> .json и корректность меток.

    Args:
        obj_dir: папка с .obj (обычно <split>/data).
        gt_dir: папка с .json (обычно <split>/ground-truth).
        check_geometry: сверять ли число вершин .obj с числом меток .json
            (требует чтения всех .obj — медленно на больших наборах).
        num_classes: число классов (53).

    Returns dict с отчётом:
        n_obj, n_json, missing_gt, missing_obj, vertex_mismatch,
        unknown_codes (словарь код->точек), n_teeth_total, empty_scans.
    """
    from dataloader.PreprocessingPaper import remap_labels_fdi

    obj_files = {}
    for root, _, files in os.walk(obj_dir):
        for f in files:
            if f.endswith('.obj'):
                rel = os.path.relpath(os.path.join(root, f), obj_dir)
                obj_files[os.path.splitext(rel)[0]] = os.path.join(root, f)

    json_files = {}
    for root, _, files in os.walk(gt_dir):
        for f in files:
            if f.endswith('.json'):
                rel = os.path.relpath(os.path.join(root, f), gt_dir)
                json_files[os.path.splitext(rel)[0]] = os.path.join(root, f)

    missing_gt = sorted(set(obj_files) - set(json_files))
    missing_obj = sorted(set(json_files) - set(obj_files))
    vertex_mismatch = []
    unknown_codes = {}
    n_teeth_total = 0
    empty_scans = []

    for stem, jf in json_files.items():
        try:
            with open(jf, 'r') as f:
                data = json.load(f)
            labels = np.asarray(data['labels'], dtype=np.int64)
        except Exception:
            continue
        if labels.size == 0:
            empty_scans.append(stem)
            continue
        n_teeth = int(np.unique(labels[labels > 0]).size)
        n_teeth_total += n_teeth
        if n_teeth == 0:
            empty_scans.append(stem)
        remapped = remap_labels_fdi(labels, num_classes=num_classes)
        # Неизвестные коды: не 0 и не из диапазона FDI 11..85.
        mask_unknown = (labels > 0) & ((labels < 11) | (labels > 85))
        for c in np.unique(labels[mask_unknown]):
            unknown_codes[int(c)] = unknown_codes.get(int(c), 0) + int(
                (labels == c).sum())
        if check_geometry and stem in obj_files:
            n_v = _count_obj_vertices(obj_files[stem])
            if n_v != labels.size:
                vertex_mismatch.append((stem, n_v, int(labels.size)))
        del remapped

    return {
        'n_obj': len(obj_files),
        'n_json': len(json_files),
        'missing_gt': missing_gt,
        'missing_obj': missing_obj,
        'vertex_mismatch': vertex_mismatch,
        'unknown_codes': unknown_codes,
        'n_teeth_total': n_teeth_total,
        'empty_scans': empty_scans,
    }


def _count_obj_vertices(obj_path):
    """Быстрый подсчёт вершин в .obj (без загрузки в numpy)."""
    n = 0
    with open(obj_path, 'r') as f:
        for line in f:
            if line.startswith('v '):
                n += 1
    return n


def format_completeness_report(report, split=''):
    """Человекочитаемый отчёт по комплектности датасета."""
    head = f'[{split}] ' if split else ''
    lines = [
        f"{head}.obj: {report['n_obj']}, .json: {report['n_json']}",
        f"{head}без GT: {len(report['missing_gt'])}, без .obj: {len(report['missing_obj'])}",
        f"{head}несовпадение числа вершин и меток: {len(report['vertex_mismatch'])}",
        f"{head}зубов всего (сумма по сканам): {report['n_teeth_total']}",
        f"{head}сканов без зубов: {len(report['empty_scans'])}",
    ]
    if report['unknown_codes']:
        lines.append(f"{head}неизвестные FDI-коды: {report['unknown_codes']}")
    if report['missing_gt'][:5]:
        lines.append(f"{head}примеры без GT: {report['missing_gt'][:5]}")
    if report['vertex_mismatch'][:5]:
        lines.append(f"{head}примеры несовпадений: {report['vertex_mismatch'][:5]}")
    return '\n'.join(lines)


def _find_pairs(gt_dir, pred_dir):
    pairs = []
    for name in sorted(os.listdir(gt_dir)):
        gt_path = os.path.join(gt_dir, name)
        base = os.path.splitext(name)[0]
        if not os.path.isfile(gt_path):
            continue
        pred_path = None
        for ext in ('.npy', '.json'):
            cand = os.path.join(pred_dir, base + ext)
            if os.path.exists(cand):
                pred_path = cand
                break
        if pred_path is None:
            continue
        pairs.append((gt_path, pred_path))
    return pairs


def main():
    p = argparse.ArgumentParser(
        description='Доля полностью сегментированных зубов (IoU зуба >= порога).')
    p.add_argument('--gt_path', required=True, help='папка с GT (.json) или (.npy)')
    p.add_argument('--pred_path', required=True,
                   help='папка с предсказаниями (.npy с метками на вершину)')
    p.add_argument('--out', default='complete_check.csv', help='CSV с per-зуб IoU')
    p.add_argument('--num_classes', type=int, default=53)
    p.add_argument('--threshold', type=float, default=0.9,
                   help='порог "полного" зуба (по умолчанию 0.9, как у авторов)')
    args = p.parse_args()

    pairs = _find_pairs(args.gt_path, args.pred_path)
    if not pairs:
        print(f"❌ Не найдено пар GT/предсказание в {args.gt_path} и {args.pred_path}")
        return

    all_records = []
    for gt_path, pred_path in pairs:
        gt = _load_gt(gt_path)
        pred = np.load(pred_path) if pred_path.endswith('.npy') else np.loadtxt(pred_path)
        pred = np.asarray(pred).reshape(-1).astype(np.int64)
        records, _ = complete_check(gt, pred, num_classes=args.num_classes)
        for r in records:
            r['sample'] = os.path.basename(gt_path)
        all_records.extend(records)

    summary = summarize_tooth_ious(all_records)
    print(f"\nЗубов всего: {summary['n_teeth']}")
    print(f"Средний IoU зуба: {summary['mean_iou']:.4f}")
    for key in sorted(k for k in summary if k.startswith('complete_ratio@')):
        print(f"{key}: {summary[key] * 100:.2f}%")

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['sample', 'cls', 'iou', 'gt_points', 'pred_points', 'intersection'])
        for r in all_records:
            writer.writerow([r['sample'], r['cls'], f"{r['iou']:.6f}",
                             r['gt_points'], r['pred_points'], r['intersection']])
    print(f"\nPer-зуб IoU сохранён в {args.out}")
    print(f"Порог 'полного' зуба: {args.threshold:.2f} -> "
          f"{summary.get(f'complete_ratio@{args.threshold:.2f}', float('nan')) * 100:.2f}%")


if __name__ == '__main__':
    main()
