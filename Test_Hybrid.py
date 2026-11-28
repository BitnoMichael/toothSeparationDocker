import os
import csv
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataloader.DataLoader_HybridTransformer import ObjDataset
from networks.HybridTransformer import HybridPointTransformer
from networks.TeethGnnPost_processing import (cluster_with_offsets,
                                              label_optimization)
from utils.instanceloss import instance_iou_metric, Cal_IOU
from utils.complete_check import complete_check, summarize_tooth_ious

DATASET_ROOT = './Dataset_900'


def compute_metrics_all_classes(logits, target, num_classes=53):
    """Старая метрика этого скрипта: среднее IoU по ВСЕМ 53 классам.

    ВНИМАНИЕ: для взрослого скана (32 постоянных зуба + фон) 20 классов
    51-85 пустые, поэтому IoU по ним = 0 и потолок этой метрики =
    33/53 = 0.62. Поэтому 89.51% mIoU из статьи по этой метрике получить
    невозможно - её считают по ПРИСУТСТВУЮЩИМ классам (см. compute_metrics_present).
    """
    pred = logits.argmax(dim=-1).reshape(-1)
    target_flat = target.reshape(-1)
    accuracy = (pred == target_flat).float().mean().item()
    iou = []
    for cls in range(num_classes):
        pred_cls = pred == cls
        target_cls = target_flat == cls
        intersection = (pred_cls & target_cls).float().sum().item()
        union = (pred_cls | target_cls).float().sum().item()
        iou.append(intersection / (union + 1e-6))
    return accuracy, float(np.mean(iou))


def compute_metrics_present(logits, target, num_classes=53):
    """Paper-comparable метрика: среднее IoU по классам, ПРИСУТСТВУЮЩИМ
    в образце (так считает оригинальный Train_Hybrid.py)."""
    pred = logits.argmax(dim=-1).reshape(-1)
    target_flat = target.reshape(-1)
    accuracy = (pred == target_flat).float().mean().item()
    iou = []
    for cls in range(num_classes):
        target_inds = target_flat == cls
        if target_inds.sum() > 0:
            pred_inds = pred == cls
            intersection = pred_inds[target_inds].long().sum().item()
            union = pred_inds.long().sum().item() + target_inds.long().sum().item() - intersection
            iou.append(intersection / (union + 1e-8))
    return accuracy, float(np.mean(iou)) if iou else 0.0


def confusion_miou(conf, num_classes=53):
    """mIoU по матрице ошибок, накопленной за весь набор (33 класса с gt>0)."""
    ious = []
    for c in range(num_classes):
        tp = conf[c, c].item()
        fp = conf[:, c].sum().item() - tp
        fn = conf[c, :].sum().item() - tp
        if tp + fp + fn == 0:
            continue
        ious.append(tp / (tp + fp + fn))
    return float(np.mean(ious)) if ious else 0.0


def get_args():
    p = argparse.ArgumentParser(description='Тест HybridPointTransformer на test-сплите')
    p.add_argument('--data_path', default=os.environ.get('DATA_PATH', f'{DATASET_ROOT}/test/data'))
    p.add_argument('--gt_path', default=os.environ.get('GT_PATH', f'{DATASET_ROOT}/test/ground-truth'))
    p.add_argument('--checkpoint_path', default=os.environ.get(
        'CHECKPOINT_PATH', './checkpoints/HybridTransformer_Final_6D_600_try5_53/checkpoint_best.pth'))
    p.add_argument('--out_dir', default='./test_results')
    p.add_argument('--num_classes', type=int, default=53)
    p.add_argument('--num_points', type=int, default=65536)
    p.add_argument('--batch_size', type=int, default=1)
    p.add_argument('--num_workers', type=int, default=2)
    p.add_argument('--d_model', type=int, default=256)
    p.add_argument('--nhead', type=int, default=4)
    p.add_argument('--bn_recalibrate', type=int, default=60,
                   help='сколько тестовых образцов пересчитать running-статистики BN')
    p.add_argument('--instance_postprocess', action='store_true',
                   help='кластеризация точек в зубы по offset-голове + '
                        'label optimization + метрика качества инстансов')
    p.add_argument('--max_samples', type=int, default=0, help='0 = весь сплит')
    p.add_argument('--complete_ratio', action='store_true',
                   help='посчитать долю полностью сегментированных зубов '
                        '(IoU зуба >= 0.9) — метрика авторов из utils/complete_check.py')
    return p.parse_args()


def main():
    args = get_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Testing HybridPointTransformer on {args.data_path}")

    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    state = checkpoint['model_state_dict'] if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint else checkpoint
    has_offset_head = any(k.startswith('offset_head.') for k in state)
    use_offset_head = args.instance_postprocess and has_offset_head
    if args.instance_postprocess and not has_offset_head:
        print("⚠️ В чекпоинте нет offset-головы -> инстанс-постпроцессинг отключён")

    # Query-голова (инстанс-сегментация через запросы, лосс авторов).
    has_query_head = any(k.startswith('query_head.') for k in state)
    use_query_head = has_query_head
    if has_query_head:
        print("✅ В чекпоинте есть query-голова -> считаем Cal_IOU по запросам")

    model = HybridPointTransformer(
        num_classes=args.num_classes,
        d_model=args.d_model,
        nhead=args.nhead,
        use_offset_head=use_offset_head,
        use_query_head=use_query_head,
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    print(f"Checkpoint loaded: {args.checkpoint_path}")

    dataset = ObjDataset(
        obj_dir=args.data_path,
        json_dir=args.gt_path,
        num_points=args.num_points,
        augment=False,
        binary=False,
        num_classes=args.num_classes,
        deterministic=True,
        compute_weights=False,
        return_offsets=use_offset_head,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers)

    # Пересчёт running-статистик BatchNorm на тестовом наборе.
    # Обучающие BN-статистики - экспоненциальное среднее по последним ~10
    # случайным сканам (batch_size=1, momentum=0.1). Оценка на 180 других
    # пациентах с такими "случайными" статистиками даёт зашумлённую метрику.
    # Пересчёт (без меток) делает финальную цифру воспроизводимой.
    k = args.bn_recalibrate
    if k > 0:
        bns = [m for m in model.modules()
               if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d))]
        model.eval()
        for m in bns:
            m.train()
        with torch.no_grad():
            for i, batch in enumerate(loader):
                if i >= k:
                    break
                model(batch['pos'].to(device), batch['x'].to(device))
        for m in bns:
            m.eval()
        print(f"BatchNorm running-stats recalibrated on {k} test samples (labels not used)")

    total_acc, total_miou, total_miou_present = 0.0, 0.0, 0.0
    total_inst_iou, n_inst = 0.0, 0
    total_query_iou, n_query = 0.0, 0
    cal_iou = Cal_IOU(bg_label=0, no_object_idx=args.num_classes) if use_query_head else None
    tooth_records = []
    conf = torch.zeros(args.num_classes, args.num_classes, dtype=torch.long)
    rows = []
    count = 0
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if args.max_samples and count >= args.max_samples:
                break
            pos, x, y = batch['pos'], batch['x'], batch['y']
            if use_offset_head or use_query_head:
                logits, offsets, query_out = model.forward_with_queries(pos, x)
            else:
                logits, offsets, query_out = model(pos, x), None, None

            acc, miou = compute_metrics_all_classes(logits, y, args.num_classes)
            acc_p, miou_p = compute_metrics_present(logits, y, args.num_classes)
            pred = logits.argmax(dim=-1).reshape(-1)
            conf += torch.bincount(y.reshape(-1) * args.num_classes + pred,
                                   minlength=args.num_classes ** 2).reshape(
                                       args.num_classes, args.num_classes).cpu()
            total_acc += acc
            total_miou += miou
            total_miou_present += miou_p
            count += 1

            # IoU инстансов по query-голове (инстанс-сегментация авторов).
            if use_query_head and query_out is not None:
                q_iou = float(cal_iou(query_out, y.to(device)))
                total_query_iou += q_iou
                n_query += 1

            # Полнота зубов (метрика авторов: доля зубов с IoU >= 0.9).
            if args.complete_ratio:
                rec, _ = complete_check(y.reshape(-1).cpu().numpy(),
                                        pred.cpu().numpy(),
                                        num_classes=args.num_classes)
                tooth_records.extend(rec)

            inst_iou = float('nan')
            if use_offset_head:
                # Постпроцессинг: точки -> кластеры (зубы) -> уточнённые метки.
                sem = logits[0].cpu().numpy()
                off = offsets[0].cpu().numpy()
                p = pos[0].cpu().numpy()
                clusters = cluster_with_offsets(sem, off, p)
                probs = torch.softmax(logits[0], dim=-1).cpu().numpy()
                refined = label_optimization(clusters, probs)
                gt_inst = batch['instances'][0].numpy() if 'instances' in batch else None
                if gt_inst is not None:
                    inst_iou = instance_iou_metric(clusters, gt_inst)
                    total_inst_iou += inst_iou
                    n_inst += 1
                    # метрики после постпроцессинга
                    ref_t = torch.from_numpy(refined).long().to(y.device)
                    _, miou_ref = compute_metrics_present(ref_t.view(1, -1), y, args.num_classes)
                    rows.append([os.path.basename(dataset.obj_files[i]), acc, miou,
                                 miou_p, miou_ref, inst_iou])
                    continue
            rows.append([os.path.basename(dataset.obj_files[i]), acc, miou, miou_p,
                         miou_p, inst_iou])

    final_acc = total_acc / count
    final_miou = total_miou / count
    final_miou_present = total_miou_present / count
    print(f"\nTest Accuracy:            {final_acc:.4f}")
    print(f"Test mIoU (all 53 cls):   {final_miou:.4f}   <- потолок 33/53 = 0.62")
    print(f"Test mIoU (present cls):  {final_miou_present:.4f}   <- comparable со статьёй")
    print(f"Test mIoU (confusion):    {confusion_miou(conf, args.num_classes):.4f}")
    if n_inst:
        print(f"Instance IoU (кластеры):  {total_inst_iou / n_inst:.4f}")
    if n_query:
        print(f"Instance IoU (запросы):   {total_query_iou / n_query:.4f}")
    if args.complete_ratio and tooth_records:
        summ = summarize_tooth_ious(tooth_records)
        print(f"Зубов всего:              {summ['n_teeth']}")
        print(f"Средний IoU зуба:          {summ['mean_iou']:.4f}")
        for key in sorted(k for k in summ if k.startswith('complete_ratio@')):
            print(f"Полных зубов {key}:        {summ[key] * 100:.2f}%")

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'Hybrid_test_results.txt'), 'w') as f:
        f.write(f"Accuracy: {final_acc:.6f}\n")
        f.write(f"mIoU_all53: {final_miou:.6f}\n")
        f.write(f"mIoU_present: {final_miou_present:.6f}\n")
        f.write(f"mIoU_confusion: {confusion_miou(conf, args.num_classes):.6f}\n")
        if n_inst:
            f.write(f"instance_iou: {total_inst_iou / n_inst:.6f}\n")
        if n_query:
            f.write(f"query_instance_iou: {total_query_iou / n_query:.6f}\n")
    with open(os.path.join(args.out_dir, 'Hybrid_test_results.csv'), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['sample', 'accuracy', 'mIoU_all53', 'mIoU_present',
                         'mIoU_present_postproc', 'instance_iou'])
        writer.writerows(rows)
    print(f"Results saved to {args.out_dir}/Hybrid_test_results.{{txt,csv}}")


if __name__ == '__main__':
    main()
