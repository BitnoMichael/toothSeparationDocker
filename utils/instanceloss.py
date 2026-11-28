"""Инстанс-лосс в стиле Mask2Former (код авторов репозитория) + метрики.

Что было
--------
`utils/instanceloss.py` у авторов содержал полный набор инстанс-потерь
(`InstMatcher`, `Cal_Loss`, `Cal_IOU`, `sigmoid_focal_loss`, `dice_loss`,
`dice_score`, `compute_mask_iou`), но НИ ОДНА из них не вызывалась: сеть
в репозитории была чисто семантической, а инстанс-голова в ней отсутствовала.

Что сделано
-----------
1. Код не выброшен, а подключён: добавлена прототипная query-голова
   (networks/HybridTransformer.py -> QueryPrototypeHead), которая выдаёт
   ровно тот интерфейс, который ждёт этот модуль:
       pred_logits : (B, Q, C+1)  — логиты классов (+1 колонка "объект не найден")
       pred_masks  : (B, Q, P)    — логиты масок по точкам
       pred_scores : (B, Q, 1)    — предсказание IoU
   Лосс подключён к Train_Hybrid.py флагом `--instance_query_loss`
   (по умолчанию ВЫКЛЮЧЕН, чтобы не сломать текущие чекпоинты).

2. Исправлены реальные баги в коде авторов (иначе он не запускается на
   нашей схеме меток):
   * «фон» и «объект не найден» — разные вещи. У авторов это одно и то же
     значение 14: им пропускались точки с меткой 14, и unmatched-запросы
     получали target-класс 14. В нашей схеме фон (дёсны) — это класс 0, а
     «объект не найден» — отдельная колонка 53. Поэтому оба значения
     теперь параметры: `bg_label` и `no_object_idx`.
   * Сопоставление классов: `target_classes_o = t[J]` бралось из
     `target.unique()`, у которого фон стоит В НАЧАЛЕ (0) — индексы
     сопоставления сдвигались на единицу. Теперь классы берутся напрямую
     из списка инстансов матчера (tgt_ids), поэтому выравнивание верное.
   * `num_instances.cuda()` ломало запуск на CPU -> `.to(device)`.
   * `BCE_with_logits(src_iou_scores (M,1), tgt_iou_scores (M,))` —
     несовпадение форм -> tgt приводится к (M,1).
   * Батчи без единого инстанса ломали венгерский алгоритм -> пропускаются.
   * `pred_masks` трактуются как логиты (sigmoid внутри), как и задумано
     авторами; наша голова выдаёт именно логиты.

Ограничение по построению: сопоставление (венгерский алгоритм) идёт под
no_grad — как и в оригинале Mask2Former; градиенты идут через лоссы по
маскам/классам, найденным по сопоставлению.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast
from scipy.optimize import linear_sum_assignment


def sigmoid_focal_loss(inputs, targets, alpha=0.25, gamma=2, reduction="none"):
    """Focal loss для бинарных меток (multilabel BCE + (1-p_t)^gamma)."""
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p = torch.sigmoid(inputs)
    p_t = p * targets + (1 - p) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)
    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss
    if reduction == "mean":
        loss = loss.mean()
    elif reduction == "sum":
        loss = loss.sum()
    return loss


def dice_score(inputs, targets):
    """Dice-коэффициент между масками (матрица pairwise)."""
    inputs = inputs.sigmoid()
    numerator = 2 * torch.matmul(inputs, targets.t())
    denominator = (
        inputs * inputs).sum(-1)[:, None] + (targets * targets).sum(-1)
    score = numerator / (denominator + 1e-4)
    return score


def get_src_permutation_idx(indices):
    """Индексы сопоставленных запросов с учётом батча."""
    # permute predictions following indices
    batch_idx = torch.cat([torch.full_like(src, i)
                          for i, (src, _) in enumerate(indices)])
    src_idx = torch.cat([src for (src, _) in indices])
    return batch_idx, src_idx


def get_tgt_permutation_idx(indices):
    """Индексы сопоставленных инстансов с учётом батча."""
    # permute targets following indices
    batch_idx = torch.cat([torch.full_like(tgt, i)
                          for i, (_, tgt) in enumerate(indices)])
    tgt_idx = torch.cat([tgt for (_, tgt) in indices])
    return batch_idx, tgt_idx


def compute_mask_iou(inputs, targets):
    """Построчный IoU двух наборов масок одинаковой формы (M, P)."""
    inputs = inputs.sigmoid()
    # thresholding
    binarized_inputs = (inputs >= 0.4).float()
    targets = (targets > 0.5).float()
    intersection = (binarized_inputs * targets).sum(-1)
    union = targets.sum(-1) + binarized_inputs.sum(-1) - intersection
    score = intersection / (union + 1e-6)
    return score


def dice_loss(inputs, targets, reduction='sum'):
    """Dice-лосс (1 - dice) для пары масок (M, P)."""
    inputs = inputs.sigmoid()
    assert inputs.shape == targets.shape
    numerator = 2 * (inputs * targets).sum(1)
    denominator = (inputs * inputs).sum(-1) + (targets * targets).sum(-1)
    loss = 1 - (numerator) / (denominator + 1e-4)
    if reduction == 'none':
        return loss
    return loss.sum()


class InstMatcher(nn.Module):
    """Венгерское сопоставление запросов с GT-инстансами (Hungarian matching).

    Стоимость пары = dice_score^alpha * prob_класса^beta, где prob_класса —
    вероятность класса GT-инстанса у запроса.

    Args:
        bg_label: метка точек, которые НЕ являются объектом (у нас 0 = дёсны).
        no_object_idx: индекс колонки «объект не найден» в pred_logits
            (у нас 53 — последняя колонка при 53 семантических классах).
    """

    def __init__(self, bg_label=14, no_object_idx=None):
        super().__init__()
        self.alpha = 0.8
        self.beta = 0.2
        self.mask_score = dice_score
        self.bg_label = bg_label
        self.no_object_idx = no_object_idx

    def forward(self, outputs, targets):
        """Сопоставляет запросы с GT-инстансами.

        Args:
            outputs: dict с 'pred_masks' (B,Q,P), 'pred_logits' (B,Q,C+1).
            targets: (B, P) — метка класса для каждой точки.

        Returns:
            indices: список (src_idx, tgt_idx) по батчу;
            tgt_masks: (num_inst, P) — маски GT-инстансов;
            tgt_ids: (num_inst,) — класс каждого GT-инстанса.
        """
        with torch.no_grad():
            B, N, _ = outputs["pred_masks"].shape
            pred_masks = outputs['pred_masks']
            pred_logits = outputs['pred_logits'].sigmoid()

            tgt_ids = []
            tgt_masks = []
            counts = []
            for batch_idx in range(targets.shape[0]):
                target = targets[batch_idx]
                cnt = 0
                for lbl in sorted(int(v) for v in torch.unique(target).tolist()):
                    if lbl == self.bg_label:  # фон — не объект
                        continue
                    tgt_ids.append(torch.tensor([lbl], dtype=torch.long,
                                               device=target.device))
                    tgt_mask = torch.where(target == lbl, 1, 0)
                    tgt_masks.append(tgt_mask.unsqueeze(0))
                    cnt += 1
                counts.append(cnt)

            if not tgt_ids:  # в батче нет ни одного зуба
                empty_masks = torch.zeros((0, targets.shape[1]),
                                          dtype=pred_masks.dtype,
                                          device=pred_masks.device)
                empty_ids = torch.zeros((0,), dtype=torch.long,
                                        device=pred_masks.device)
                return [], empty_masks, empty_ids

            tgt_ids = torch.cat(tgt_ids)
            tgt_masks = torch.cat(tgt_masks).to(pred_masks)

            pred_masks_flat = pred_masks.reshape(B * N, -1)

            with autocast(enabled=False):
                pm = pred_masks_flat.float()
                tm = tgt_masks.float()
                pl = pred_logits.reshape(B * N, -1).float()
                mask_score = self.mask_score(pm, tm)
                matching_prob = pl[:, tgt_ids]

                C = (mask_score ** self.alpha) * (matching_prob ** self.beta)

            C = C.view(B, N, -1).cpu()

            # Венгерское сопоставление отдельно по каждому элементу батча.
            indices = []
            offset = 0
            for i, size in enumerate(counts):
                if size == 0:
                    # нет инстансов — пустое сопоставление (иначе scipy падает)
                    indices.append((torch.zeros(0, dtype=torch.int64),
                                    torch.zeros(0, dtype=torch.int64)))
                    continue
                cost = C[i][:, offset:offset + size].numpy()
                row, col = linear_sum_assignment(cost, maximize=True)
                indices.append((torch.as_tensor(row, dtype=torch.int64),
                                torch.as_tensor(col, dtype=torch.int64) + offset))
                offset += size

            return indices, tgt_masks, tgt_ids


class Cal_Loss(nn.Module):
    """Инстанс-лосс (Mask2Former-стиль): focal по классам + dice/BCE по маскам
    + objectness по предсказанному IoU.

    Args:
        bg_label: метка точек-фона.
        no_object_idx: колонка «объект не найден» в pred_logits.
    """

    def __init__(self, bg_label=14, no_object_idx=None):
        super(Cal_Loss, self).__init__()
        self.bg_label = bg_label
        self.no_object_idx = no_object_idx
        self.matcher = InstMatcher(bg_label=bg_label, no_object_idx=no_object_idx)

    def forward(self, outputs, targets):
        indices, target_masks, tgt_ids = self.matcher(outputs, targets)
        device = outputs['pred_logits'].device

        num_instances = torch.as_tensor(
            [sum(len(v.unique()) - (1 if self.bg_label in v.unique() else 0)
                 for v in targets)],
            dtype=torch.float, device=device).clamp(min=1.0)

        # ---- loss по классам (focal) --------------------------------------
        src_logits = outputs['pred_logits']
        if self.no_object_idx is None:
            no_object_idx = src_logits.shape[-1] - 1
        else:
            no_object_idx = self.no_object_idx

        idx = get_src_permutation_idx(indices) if indices else (None, None)
        if idx[0] is None or idx[0].numel() == 0:
            zero = src_logits.sum() * 0.0
            return zero

        # Классы берём из списка инстансов матчера (выравнивание гарантировано).
        # tgt_idx[1] — глобальные номера GT-инстансов в порядке сопоставленных пар.
        tgt_idx = get_tgt_permutation_idx(indices)
        matched_tgt = tgt_idx[1].to(device)
        target_classes_o = tgt_ids.to(device)[matched_tgt]

        target_classes = torch.full(src_logits.shape[:2], no_object_idx,
                                    dtype=torch.int64, device=device)
        target_classes[idx] = target_classes_o

        src_logits_flat = src_logits.flatten(0, 1)
        target_classes_flat = target_classes.flatten(0, 1)

        pos_inds = torch.nonzero(target_classes_flat != no_object_idx,
                                 as_tuple=True)[0]
        labels = torch.zeros_like(src_logits_flat)
        labels[pos_inds, target_classes_flat[pos_inds]] = 1

        loss_labels = sigmoid_focal_loss(src_logits_flat, labels, alpha=0.25,
                                         gamma=2.0, reduction="sum") / num_instances

        # ---- loss по маскам (dice + BCE) и objectness ---------------------
        src_idx = idx

        src_masks = outputs["pred_masks"][src_idx].flatten(1)
        src_masks = src_masks.float()

        # Строки target_masks идут в порядке инстансов (батч за батчем), а
        # tgt_idx[1] содержит глобальные номера инстансов для сопоставленных
        # пар -> прямая индексация даёт выравнивание «запрос -> свой инстанс».
        # (У авторов здесь была формула с накоплением cum_sum, которая
        #  расходилась, если число ЗАПРОСОВ меньше числа инстансов.)
        target_masks_sel = target_masks[matched_tgt].float()

        ious = compute_mask_iou(src_masks, target_masks_sel)

        tgt_iou_scores = ious.view(-1, 1)
        src_iou_scores = outputs["pred_scores"][src_idx].float()

        loss_objectness = F.binary_cross_entropy_with_logits(
            src_iou_scores, tgt_iou_scores, reduction='mean')

        loss_dice = dice_loss(src_masks, target_masks_sel) / num_instances
        loss_mask = F.binary_cross_entropy_with_logits(
            src_masks, target_masks_sel, reduction='mean')
        loss_masks = 2.0 * loss_dice + 5.0 * loss_mask

        loss_all = 2.0 * loss_labels + 1.0 * loss_masks + 1.0 * loss_objectness
        return loss_all


class Cal_IOU(nn.Module):
    """Средний IoU сопоставленных пар (запрос -> GT-инстанс).

    Используется как метрика качества инстанс-сегментации в Test_Hybrid.py.
    """

    def __init__(self, bg_label=14, no_object_idx=None):
        super(Cal_IOU, self).__init__()
        self.bg_label = bg_label
        self.no_object_idx = no_object_idx
        self.matcher = InstMatcher(bg_label=bg_label, no_object_idx=no_object_idx)

    def forward(self, outputs, targets):
        indices, target_masks, _ = self.matcher(outputs, targets)
        if not indices or all(len(J) == 0 for (_, J) in indices):
            return torch.tensor(0.0, device=outputs['pred_logits'].device)

        src_idx = get_src_permutation_idx(indices)
        tgt_idx = get_tgt_permutation_idx(indices)
        src_masks = outputs["pred_masks"][src_idx].flatten(1).float()

        # Прямая индексация по глобальным номерам инстансов (см. Cal_Loss).
        target_masks_sel = target_masks[tgt_idx[1]].float()

        ious = compute_mask_iou(src_masks, target_masks_sel)
        return ious.mean()


def instance_iou_metric(cluster_labels, gt_instances):
    """IoU между предсказанными кластерами (инстансами зубов) и GT-инстансами.

    Качество инстансной сегментации - то, за что в челлендже 3DTeethSeg'22
    давали отдельный бал (TSA/TIR). Здесь: строится матрица IoU между
    предсказанными кластерами и истинными инстансами, сопоставление делается
    венгерским алгоритмом, берётся среднее IoU по сопоставленным парам.

    Использует compute_mask_iou из этого же модуля.

    Args:
        cluster_labels: (N,) номера кластеров (0 = фон).
        gt_instances: (N,) номера инстансов из GT (0 = фон).
    Returns:
        среднее IoU по сопоставленным парам (0.0, если нет инстансов).
    """
    cluster_labels = np.asarray(cluster_labels)
    gt_instances = np.asarray(gt_instances)
    pred_ids = [c for c in np.unique(cluster_labels) if c > 0]
    gt_ids = [g for g in np.unique(gt_instances) if g > 0]
    if not pred_ids or not gt_ids:
        return 0.0
    pred_masks = np.stack([(cluster_labels == c).astype(np.float32) for c in pred_ids], 0)
    tgt_masks = np.stack([(gt_instances == g).astype(np.float32) for g in gt_ids], 0)
    ious = compute_mask_iou(torch.from_numpy(pred_masks),
                             torch.from_numpy(tgt_masks)).cpu().numpy()
    row, col = linear_sum_assignment(-ious)
    return float(ious[row, col].mean())


if __name__ == "__main__":
    # Самопроверка интерфейса (как у авторов, но с явной схемой меток).
    torch.manual_seed(0)
    B, Q, P, C = 2, 8, 64, 5
    num_classes = 5           # классы 1..4 = зубы, 0 = фон
    no_object_idx = num_classes  # последняя колонка
    pred_logits = torch.randn(B, Q, num_classes + 1)
    pred_masks = torch.randn(B, Q, P)
    pred_scores = torch.randn(B, Q, 1)
    targets = torch.randint(0, num_classes, (B, P)).long()
    targets[:, :P // 2] = 0  # половина точек — фон

    outputs = {
        "pred_logits": pred_logits,
        "pred_masks": pred_masks,
        "pred_scores": pred_scores,
    }
    loss = Cal_Loss(bg_label=0, no_object_idx=no_object_idx)(outputs, targets)
    miou = Cal_IOU(bg_label=0, no_object_idx=no_object_idx)(outputs, targets)
    print("loss:", float(loss))
    print("mIoU (queries):", float(miou))
