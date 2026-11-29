"""
Train_Hybrid.py — обучение HybridPointTransformer (53 класса, 3DTeethSeg'22).

Патч от 2026-11-26. Что изменено и почему (см. DIAGNOSTIC.md):

  1. Восстановление после early stopping больше не "зацикливает" обучение.
     Раньше resume шёл из checkpoint_best.pth, а счётчик patience не
     восстанавливался => каждый перезапуск проигрывал одни и те же эпохи и
     снова упирался в early stopping ("обучение снова встало").

  2. Валидационная метрика считается по матрице ошибок (confusion), накопленной за
     всю эпоху, а не как среднее по образцам. Прежний вариант усреднял
     per-sample mIoU, а внутри образца - IoU только по присутствующим
     классам; для 53 классов с 65% фона такая оценка крайне шумная
     (sd = 0.044, размах 0.209-0.353 на вашем логе), и early stopping
     срабатывал раньше времени.

  3. Ранняя остановка теперь по EMA от сглаженной метрики, а patience
     восстанавливается из чекпоинта.

  4. Разбиение на train/val - по пациентам (case), а не по файлам.
     Раньше обе челюсти одного пациента могли попасть и в train, и в val.
     По умолчанию используются готовые папки Dataset_900/train и
     Dataset_900/validation (то самое разбиение 70/20/10 из документации).

  5. AMP (fp16) ВЫКЛЮЧЕН по умолчанию: это единственное численное отличие
     Docker-образа от оригинального репозитория, и именно оно усиливает
     нестабильность метрики. Включается флагом --amp.

  6. Детерминированная валидация: FPS со случайной стартовой точкой
     (torch.randint) заменён на детерминированный в eval-режиме, а
     подвыборка точек на validation фиксирована.
"""
import os
import csv
import argparse
import shutil
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import SubsetRandomSampler
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from tqdm import tqdm
import torch.nn.functional as F

from dataloader.DataLoader_HybridTransformer import ObjDataset, patient_key
from networks.HybridTransformer import HybridPointTransformer
from utils.creat_loggings import creat_loggings
from utils.gpu_memory_log import gpu_memory_log
from utils.Flops_and_Params import describe_model
from utils.instanceloss import Cal_Loss


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss
        return focal_loss.mean()


class ConfusionMeter:
    """Метрики по матрице ошибок (confusion), накопленной за эпоху.

    mIoU считается один раз на весь набор: TP[c] / (TP[c] + FP[c] + FN[c]).
    Это НЕ то же самое, что прежнее "среднее по образцам от среднего по
    присутствующим классам", но оценка в сотни раз стабильнее.
    """

    def __init__(self, num_classes, device='cpu'):
        self.n = num_classes
        self.device = device
        self.conf = torch.zeros(num_classes, num_classes, dtype=torch.long, device=device)
        # Матрицы ошибок отдельно по челюстям: 1..16 = верхняя, 17..32 = нижняя.
        # Нужно, чтобы видеть, не «переучивается» ли модель на одну челюсть
        # за счёт другой (в суммарной per-class метрике это не видно).
        self.conf_jaw = {'upper': torch.zeros(num_classes, num_classes,
                                              dtype=torch.long, device=device),
                         'lower': torch.zeros(num_classes, num_classes,
                                              dtype=torch.long, device=device)}

    def update(self, pred, target, jaw=None):
        pred = pred.detach().view(-1)
        target = target.detach().view(-1)
        k = (target >= 0) & (target < self.n)
        pred, target = pred[k], target[k]
        idx = (target * self.n + pred).to(torch.long)
        binc = torch.bincount(idx, minlength=self.n * self.n).reshape(self.n, self.n)
        self.conf += binc
        if jaw in self.conf_jaw:
            self.conf_jaw[jaw] += binc

    def compute(self):
        conf = self.conf.double()
        tp = conf.diag()
        gt = conf.sum(1)          # истинных точек каждого класса
        pp = conf.sum(0)          # предсказанных точек каждого класса
        union = gt + pp - tp
        iou = torch.where(union > 0, tp / union.clamp(min=1), torch.zeros_like(tp))
        present = gt > 0
        miou = iou[present].mean().item() if present.any() else 0.0
        acc = (tp.sum() / conf.sum().clamp(min=1)).item()
        return acc, miou


class DentalSegmentationTrainer:
    def __init__(self, config):
        self.config = config
        self.device = config['device']
        self.best_miou = 0.0        # лучший "сырой" mIoU (для отчёта)
        self.best_score = 0.0       # лучший EMA-score (по нему early stopping)
        self.val_ema = None
        os.makedirs(config['save_path'], exist_ok=True)

        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.criterion = None
        self.early_stop_counter = 0
        self.patience = config.get('early_stopping_patience', 20)
        # Как в базовых скриптах репозитория (Train_PointNet*.py, Train_kpconv.py):
        # early stopping не срабатывает раньше min_epochs, иначе шумная метрика
        # убивает обучение на 20-40-й эпохе (именно это происходило).
        self.min_epochs = config.get('min_epochs', 0)
        self._min_epochs_warned = False
        self.ema_alpha = config.get('ema_alpha', 0.3)
        # AMP scaler для смешанной точности (включается только при наличии CUDA).
        self.use_amp = config.get('use_amp', False)
        self.scaler = GradScaler(enabled=self.use_amp)
        # Диагностика AMP: считаем "переполнения" (inf/nan в градиентах), при
        # которых GradScaler ПРОПУСКАЕТ шаг оптимизатора. Если счётчик растёт
        # на каждой "плохой" эпохе - виноват fp16.
        self.amp_overflows = 0
        self._last_scale = self.scaler.get_scale() if self.use_amp else None

    # ------------------------------------------------------------------ metrics
    def compute_metrics(self, pred, target):
        """Старая (legacy) метрика: среднее по образцам. Оставлена для сравнения."""
        pred_classes = pred.argmax(dim=-1).view(-1)
        target_flat = target.view(-1)
        accuracy = (pred_classes == target_flat).float().mean().item()
        iou_per_class = []
        for cls in range(self.config['num_classes']):
            pred_inds = (pred_classes == cls)
            target_inds = (target_flat == cls)
            if target_inds.sum() > 0:
                intersection = (pred_inds[target_inds]).long().sum().item()
                union = pred_inds.long().sum().item() + target_inds.long().sum().item() - intersection
                iou_per_class.append(intersection / (union + 1e-8))
        return accuracy, np.mean(iou_per_class) if iou_per_class else 0.0

    def run_epoch(self, model, loader, criterion, optimizer, is_train, accumulation_steps=1):
        model.train(is_train)
        total_loss, total_acc, total_iou = 0.0, 0.0, 0.0
        total_acc_leg, total_iou_leg = 0.0, 0.0
        desc = "Training" if is_train else "Validation"
        meter = ConfusionMeter(self.config['num_classes'], device=self.device)
        use_conf = self.config.get('metric', 'confusion') == 'confusion'

        if is_train:
            optimizer.zero_grad()

        for i, batch in enumerate(tqdm(loader, desc=desc, leave=False)):
            pos = batch['pos'].to(self.device)
            x = batch['x'].to(self.device)
            y = batch['y'].to(self.device)

            with torch.set_grad_enabled(is_train), autocast(enabled=self.use_amp):
                if self.use_instance_loss or self.use_query_loss:
                    outputs, offsets, query_out = model.forward_with_queries(pos, x)
                else:
                    outputs = model(pos, x)
                    offsets, query_out = None, None
                loss = criterion(outputs.reshape(-1, self.config['num_classes']), y.reshape(-1))
                if self.use_query_loss and query_out is not None:
                    # Инстанс-лосс авторов (Mask2Former-стиль): венгерское
                    # сопоставление запросов с GT-зубами + focal по классам +
                    # dice/BCE по маскам + objectness по IoU.
                    loss = loss + self.config['instance_query_loss'] * self.query_criterion(
                        query_out, y)
                if self.use_instance_loss and 'offsets' in batch:
                    # Офсеты к центроидам инстансов (зубов). Ошибка считается
                    # только по точкам зубов: у фона офсет не определён.
                    tgt_off = batch['offsets'].to(self.device)
                    inst = batch['instances'].to(self.device)
                    mask = (inst > 0).unsqueeze(-1).float()
                    off_err = (offsets - tgt_off).abs() * mask
                    denom = mask.sum().clamp(min=1.0)
                    loss = loss + self.config['instance_loss'] * (off_err.sum() / denom)

            if is_train:
                loss_scaled = loss / accumulation_steps
                self.scaler.scale(loss_scaled).backward()

                if (i + 1) % accumulation_steps == 0 or (i + 1) == len(loader):
                    self.scaler.step(optimizer)
                    self.scaler.update()
                    if self.use_amp:
                        scale_now = self.scaler.get_scale()
                        if scale_now < self._last_scale:
                            # scale уменьшился => был inf/nan, шаг оптимизатора пропущен
                            self.amp_overflows += 1
                        self._last_scale = scale_now
                    optimizer.zero_grad()

            if use_conf:
                meter.update(outputs.argmax(dim=-1), y, jaw=self._jaw_of(y))
                acc = iou = 0.0
            else:
                acc, iou = self.compute_metrics(outputs, y)
            # Legacy-метрика (среднее IoU по классам, ПРИСУТСТВУЮЩИМ в образце) -
            # именно её считает оригинальный Train_Hybrid.py и именно по ней
            # можно сравниваться с числами статьи (89.51% mIoU).
            acc_leg, iou_leg = self.compute_metrics(outputs, y)
            total_acc_leg += acc_leg
            total_iou_leg += iou_leg
            total_loss += loss.item() * accumulation_steps
            total_acc += acc
            total_iou += iou

        if use_conf:
            acc, miou = meter.compute()
        else:
            acc, miou = total_acc / len(loader), total_iou / len(loader)
        return {'loss': total_loss / len(loader), 'accuracy': acc, 'mIoU': miou,
                'accuracy_legacy': total_acc_leg / len(loader),
                'mIoU_legacy': total_iou_leg / len(loader),
                'confusion': (meter.conf.cpu().numpy() if use_conf else None),
                'confusion_jaw': ({j: c.cpu().numpy()
                                   for j, c in meter.conf_jaw.items()}
                                  if use_conf else None)}

    # ------------------------------------------------------------------ BatchNorm
    # КЛЮЧЕВОЙ МЕХАНИЗМ НЕСТАБИЛЬНОСТИ val-метриКИ.
    #
    # Во время обучения BatchNorm работает в train-режиме и считает статистики
    # по текущему батчу. В eval-режиме он использует running-статистики -
    # экспоненциальное среднее с momentum (по умолчанию 0.1), то есть
    # усреднение примерно по последним 1/0.1 = 10 батчам. При batch_size=1
    # это статистики последних ~10 СЛУЧАЙНЫХ сканов обучающей выборки.
    # Оценка на validation (360 других сканов) идёт с этими "случайными"
    # статистиками -> каждый epoch метрика скачет, хотя веса меняются
    # плавно. Поэтому: (а) увеличиваем окно (momentum), (б) по желанию
    # пересчитываем running-статистики на самом eval-наборе (без меток).
    def _bn_snapshot(self):
        return {k: v.detach().clone() for k, v in self.model.state_dict().items()
                if 'running_mean' in k or 'running_var' in k or 'num_batches_tracked' in k}

    def _bn_restore(self, snap):
        if not snap:
            return
        sd = self.model.state_dict()
        sd.update(snap)
        self.model.load_state_dict(sd)

    def _bn_recalibrate(self, loader, k):
        """Пересчитать running-статистики BN на K образцах eval-набора (метки не используются)."""
        if not k:
            return
        bns = [m for m in self.model.modules()
               if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
        if not bns:
            return
        self.model.eval()                 # dropout и прочее - как при оценке
        for m in bns:
            m.train()                     # но BN пересчитывает статистику
        with torch.no_grad():
            for i, batch in enumerate(loader):
                if i >= k:
                    break
                self.model(batch['pos'].to(self.device), batch['x'].to(self.device))
        for m in bns:
            m.eval()
        print(f"    BN пересчитан на {k} образцах eval-набора")

    # ------------------------------------------------------------------ checkpoints
    def _state(self, epoch):
        return {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scaler_state_dict': self.scaler.state_dict(),
            'scheduler_state_dict': (self.scheduler.state_dict()
                                     if self.scheduler is not None else None),
            'best_miou': self.best_miou,
            'best_score': self.best_score,
            'early_stop_counter': self.early_stop_counter,
            'val_ema': float(self.val_ema) if self.val_ema is not None else 0.0,
            # Тип метрики: без него нельзя понять, сравнима ли best_mIoU
            # из старого чекпоинта с текущей метрикой.
            'metric': self.config.get('metric', 'confusion'),
        }

    def load_checkpoint(self, checkpoint_path):
        if not os.path.exists(checkpoint_path):
            print(f"⚠️ No checkpoint found at {checkpoint_path}. Starting from scratch.")
            return 0

        print(f"🔁 Loading checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        sd = checkpoint['model_state_dict']
        # Query-голова (и offset-голова) появились позже основной модели:
        # в старых чекпоинтах их весов нет -> грузим строго, но с strict=False
        # для отсутствующих НОВЫХ голов, иначе resume невозможен.
        missing = [k for k in sd.keys()]
        own = set(self.model.state_dict().keys())
        extra = [k for k in missing if k not in own]
        absent = [k for k in own if k not in sd]
        if extra or absent:
            print(f"⚠️ Чекпоинт не полностью совпадает с моделью: "
                  f"в чекпоинте лишнего {len(extra)}, в модели нет {len(absent)} "
                  f"-> грузим с strict=False (совпавшие веса берутся как есть)")
            if absent:
                print(f"    Не загружено (нет в чекпоинте): {absent[:6]}"
                      f"{' ...' if len(absent) > 6 else ''}")
            self.model.load_state_dict(sd, strict=False)
        else:
            self.model.load_state_dict(sd)
        print("✅ Model weights loaded successfully")

        # --- сравнимость порога early stopping ------------------------------
        # Если чекпоинт сохранён по ДРУГОЙ метрике (legacy mIoU по образцам vs
        # confusion-mIoU за эпоху), его best_mIoU нельзя сравнивать с текущей
        # метрикой: значения на разных шкалах. Иначе early stopping срабатывает
        # сразу или не срабатывает никогда.
        ckpt_metric = checkpoint.get('metric')
        cur_metric = self.config.get('metric', 'confusion')
        # У чекпоинтов, сохранённых ДО патча, ключа 'metric' нет - они всегда
        # считались legacy-метрикой (среднее по образцам).
        if ckpt_metric is None:
            ckpt_metric = 'legacy'
        metric_changed = ckpt_metric != cur_metric
        if metric_changed:
            print(f"⚠️  В чекпоинте метрика '{ckpt_metric}', а сейчас '{cur_metric}' — "
                  f"значения несопоставимы.")
            print("    Сбрасываю порог early stopping (best/patience/EMA) в 0.")
            print("    (Чтобы начать с чистого листа - добавьте --fresh_start.)")
        if 'best_miou' in checkpoint and not metric_changed:
            self.best_miou = checkpoint['best_miou']
            print(f"✅ Loaded best mIoU: {self.best_miou:.4f}")
        self.best_score = 0.0 if metric_changed else checkpoint.get('best_score', self.best_miou)
        if 'early_stop_counter' in checkpoint and not metric_changed:
            self.early_stop_counter = checkpoint['early_stop_counter']
            print(f"✅ Restored early-stop counter: {self.early_stop_counter}")
        if checkpoint.get('val_ema') and not metric_changed:
            self.val_ema = float(checkpoint['val_ema'])

        if 'optimizer_state_dict' in checkpoint and self.optimizer is not None:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            print("✅ Optimizer state loaded")
            # LR из командной строки перекрывает сохранённый в чекпоинте.
            # Иначе --lr молча игнорируется при resume, а с --scheduler none
            # обучение продолжилось бы с lr ~1e-6 (хвост косинуса) и не
            # двигалось бы вообще.
            for g in self.optimizer.param_groups:
                if abs(g['lr'] - self.config['lr']) > 1e-12:
                    print(f"ℹ️ LR из чекпоинта ({g['lr']:.3e}) заменён на --lr "
                          f"({self.config['lr']:.3e})")
                    g['lr'] = self.config['lr']

        if 'scaler_state_dict' in checkpoint and self.scaler is not None:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
            print("✅ AMP scaler state loaded")

        if (self.scheduler is not None and checkpoint.get('scheduler_state_dict') is not None):
            # Без этого счётчик CosineAnnealingWarmRestarts сбрасывается и
            # график LR начинается заново после каждого перезапуска.
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            print("✅ LR scheduler state loaded")

        if 'epoch' in checkpoint:
            start_epoch = checkpoint['epoch'] + 1
            print(f"✅ Resuming from epoch {start_epoch}")
            return start_epoch

        print("⚠️ No epoch info in checkpoint. Starting from epoch 1.")
        return 0

    def _initialize_components(self, dataset, load_checkpoint=True):
        self.use_instance_loss = float(self.config.get('instance_loss', 0.0)) > 0.0
        self.use_query_loss = float(self.config.get('instance_query_loss', 0.0)) > 0.0
        self.query_criterion = None
        if self.use_query_loss:
            # query-голова: Q запросов -> маски/классы; лосс авторов
            # (utils/instanceloss.py). Фон = класс 0 (дёсны),
            # "объект не найден" = последняя колонка (53).
            self.query_criterion = Cal_Loss(bg_label=0,
                                            no_object_idx=self.config['num_classes'])
        self.model = HybridPointTransformer(
            num_classes=self.config['num_classes'],
            d_model=self.config['d_model'],
            nhead=self.config['nhead'],
            debug=self.config.get('debug_model', False),
            use_offset_head=self.use_instance_loss,
            use_query_head=self.use_query_loss,
            num_queries=int(self.config.get('num_queries', 32)),
        ).to(self.device)
        if self.use_instance_loss:
            print(f"✅ Offset-голова включена (инстанс-лосс, "
                  f"lambda={self.config['instance_loss']})")

        # Сложность модели (параметры + MACs). Раньше для этого лежал
        # неработающий utils/Flops_and_Params.py (он мерил чужую MeshSegNet).
        if self.config.get('print_complexity'):
            try:
                n = int(self.config.get('num_points', 65536))
                dummy_pos = torch.zeros(1, 3, n, device=self.device)
                dummy_x = torch.zeros(1, 6, n, device=self.device)
                info = describe_model(self.model, (dummy_pos, dummy_x))
                print(f"✅ Сложность модели: параметров {info['params']:,}"
                      + (f", MACs {info['macs_g']:.3f} G" if info['macs_g'] else ""))
            except Exception as exc:
                print(f"⚠️ не удалось посчитать сложность модели: {exc}")

        # Окно усреднения running-статистик BatchNorm (см. _bn_recalibrate).
        bn_momentum = self.config.get('bn_momentum', 0.01)
        n_bn = 0
        for m in self.model.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                m.momentum = bn_momentum
                n_bn += 1
        print(f"✅ BatchNorm: momentum={bn_momentum} (модулей {n_bn})")

        class_weights = dataset.get_label_weights().to(self.device)
        self.criterion = FocalLoss(gamma=self.config['focal_gamma'], alpha=class_weights)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=self.config['lr'],
                                     weight_decay=self.config['weight_decay'])

        # Планировщик LR. ВО ВСЕХ БАЗОВЫХ скриптах репозитория он есть
        # (CosineAnnealingWarmRestarts T_0=20, T_mult=2, eta_min=1e-6),
        # а в Train_Hybrid.py его не было НИКОГДА: главная модель обучалась
        # с постоянным lr=1e-4 все 250 эпох -> модель быстро застревает в
        # остром минимуме и переобучается, а val-метрика выходит на плато.
        self.scheduler = None
        if self.config.get('scheduler', 'cosine_warm_restarts') == 'cosine_warm_restarts':
            self.scheduler = CosineAnnealingWarmRestarts(
                self.optimizer,
                T_0=self.config.get('scheduler_t0', 20),
                T_mult=self.config.get('scheduler_tmult', 2),
                eta_min=self.config.get('scheduler_eta_min', 1e-6),
            )
            print(f"✅ LR scheduler: CosineAnnealingWarmRestarts "
                  f"(T_0={self.config.get('scheduler_t0', 20)}, "
                  f"T_mult={self.config.get('scheduler_tmult', 2)}, "
                  f"eta_min={self.config.get('scheduler_eta_min', 1e-6)})")
        else:
            print("⚠️  LR scheduler отключён (--scheduler none): постоянный lr")

        if not load_checkpoint:
            return 0

        save_path = self.config['save_path']
        last = os.path.join(save_path, 'checkpoint_last.pth')
        best = os.path.join(save_path, 'checkpoint_best.pth')

        mode = self.config.get('resume_mode', 'auto')
        if mode == 'none':
            print("▶️  --fresh_start: игнорирую существующие чекпоинты, обучение с нуля.")
            return 0
        if mode == 'weights_only':
            # Тёплый старт: берём ТОЛЬКО веса, сбрасываем всю обучающую
            # историю (best/patience/EMA/номер эпохи) - метрика и разбиение
            # изменились, старая история к ним неприменима.
            for p in (best, last):
                if os.path.exists(p):
                    print(f"▶️  --resume_weights: беру только веса из {os.path.basename(p)}")
                    return self._load_weights_only(p)
            print("⚠️  --resume_weights: чекпоинт не найден, обучение с нуля.")
            return 0

        # Выбор файла чекпоинта для ПРОДОЛЖЕНИЯ обучения.
        #
        # По умолчанию (auto) берётся checkpoint_last.pth, а НЕ best.
        # Причина: при плоской/шумной val-метрике "лучший" чекпоинт -
        # это статистический выброс (один удачный epoch), а не заведомо
        # лучшая модель. Для продолжения обучения правильная стартовая
        # точка - последняя (самая обученная и не «выбранная шумом»).
        # checkpoint_best.pth при этом продолжает обновляться отдельно -
        # именно его надо отдавать на финальную оценку.
        resume_from = self.config.get('resume_from', 'auto')
        if resume_from == 'last':
            checkpoint_path = last
        elif resume_from == 'best':
            checkpoint_path = best
        else:
            checkpoint_path = last if os.path.exists(last) else best

        if not os.path.exists(checkpoint_path):
            print(f"▶️  Чекпоинт не найден ({os.path.basename(checkpoint_path)}) - обучение с нуля.")
            return 0
        print(f"▶️  Продолжаем из {os.path.basename(checkpoint_path)}")

        # Страховка: перед тем как новый код перезапишет checkpoint_best.pth,
        # сохраняем старую копию - чтобы веса до патча остались доступны
        # (например, чтобы сделать тёплый старт с другой метрикой).
        if checkpoint_path == best:
            backup = os.path.join(save_path, 'checkpoint_best_prepatch.pth')
            if os.path.exists(checkpoint_path) and not os.path.exists(backup):
                shutil.copy2(checkpoint_path, backup)
                print(f"🗄️  Старый checkpoint_best сохранён как {os.path.basename(backup)}")

        return self.load_checkpoint(checkpoint_path)

    def _load_weights_only(self, path):
        """Загрузить только веса модели, сбросив обучающее состояние."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.best_miou = 0.0
        self.best_score = 0.0
        self.early_stop_counter = 0
        self.val_ema = None
        print("✅ Веса загружены, обучающее состояние сброшено (best/patience/EMA = 0).")
        return 0

    # ------------------------------------------------------------------ per-class
    @staticmethod
    def _jaw_of(target):
        """Челюсть сэмпла по его GT-меткам: 1..16 = верхняя, 17..32 = нижняя.

        Классы 33+ (молочные зубы) в обеих челюстях, поэтому при их
        присутствии ориентируемся на постоянные зубы.
        """
        t = target.detach().view(-1)
        if t.numel() == 0:
            return None
        present = torch.unique(t)
        has_upper = bool(((present >= 1) & (present <= 16)).any())
        has_lower = bool(((present >= 17) & (present <= 32)).any())
        if has_upper and not has_lower:
            return 'upper'
        if has_lower and not has_upper:
            return 'lower'
        return None

    @staticmethod
    def _fdi_code(cls):
        """Индекс класса (0-52) -> FDI-код зуба (0 = фон)."""
        if cls == 0:
            return 0
        for base, fdi_lo, fdi_hi in ((1, 11, 18), (9, 21, 28), (17, 31, 38),
                                    (25, 41, 48), (33, 51, 55), (38, 61, 65),
                                    (43, 71, 75), (48, 81, 85)):
            if base <= cls < base + (fdi_hi - fdi_lo + 1):
                return fdi_lo + (cls - base)
        return -1

    def _dump_per_class(self, conf, epoch, conf_jaw=None):
        """Выгрузка per-class IoU/precision/recall - показывает, КАКИЕ классы
        тянут глобальный mIoU вниз (например, редкие молочные зубы).

        Если переданы матрицы по челюстям, дополнительно пишется
        per_class_metrics_by_jaw.csv: по верхней и нижней челюсти отдельно.
        Нужен, чтобы увидеть перекос (модель может выигрывать на верхней
        челюсти, теряя на нижней, и в суммарной метрике это не видно).
        """
        path = os.path.join(self.config['save_path'], 'per_class_metrics.csv')
        new_file = not os.path.exists(path)
        conf = np.asarray(conf, dtype=np.float64)
        tp = np.diag(conf)
        gt = conf.sum(1)
        pp = conf.sum(0)
        union = gt + pp - tp
        with open(path, 'a', newline='') as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(['epoch', 'class_idx', 'fdi_code', 'is_deciduous',
                            'gt_points', 'pred_points', 'iou', 'precision', 'recall'])
            for c in range(conf.shape[0]):
                iou = tp[c] / union[c] if union[c] > 0 else 0.0
                prec = tp[c] / pp[c] if pp[c] > 0 else 0.0
                rec = tp[c] / gt[c] if gt[c] > 0 else 0.0
                w.writerow([epoch, c, self._fdi_code(c), int(c >= 33),
                            int(gt[c]), int(pp[c]), round(iou, 6),
                            round(prec, 6), round(rec, 6)])

        if conf_jaw:
            jaw_path = os.path.join(self.config['save_path'], 'per_class_metrics_by_jaw.csv')
            jaw_new = not os.path.exists(jaw_path)
            with open(jaw_path, 'a', newline='') as f:
                w = csv.writer(f)
                if jaw_new:
                    w.writerow(['epoch', 'jaw', 'class_idx', 'fdi_code',
                                'gt_points', 'pred_points', 'iou',
                                'precision', 'recall'])
                for jaw in ('upper', 'lower'):
                    cj = np.asarray(conf_jaw.get(jaw), dtype=np.float64)
                    if cj.size == 0:
                        continue
                    tp_j = np.diag(cj)
                    gt_j = cj.sum(1)
                    pp_j = cj.sum(0)
                    union_j = gt_j + pp_j - tp_j
                    for c in range(cj.shape[0]):
                        if gt_j[c] == 0 and pp_j[c] == 0:
                            continue
                        iou_j = tp_j[c] / union_j[c] if union_j[c] > 0 else 0.0
                        prec_j = tp_j[c] / pp_j[c] if pp_j[c] > 0 else 0.0
                        rec_j = tp_j[c] / gt_j[c] if gt_j[c] > 0 else 0.0
                        w.writerow([epoch, jaw, c, self._fdi_code(c),
                                    int(gt_j[c]), int(pp_j[c]), round(iou_j, 6),
                                    round(prec_j, 6), round(rec_j, 6)])
            print(f"    per-class метрики (по челюстям) -> {os.path.basename(jaw_path)}")

        print(f"    per-class метрики -> {os.path.basename(path)}")

    # ------------------------------------------------------------------ split
    def _build_datasets(self):
        cfg = self.config
        train_augment = not cfg.get('no_augment', False)

        train_dataset = ObjDataset(
            obj_dir=cfg['data_path'],
            json_dir=cfg['gt_path'],
            num_points=cfg['num_points'],
            augment=train_augment,
            binary=cfg['binary'],
            num_classes=cfg['num_classes'],
            deterministic=False,
            class_weight_mode=cfg.get('class_weight_mode', 'legacy'),
            return_offsets=float(cfg.get('instance_loss', 0.0)) > 0.0,
            # Регуляризация шумом (только train; валидация остаётся детерминированной)
            noise_sigma=cfg.get('aug_noise', 0.0),
            point_dropout=cfg.get('aug_dropout', 0.0),
        )

        # --- валидация -------------------------------------------------------
        val_data_path = cfg.get('val_data_path')
        if val_data_path:
            if not cfg.get('val_gt_path'):
                raise SystemExit("❌ Указан --val_data_path, но не указан --val_gt_path")
            # Готовая папка из Split_Data_900.py: разбиение по пациентам.
            val_dataset = ObjDataset(
                obj_dir=val_data_path,
                json_dir=cfg.get('val_gt_path'),
                num_points=cfg['num_points'],
                augment=False,
                binary=cfg['binary'],
                num_classes=cfg['num_classes'],
                deterministic=True,
                seed=cfg.get('seed', 0),
                compute_weights=False,   # веса считаем один раз, на train
            )
            # На всякий случай кладём в val-датасет те же веса, что и в train.
            val_dataset.label_weights = train_dataset.label_weights
            val_indices = list(range(len(val_dataset)))
            train_indices = list(range(len(train_dataset)))
            print(f"✅ Using provided validation folder: {val_data_path} "
                  f"({len(val_dataset)} scans) - split is patient-level")
        else:
            # Ресplit внутри папки train - но ПО ПАЦИЕНТАМ, а не по файлам.
            val_dataset = ObjDataset(
                obj_dir=cfg['data_path'],
                json_dir=cfg['gt_path'],
                num_points=cfg['num_points'],
                augment=False,
                binary=cfg['binary'],
                num_classes=cfg['num_classes'],
                deterministic=True,
                seed=cfg.get('seed', 0),
                compute_weights=False,   # веса считаем один раз, на train
            )
            # На всякий случай кладём в val-датасет те же веса, что и в train.
            val_dataset.label_weights = train_dataset.label_weights
            # test-holdout из train-папки НЕ вырезаем: настоящая тестовая
            # выборка уже лежит отдельной папкой Dataset_900/test.
            train_indices, val_indices = self._patient_level_split(
                train_dataset, cfg['val_split'], 0.0, cfg.get('seed', 0))

        return train_dataset, val_dataset, train_indices, val_indices

    @staticmethod
    def _patient_level_split(dataset, val_split, test_split, seed=0):
        """Разбиение по пациентам: обе челюсти одного case идут в одну выборку.

        ВАЖНО: здесь НЕ выделяется доля под test. Тестовая выборка лежит
        отдельной папкой (Dataset_900/test) и создана Split_Data_900.py на
        уровне пациентов, поэтому вырезать ещё 10 % из train - чистая потеря
        данных: они не попадут ни в train, ни в val, ни куда-либо ещё.
        Вместо этого весь остаток train идёт в обучение.

        (test_split остаётся в сигнатуре для совместимости и используется,
        только если его явно попросили вырезать holdout из train-папки.)
        """
        patients = sorted({patient_key(p) for p in dataset.obj_files})
        rng = np.random.RandomState(seed)
        order = np.arange(len(patients))
        rng.shuffle(order)
        n_val = int(val_split * len(patients))
        val_patients = {patients[i] for i in order[:n_val]}
        rest = order[n_val:]
        if test_split > 0:
            n_test = int(test_split * len(patients))
            train_patients = {patients[i] for i in rest[n_test:]}
            dropped = n_test
        else:
            train_patients = {patients[i] for i in rest}
            dropped = 0

        train_idx = [i for i, p in enumerate(dataset.obj_files) if patient_key(p) in train_patients]
        val_idx = [i for i, p in enumerate(dataset.obj_files) if patient_key(p) in val_patients]
        print(f"✅ Patient-level split: {len(train_patients)} train / {len(val_patients)} val patients "
              f"-> {len(train_idx)} train / {len(val_idx)} val scans")
        if dropped:
            print(f"⚠️  {dropped} пациентов вырезано из train под test-holdout и НЕ используются. "
                  f"Обычно это лишняя потеря: тестовая выборка уже есть отдельной папкой.")
        return train_idx, val_idx

    # ------------------------------------------------------------------ main loop
    def train(self):
        train_dataset, val_dataset, train_indices, val_indices = self._build_datasets()

        train_sampler = SubsetRandomSampler(train_indices)
        val_sampler = SubsetRandomSampler(val_indices)

        train_loader = DataLoader(train_dataset, batch_size=self.config['batch_size'], sampler=train_sampler,
                                  num_workers=self.config['num_workers'], pin_memory=False, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size=self.config['batch_size'], sampler=val_sampler,
                                num_workers=self.config['num_workers'], pin_memory=False, drop_last=True)

        # Каталог запуска: текстовый лог + (по флагу) снимок кода.
        # Раньше в репозитории лежала неиспользуемая utils/creat_loggings.py —
        # теперь она действительно подключена к пайплайну.
        self.run_logger, self.run_log_dir, self.run_ckpt_dir = creat_loggings(
            self.config['save_path'], experiment_name='run',
            clean=False,  # ничего не удаляем: запуск может быть resume-ом
            copy_code=bool(self.config.get('snapshot_code', False)))
        self.run_logger.info('Запуск обучения: save_path=%s, device=%s, epochs=%s',
                             self.config['save_path'], self.device, self.config['epochs'])

        log_file = os.path.join(self.config['save_path'], 'training_log.csv')
        header = ['Epoch', 'Train_Loss', 'Train_Acc', 'Train_mIoU',
                  'Val_Loss', 'Val_Acc', 'Val_mIoU', 'Val_mIoU_EMA',
                  'Val_mIoU_legacy', 'Val_Acc_legacy', 'Train_mIoU_legacy']
        if os.path.exists(log_file):
            # Старый лог (7 колонок) несовместим с новым форматом -> сохраняем
            # его отдельно и начинаем новый, чтобы не портить историю.
            with open(log_file, 'r', newline='') as f:
                first = f.readline().strip()
            if first != ','.join(header):
                backup = os.path.join(self.config['save_path'], 'training_log_legacy.csv')
                i = 1
                while os.path.exists(backup):
                    backup = os.path.join(self.config['save_path'], f'training_log_legacy_{i}.csv')
                    i += 1
                os.replace(log_file, backup)
                print(f"⚠️ Старый формат лога ({first}) -> сохранён как {backup}, создан новый лог")
            else:
                print(f"📊 Continuing existing log file: {log_file}")
        if not os.path.exists(log_file):
            with open(log_file, 'w', newline='') as f:
                csv.writer(f).writerow(header)

        start_epoch = self._initialize_components(train_dataset, load_checkpoint=True)

        print("--- CONTINUING Training ---")
        print(f"Using device: {self.device}")
        # start_epoch - индекс цикла (0-based), т.е. первая обучаемая эпоха
        # имеет 1-based номер start_epoch + 1.
        print(f"Total steps per epoch: {len(train_loader)} | Training epochs: {start_epoch + 1} to {self.config['epochs']}")
        print(f"Total additional epochs: {max(0, self.config['epochs'] - start_epoch)}")
        print(f"Metric: {self.config.get('metric', 'confusion')} | AMP: {self.use_amp}")

        print("\n🔍 Quick validation to verify model state...")
        self.model.eval()
        with torch.no_grad(), autocast(enabled=self.use_amp):
            sample_batch = next(iter(val_loader))
            pos = sample_batch['pos'].to(self.device)
            x = sample_batch['x'].to(self.device)
            sample_output = self.model(pos, x)
            sample_pred = sample_output.argmax(dim=-1)
            sample_acc = (sample_pred == sample_batch['y'].to(self.device)).float().mean().item()
            print(f"Sample validation accuracy: {sample_acc:.4f}")

        if start_epoch >= self.config['epochs']:
            print(f"⚠️  start_epoch={start_epoch} >= epochs={self.config['epochs']} — "
                  f"обучать нечего. Увеличьте --epochs, чтобы продолжить.")
        for epoch in range(start_epoch, self.config['epochs']):
            print(f"\n--- Epoch {epoch + 1}/{self.config['epochs']} ---")

            train_metrics = self.run_epoch(self.model, train_loader, self.criterion, self.optimizer,
                                           is_train=True,
                                           accumulation_steps=self.config['accumulation_steps'])
            print(f"Train | Loss: {train_metrics['loss']:.6f} | Acc: {train_metrics['accuracy']:.4f} "
                  f"| mIoU: {train_metrics['mIoU']:.4f} "
                  f"| mIoU_legacy: {train_metrics['mIoU_legacy']:.4f}")
            if self.use_amp:
                print(f"      AMP | scale={self.scaler.get_scale():.0f} "
                      f"| skipped_steps(overflow)={self.amp_overflows}")

            # Пересчёт BN-статистик на eval-наборе (если включён) и оценка.
            bn_snap = None
            if self.config.get('bn_recalibrate', 0):
                bn_snap = self._bn_snapshot()
                self._bn_recalibrate(val_loader, self.config['bn_recalibrate'])

            val_metrics = self.run_epoch(self.model, val_loader, self.criterion, None, is_train=False,
                                         accumulation_steps=1)

            # Возвращаем train-статистики, чтобы обучение не пострадало.
            if bn_snap is not None:
                self._bn_restore(bn_snap)

            if self.config.get('dump_per_class') and val_metrics.get('confusion') is not None:
                self._dump_per_class(val_metrics['confusion'], epoch + 1,
                                     val_metrics.get('confusion_jaw'))
            print(f"Val   | Loss: {val_metrics['loss']:.6f} | Acc: {val_metrics['accuracy']:.4f} "
                  f"| mIoU: {val_metrics['mIoU']:.4f} "
                  f"| mIoU_legacy: {val_metrics['mIoU_legacy']:.4f} "
                  f"(Acc_legacy: {val_metrics['accuracy_legacy']:.4f})")

            # Сглаживание: одиночная "шумная" эпоха больше не решает судьбу
            # обучения, а плато считается по устойчивому тренду.
            raw = val_metrics['mIoU']
            self.val_ema = raw if self.val_ema is None else \
                self.ema_alpha * raw + (1 - self.ema_alpha) * self.val_ema
            score = self.val_ema

            is_new_best = score > self.best_score
            if is_new_best:
                self.best_score = score
                self.early_stop_counter = 0
            else:
                self.early_stop_counter += 1
            self.best_miou = max(self.best_miou, raw)

            with open(log_file, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    epoch + 1,
                    round(train_metrics['loss'], 6),
                    round(train_metrics['accuracy'], 6),
                    round(train_metrics['mIoU'], 6),
                    round(val_metrics['loss'], 6),
                    round(val_metrics['accuracy'], 6),
                    round(val_metrics['mIoU'], 6),
                    round(self.val_ema, 6),
                    round(val_metrics['mIoU_legacy'], 6),
                    round(val_metrics['accuracy_legacy'], 6),
                    round(train_metrics['mIoU_legacy'], 6),
                ])

            if is_new_best:
                print(f"🚀 New best model (EMA mIoU {self.best_score:.4f}, raw {raw:.4f}). "
                      f"Saving to {self.config['save_path']}")
                best_path = os.path.join(self.config['save_path'], 'checkpoint_best.pth')
                # Страховка: предыдущий best не теряем при перезаписи.
                if os.path.exists(best_path):
                    shutil.copy2(best_path, os.path.join(self.config['save_path'],
                                                          'checkpoint_best_prev.pth'))
                torch.save(self._state(epoch), best_path)

            # Чекпоинт последней эпохи - для честного продолжения обучения.
            torch.save(self._state(epoch), os.path.join(self.config['save_path'], 'checkpoint_last.pth'))

            if self.scheduler is not None:
                self.scheduler.step()
                print(f"    LR -> {self.optimizer.param_groups[0]['lr']:.3e}")

            if (epoch + 1) % 5 == 0:
                backup_path = os.path.join(self.config['save_path'], f'backup_epoch_{epoch + 1}.pth')
                torch.save(self._state(epoch), backup_path)
                print(f"💾 Backup saved: {backup_path}")

            # Лог потребления GPU-памяти (флаг --log_gpu_memory).
            # Раньше utils/gpu_memory_log.py лежал в репозитории мёртвым.
            if self.config.get('log_gpu_memory'):
                try:
                    gpu_memory_log(os.path.join(self.config['save_path'], 'gpu_mem.log'))
                except Exception as exc:  # логирование не должно ронять обучение
                    print(f"⚠️ gpu_memory_log: {exc}")

            if self.early_stop_counter >= self.patience:
                if (epoch + 1) < self.min_epochs:
                    if not self._min_epochs_warned:
                        print(f"⏳ Early stopping отложен: минимум {self.min_epochs} эпох "
                              f"(сейчас {epoch + 1}, EMA не улучшается {self.early_stop_counter} эпох)")
                        self._min_epochs_warned = True
                else:
                    print(f"🛑 Early stopping triggered after {epoch + 1} epochs "
                          f"(EMA mIoU не улучшался {self.patience} эпох подряд)")
                    break

        print(f"\n--- TRAINING COMPLETED ---")
        print(f"Final best validation mIoU (raw): {self.best_miou:.4f}")
        print(f"Final best validation mIoU (EMA): {self.best_score:.4f}")
        print(f"Training completed from epoch {start_epoch + 1} to {self.config['epochs']}")

        # Копируем итоговые чекпоинты в каталог запуска (<save_path>/run/checkpoints),
        # чтобы результат лежал рядом с логом и снимком кода.
        for name in ('checkpoint_best.pth', 'checkpoint_last.pth'):
            src = os.path.join(self.config['save_path'], name)
            if os.path.exists(src):
                try:
                    shutil.copy2(src, os.path.join(self.run_ckpt_dir, name))
                except Exception as exc:
                    print(f"⚠️ не удалось скопировать {name} в run/checkpoints: {exc}")
        if hasattr(self, 'run_logger'):
            self.run_logger.info('Обучение завершено. best(raw)=%.4f best(EMA)=%.4f',
                                 self.best_miou, self.best_score)
            for h in list(self.run_logger.handlers):
                h.close()
                self.run_logger.removeHandler(h)


def get_args():
    """CLI-аргументы. Все пути по умолчанию рассчитаны на монтирование датасета в /app/Dataset_900."""
    parser = argparse.ArgumentParser(
        description='Training HybridPointTransformer for Dental Segmentation (53 FDI classes)')
    # Пути к данным - датасет монтируется отдельно (например, через Hugging Face datasets).
    parser.add_argument('--data_path', type=str,
                        default=os.environ.get('DATA_PATH', './Dataset_900/train/data'),
                        help='Директория с .obj файлами обучающей выборки')
    parser.add_argument('--gt_path', type=str,
                        default=os.environ.get('GT_PATH', './Dataset_900/train/ground-truth'),
                        help='Директория с .json файлами разметки (ground truth)')
    parser.add_argument('--val_data_path', type=str,
                        default=os.environ.get('VAL_DATA_PATH', './Dataset_900/validation/data'),
                        help='Директория с .obj файлами валидации. Пусто -> ресplit внутри data_path')
    parser.add_argument('--val_gt_path', type=str,
                        default=os.environ.get('VAL_GT_PATH', './Dataset_900/validation/ground-truth'),
                        help='Директория с .json файлами валидации')
    parser.add_argument('--save_path', type=str,
                        default=os.environ.get('SAVE_PATH',
                                               './checkpoints/HybridTransformer_Final_6D_600_try5_53/'),
                        help='Куда сохранять чекпоинты и training_log.csv')
    # Гиперпараметры обучения
    parser.add_argument('--epochs', type=int, default=250, help='Кол-во эпох')
    parser.add_argument('--batch_size', type=int, default=1, help='Размер батча (Table 2: 1)')
    parser.add_argument('--num_workers', type=int, default=2, help='worker-ов у DataLoader')
    parser.add_argument('--num_points', type=int, default=65536, help='Точек на образец после сэмплинга')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate (AdamW)')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay (AdamW)')
    parser.add_argument('--accumulation_steps', type=int, default=1, help='Шагов накопления градиента')
    parser.add_argument('--focal_gamma', type=float, default=2.8214, help='Гамма FocalLoss')
    parser.add_argument('--d_model', type=int, default=256, help='Размерность модели трансформера')
    parser.add_argument('--nhead', type=int, default=4, help='Кол-во голов внимания')
    parser.add_argument('--val_split', type=float, default=0.2, help='Доля валидации (только при респите)')
    parser.add_argument('--test_split', type=float, default=0.1, help='Доля теста (только при респите)')
    parser.add_argument('--early_stopping_patience', type=int, default=20, help='Ранний стоп после N эпох без улучшения')
    parser.add_argument('--scheduler', type=str, default='cosine_warm_restarts',
                        choices=['cosine_warm_restarts', 'none'],
                        help='Планировщик LR (в базовых скриптах репо: CosineAnnealingWarmRestarts)')
    parser.add_argument('--scheduler_t0', type=int, default=20, help='Период косинуса для scheduler')
    parser.add_argument('--scheduler_tmult', type=int, default=2, help='Множитель периода при restart')
    parser.add_argument('--scheduler_eta_min', type=float, default=1e-6, help='Минимальный LR')
    parser.add_argument('--dump_per_class', action='store_true',
                        help='Выгружать per-class IoU/precision/recall в per_class_metrics.csv')
    parser.add_argument('--bn_momentum', type=float, default=0.01,
                        help='Momentum running-статистик BatchNorm: 0.1 = окно ~10 батчей (шумно), '
                             '0.01 = окно ~100 батчей (стабильнее)')
    parser.add_argument('--bn_recalibrate', type=int, default=0,
                        help='Пересчитать running-статистики BN на N образцах val-набора перед оценкой '
                             '(0 = выключено). Метки не используются.')
    parser.add_argument('--min_epochs', type=int, default=0,
                        help='Ранний стоп не срабатывает раньше этой эпохи (в базовых скриптах репо MIN_EPOCHS=150)')
    parser.add_argument('--ema_alpha', type=float, default=0.3, help='Коэффициент сглаживания val-метрики (EMA)')
    parser.add_argument('--seed', type=int, default=42, help='Seed для разбиения и детерминированной валидации')
    parser.add_argument('--metric', type=str, default='confusion', choices=['confusion', 'legacy'],
                        help='confusion - устойчивая mIoU за эпоху (по умолчанию); legacy - как раньше')
    parser.add_argument('--gpu_ids', type=str, default='0', help='Видимые GPU (CUDA_VISIBLE_DEVICES)')
    parser.add_argument('--resume_from', type=str, default='auto',
                        choices=['auto', 'last', 'best'],
                        help='Из какого чекпоинта продолжать обучение: auto/last (по умолчанию last - '
                             'это не "выбранный шумом" пик) / best')
    parser.add_argument('--resume_mode', type=str, default='auto',
                        choices=['auto', 'none', 'weights_only'],
                        help='auto - продолжить из checkpoint_last/best; none - с нуля (--fresh_start); '
                             'weights_only - взять только веса, сбросив early stopping')
    parser.add_argument('--fresh_start', action='store_true',
                        help='Игнорировать существующие чекпоинты и обучаться с нуля')
    parser.add_argument('--resume_weights', action='store_true',
                        help='Взять только веса из чекпоинта, сбросив early stopping и счётчики')
    parser.add_argument('--amp', action='store_true',
                        help='Включить смешанную точность (fp16). По умолчанию ВЫКЛЮЧЕНА')
    parser.add_argument('--no_amp', action='store_true',
                        help='Устарело: AMP и так выключена по умолчанию')
    parser.add_argument('--no_augment', action='store_true',
                        help='Отключить аугментации (включая ElasticDistortion). Полезно при отладке.')
    parser.add_argument('--debug_model', action='store_true', help='Отладочный режим модели')
    parser.add_argument('--instance_loss', type=float, default=0.0,
                        help='Вес инстанс-лосса (L1 по офсетам к центроидам зубов). '
                             '0 = выключено. При включении модель получает '
                             'offset-голову (state_dict становится несовместим '
                             'со старыми чекпоинтами).')
    parser.add_argument('--instance_query_loss', type=float, default=0.0,
                        help='Вес инстанс-лосса авторов (Mask2Former-стиль: '
                             'запросы + венгерское сопоставление). 0 = выключено. '
                             'При включении модель получает query-голову '
                             '(state_dict становится несовместим со старыми '
                             'чекпоинтами).')
    parser.add_argument('--num_queries', type=int, default=32,
                        help='Число запросов (instance queries) в query-голове')
    parser.add_argument('--aug_noise', type=float, default=0.0,
                        help='СКО гауссова шума по координатам в нормализованных '
                             'единицах (1.0 = максимальный радиус скана). '
                             'Регуляризация: модель не может выучить точные '
                             'координаты вершин и меньше запоминает сканы. '
                             '0 = выключено (поведение не меняется).')
    parser.add_argument('--aug_dropout', type=float, default=0.0,
                        help='Доля случайно выброшенных вершин (0..1): имитация '
                             'неполного скана. 0 = выключено.')
    parser.add_argument('--class_weight_mode', choices=['legacy', 'present'], default='legacy',
                        help='legacy (по умолчанию, как в оригинале): пустые классы получают '
                             'максимальный вес. present: веса только по классам, встречающимся '
                             'в train. На AdamW разница = постоянный множитель, на обучение '
                             'не влияет (см. _compute_label_weights).')
    parser.add_argument('--log_gpu_memory', action='store_true',
                        help='После каждой эпохи писать статистику GPU-памяти в '
                             '<save_path>/gpu_mem.log (utils/gpu_memory_log.py)')
    parser.add_argument('--snapshot_code', action='store_true',
                        help='Сохранить снимок кода в <save_path>/run/code (utils/creat_loggings.py)')
    parser.add_argument('--print_complexity', action='store_true',
                        help='На старте напечатать число параметров и MACs модели '
                             '(utils/Flops_and_Params.py)')
    return parser.parse_args()


def main():
    args = get_args()

    # Ограничение видимых GPU.
    if args.gpu_ids:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_ids

    resume_mode = 'auto'
    if args.fresh_start:
        resume_mode = 'none'
    elif args.resume_weights:
        resume_mode = 'weights_only'

    use_amp = bool(args.amp) and torch.cuda.is_available()
    if args.amp and not torch.cuda.is_available():
        print("⚠️ --amp requested but CUDA is not available -> AMP disabled")

    config = {
        'data_path': args.data_path,
        'gt_path': args.gt_path,
        'val_data_path': args.val_data_path if os.path.isdir(args.val_data_path or '') else None,
        'val_gt_path': args.val_gt_path,
        'save_path': args.save_path,
        'device': torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
        'use_amp': use_amp,
        'num_classes': 53,
        'binary': False,
        'val_split': args.val_split,
        'test_split': args.test_split,
        'epochs': args.epochs,
        'accumulation_steps': args.accumulation_steps,

        'num_workers': args.num_workers,
        'num_points': args.num_points,
        'lr': args.lr,
        'batch_size': args.batch_size,
        'weight_decay': args.weight_decay,
        'focal_gamma': args.focal_gamma,
        'd_model': args.d_model,
        'nhead': args.nhead,
        'early_stopping_patience': args.early_stopping_patience,
        'min_epochs': args.min_epochs,
        'dump_per_class': args.dump_per_class,
        'bn_momentum': args.bn_momentum,
        'bn_recalibrate': args.bn_recalibrate,
        'scheduler': args.scheduler,
        'scheduler_t0': args.scheduler_t0,
        'scheduler_tmult': args.scheduler_tmult,
        'scheduler_eta_min': args.scheduler_eta_min,
        'ema_alpha': args.ema_alpha,
        'seed': args.seed,
        'metric': args.metric,
        'resume_mode': resume_mode,
        'resume_from': args.resume_from,
        'debug_model': args.debug_model,
        'no_augment': args.no_augment,
        'class_weight_mode': args.class_weight_mode,
        'instance_loss': args.instance_loss,
        'instance_query_loss': args.instance_query_loss,
        'num_queries': args.num_queries,
        'aug_noise': args.aug_noise,
        'aug_dropout': args.aug_dropout,
        'log_gpu_memory': args.log_gpu_memory,
        'snapshot_code': args.snapshot_code,
        'print_complexity': args.print_complexity,
    }

    print("--- CONTINUING Training from Last Checkpoint (53 classes) ---")
    print(f"Using device: {config['device']}")
    print(f"Number of classes: {config['num_classes']}")
    print(f"Data path:   {config['data_path']}")
    print(f"GT path:     {config['gt_path']}")
    print(f"Val path:    {config['val_data_path'] or '(resplit inside data_path, patient-level)'}")
    print(f"Save path:   {config['save_path']}")
    print(f"AMP enabled: {config['use_amp']}")
    print(f"Metric:      {config['metric']}")
    print(f"Resume mode: {config['resume_mode']} (from: {config['resume_from']})")
    print(f"Early stop:  patience={config['early_stopping_patience']}, min_epochs={config['min_epochs']}")
    print(f"LR scheduler: {config['scheduler']}")
    print(f"BatchNorm:   momentum={config['bn_momentum']}, recalibrate={config['bn_recalibrate']}")
    print(f"Per-class:   {'включён' if config['dump_per_class'] else 'выключен'}")
    print(f"Aug noise:   sigma={config['aug_noise']} (координаты, норм. ед.), "
          f"dropout={config['aug_dropout']}")

    trainer = DentalSegmentationTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
