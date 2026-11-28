#!/usr/bin/env python3
"""
diagnose_labels.py - проверка САМОЙ РАЗМЕТКИ набора 3DTeethSeg'22.

Зачем этот скрипт
-----------------
Мы доказали по per_class_metrics.csv (эпоха 62):
  * 65% точек зубов в validation уходит НЕ в свой класс;
  * 57% из них -> в "background", 43% -> в соседний зуб;
  * средний recall по зубам 0.31 при precision 0.56;
  * все 20 молочных классов (FDI 51-85) в validation имеют НОЛЬ точек.

Из этого следует, что модель плохо различает "поверхность зуба" и "фон", а
также соседние зубы. Есть две принципиально разные причины:

  (A) ПЛОХАЯ РАЗМЕТКА (supervision): порядок вершин в .obj не совпадает с
      порядком меток в .json. Тогда цели "размазаны" по геометрии, и НИКАКОЕ
      обучение не даст резких границ зубов. Модель выучивает только крупные
      формы (что как раз и видно: IoU фона 0.67, у зубов 0.17-0.45).

  (B) ПЛОХОЕ РАЗРЕШЕНИЕ / нехватка данных по редким классам: разметка в
      порядке, но модель не может выделить границы (третьи моляры: IoU~0).

Этот скрипт различает (A) и (B) без обучения - только чтение файлов.

Что он проверяет
----------------
1. count-mismatch: len(вершины .obj) vs len(метки .json). В коде датасета
   стоит min_len = min(features, labels) - МИМОМОЛЧАЩИЙ обрез. Если длины
   не равны, разметка уже частично потеряна.
2. kNN-purity: для каждой точки доля k ближайших соседей с той же меткой.
   При корректной разметке чистота очень высокая (>0.9 у поверхности зуба);
   при "размазанной" разметке она падает до уровня базовой частоты (~0.02-0.1).
3. Компактность классов: разброс точек одного класса относительно размера
   меша. Размазанная разметка -> класс равномерно размазан по всему мешу.
4. Цветовой тест: средний цвет вершин каждого класса. Если метки "съехали",
   средние цвета всех классов совпадают (разброс ~0).
5. Распределение классов (в т.ч. молочные FDI 51-85) по каждому сплиту.
   Это отвечает на вопрос "достижима ли вообще метрика 89.51% из статьи".

Запуск (внутри контейнера HF, CPU, минуты):
    python diagnose_labels.py --root /app/Dataset_900 --splits train validation test \
        --max-cases 20 --knn 10
    python diagnose_labels.py --root /app/Dataset_900 --splits train --max-cases 60 \
        --out per_class_distribution.csv

Зависимости: только numpy (torch НЕ нужен).
"""

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

from utils.complete_check import check_dataset_completeness, format_completeness_report

FDI_CODES = ([0] + list(range(11, 19)) + list(range(21, 29)) + list(range(31, 39))
             + list(range(41, 49)) + list(range(51, 56)) + list(range(61, 66))
             + list(range(71, 76)) + list(range(81, 86)))
DECIDUOUS = set(range(51, 56)) | set(range(61, 66)) | set(range(71, 76)) | set(range(81, 86))
# Полный набор валидных FDI-кодов (ровно те, что покрывает _remap_labels):
# 0 + 11-18 + 21-28 + 31-38 + 41-48 + 51-55 + 61-65 + 71-75 + 81-85 = 53 кода.

# Эталон из статьи Teeth3DS+ (arXiv 2210.06094), таблица "Technical Validation":
# сколько СКАНОВ содержат каждый постоянный зуб, на 900 пациентов (по челюстям).
# Если копия датасета полная и не модифицированная, сумма по сплитам train+validation+test
# должна совпасть с этими числами ДО +/- нескольких процентов (расхождение = потерянные
# или лишние сканы). Строк для молочных зубов (51-85) в таблице НЕТ - значит в официальной
# разметке молочных зубов нет вообще, они идут как "gingiva"(0).
OFFICIAL_SCANS_WITH_TOOTH = {
    'upper': {11: 899, 12: 888, 13: 834, 14: 879, 15: 881, 16: 890, 17: 622, 18: 42,
              21: 899, 22: 897, 23: 844, 24: 889, 25: 870, 26: 890, 27: 638, 28: 36},
    'lower': {31: 897, 32: 900, 33: 883, 34: 881, 35: 878, 36: 882, 37: 682, 38: 47,
              41: 898, 42: 898, 43: 886, 44: 891, 45: 870, 46: 889, 47: 681, 48: 46},
}

FDI_SET = (set([0]) | set(range(11, 19)) | set(range(21, 29)) | set(range(31, 39))
           | set(range(41, 49)) | set(range(51, 56)) | set(range(61, 66))
           | set(range(71, 76)) | set(range(81, 86)))


def read_obj(path):
    """Вершины и цвета из .obj. Возвращает (xyz, colors, n_floats_per_vertex).

    Разбор векторизован (numpy), а не построчный на Python: файлы .obj в
    3DTeethSeg'22 крупные (десятки тысяч вершин на скан), и при разборе
    десятков кейсов построчный вариант занимает минуты.
    """
    buf = []
    with open(path, 'r', errors='ignore') as f:
        for line in f:
            if line.startswith('v '):
                buf.append(line[2:])
    if not buf:
        return np.zeros((0, 3)), np.zeros((0, 3)), 0
    vals = np.array(' '.join(buf).split(), dtype=np.float64)
    width = vals.size // len(buf)
    if width < 3:
        return np.zeros((0, 3)), np.zeros((0, 3)), width
    arr = vals.reshape(len(buf), width)
    xyz = arr[:, :3]
    colors = arr[:, 3:6] if width >= 6 else np.zeros((len(arr), 3))
    return xyz, colors, width


def read_labels(path):
    with open(path, 'r') as f:
        data = json.load(f)
    return np.asarray(data['labels'], dtype=np.int64)


def knn_purity(xyz, labels, k=10, max_points=4000, seed=0):
    """Доля k ближайших соседей с той же меткой (усреднённая по точкам)."""
    n = len(labels)
    if n < k + 2:
        return float('nan')
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=min(max_points, n), replace=False)
    p = xyz[idx]
    l = labels[idx]
    same = 0
    total = 0
    step = 512
    for s in range(0, len(p), step):
        chunk = p[s:s + step]
        d = ((chunk[:, None, :] - p[None, :, :]) ** 2).sum(-1)
        nn = np.argpartition(d, k + 1, axis=1)[:, 1:k + 1]
        same += int((l[nn] == l[s:s + step, None]).sum())
        total += nn.size
    return same / max(total, 1)


def class_stats(xyz, labels):
    """Компактность и цвет для каждого класса."""
    out = {}
    scale = float(np.max(np.sqrt((xyz - xyz.mean(0)) ** 2).sum(1))) if len(xyz) else 1.0
    for c in np.unique(labels):
        m = labels == c
        if m.sum() == 0:
            continue
        pts = xyz[m]
        ctr = pts.mean(0)
        spread = float(np.sqrt(((pts - ctr) ** 2).sum(1)).mean()) / (scale + 1e-9)
        out[int(c)] = dict(n=int(m.sum()), spread=spread)
    return out


def color_stats(xyz, colors, labels):
    """Разброс средних цветов по классам: если метки разъехались - он ~0."""
    if len(colors) != len(labels) or colors.shape[1] < 3:
        return None
    means = []
    for c in np.unique(labels):
        m = labels == c
        if m.sum() < 50:
            continue
        means.append(colors[m].mean(0))
    if len(means) < 2:
        return None
    means = np.asarray(means)
    gmean = colors.mean(0)
    return float(np.sqrt(((means - gmean) ** 2).sum(1)).mean())


def find_cases(obj_root):
    """Список .obj в папке: (путь, относительный путь), отсортированный."""
    cases = []
    for root, _, files in os.walk(obj_root):
        for f in files:
            if f.endswith('.obj'):
                rel = os.path.relpath(os.path.join(root, f), obj_root)
                cases.append((os.path.join(root, f), rel))
    cases.sort(key=lambda t: t[1])
    return cases


def case_key(rel):
    """Ключ кейса: путь без '_lower'/'_upper' в имени файла.

    Нужно, чтобы выборка кейсов не натыкалась только на одну челюсть:
    при равномерном шаге по отсортированному списку файлов '_lower.obj'
    всегда идёт раньше '_upper.obj', и в выборку попадали только нижние.
    """
    d, name = os.path.split(rel)
    stem, ext = os.path.splitext(name)
    for suf in ('_lower', '_upper', '-lower', '-upper', '_Lower', '_Upper'):
        if stem.endswith(suf):
            stem = stem[: -len(suf)]
            break
    return os.path.join(d, stem)


def sample_by_case(cases, n_cases):
    """Выбирает n_cases кейсов (равномерно по отсортированному списку),
    возвращая ВСЕ файлы выбранных кейсов (то есть обе челюсти)."""
    if not n_cases or n_cases <= 0 or n_cases >= len(cases):
        return cases
    groups = defaultdict(list)
    for obj_path, rel in cases:
        groups[case_key(rel)].append((obj_path, rel))
    keys = sorted(groups.keys())
    step = len(keys) / float(n_cases)
    picked = [keys[int(i * step)] for i in range(n_cases)]
    picked = sorted(set(picked))
    out = []
    for k in picked:
        out.extend(sorted(groups[k], key=lambda t: t[1]))
    return out


def run_classes_only(gt_dir, split, args):
    """Быстрый проход по ВСЕМ .json сплита: распределение классов и число
    сканов с молочными зубами. .obj не читаются вовсе - это в разы быстрее."""
    json_files = []
    for root, _, files in os.walk(gt_dir):
        for f in files:
            if f.endswith('.json'):
                json_files.append(os.path.join(root, f))
    json_files.sort()
    counts = defaultdict(float)
    unknown_counts = defaultdict(float)
    n_unknown_scans = 0
    n_dec_scans = 0
    scans_with = defaultdict(lambda: defaultdict(int))   # jaw -> FDI -> сканов с меткой
    vertex_counts = []
    bg_fracs = []
    n_dec_points = 0
    n_ok = 0
    per_jaw = defaultdict(lambda: {'scans': 0, 'dec_scans': 0, 'bg': 0.0, 'pts': 0.0})
    for jf in json_files:
        try:
            labels = read_labels(jf)
        except Exception as e:
            print(f"  ⚠ {os.path.basename(jf)}: {e}")
            continue
        n_ok += 1
        ids, cnts = np.unique(labels, return_counts=True)
        for i, c in zip(ids, cnts):
            counts[int(i)] += int(c)
            if int(i) not in FDI_SET:
                unknown_counts[int(i)] += int(c)
        if any(int(i) not in FDI_SET for i in ids):
            n_unknown_scans += 1
        jaw = 'lower' if 'lower' in os.path.basename(jf).lower() else (
            'upper' if 'upper' in os.path.basename(jf).lower() else '?')
        vertex_counts.append(int(labels.size))
        bg_fracs.append(float((labels == 0).mean()))
        for lb in np.unique(labels):
            if int(lb) != 0:
                scans_with[jaw][int(lb)] += 1
        dec = np.isin(labels, list(DECIDUOUS))
        per_jaw[jaw]['scans'] += 1
        per_jaw[jaw]['pts'] += labels.size
        per_jaw[jaw]['bg'] += float((labels == 0).sum())
        if dec.any():
            n_dec_scans += 1
            n_dec_points += int(dec.sum())
            per_jaw[jaw]['dec_scans'] += 1
    total = sum(counts.values())
    print(f"\n=== {split}: файлов .json = {len(json_files)}, прочитано = {n_ok}, "
          f"точек = {int(total):,}")
    print(f"  сканов с молочными зубами (FDI 51-85): {n_dec_scans} из {n_ok} "
          f"({100.0 * n_dec_scans / max(n_ok, 1):.2f}%), точек молочных: "
          f"{int(n_dec_points):,} ({100.0 * n_dec_points / max(total, 1):.3f}%)")
    print(f"  НЕИЗВЕСТНЫХ FDI-кодов (нет в таблице ремаппинга -> метка -1): "
          f"{int(sum(unknown_counts.values())):,} точек в {n_unknown_scans} сканах"
          + (f" -> {dict(unknown_counts)}" if unknown_counts else ""))
    if n_unknown_scans:
        print("  ⚠️ Такие сканы ВЫПАДАЮТ из обучения: метка -1 не проходит через "
              "cross_entropy, а широкий except в __getitem__ молча подставляет "
              "следующий образец.")
    present = sorted(counts.keys())
    print(f"  классов с ненулевым GT: {len(present)} из 53")
    dec_present = [c for c in present if c in DECIDUOUS]
    print(f"  молочных классов с ненулевым GT: {len(dec_present)} из 20 "
          f"({dec_present if dec_present else 'нет'})")
    for jaw in sorted(per_jaw):
        j = per_jaw[jaw]
        print(f"      {jaw:5s}: сканов {j['scans']:5d}, из них с молочными "
              f"{j['dec_scans']:4d}, доля фона {100 * j['bg'] / max(j['pts'], 1):.1f}%")
    if vertex_counts:
        vc = np.asarray(vertex_counts)
        print(f"  вершин на скан: min {int(vc.min())} медиана {int(np.median(vc))} "
              f"max {int(vc.max())}; сканов с вершин < 65536: "
              f"{int((vc < 65536).sum())} (для них точки выбираются С ЗАМЕНОЙ -> "
              f"дубликаты точек во входе сети)")
    if bg_fracs:
        bf = np.asarray(bg_fracs)
        print(f"  доля фона в скане: средняя {bf.mean():.3f}, медиана "
              f"{np.median(bf):.3f}, мин {bf.min():.3f}, макс {bf.max():.3f}")
    return counts, scans_with


def main():
    ap = argparse.ArgumentParser(description='Диагностика разметки 3DTeethSeg\'22')
    ap.add_argument('--root', default='/app/Dataset_900',
                    help='корень с папками train/validation/test')
    ap.add_argument('--splits', nargs='+', default=['train', 'validation', 'test'])
    ap.add_argument('--max-cases', type=int, default=20,
                    help='сколько случаев разбирать на сплит (0 = все)')
    ap.add_argument('--knn', type=int, default=10)
    ap.add_argument('--out', default='', help='CSV с распределением классов')
    ap.add_argument('--classes_only', action='store_true',
                    help='быстрый режим: читать ТОЛЬКО .json (без .obj) по всем '
                         'сканам сплита и посчитать распределение классов. '
                         'Отвечает на вопрос "есть ли молочные зубы в датасете" '
                         'на всей выборке, а не на 15 кейсах.')
    args = ap.parse_args()

    gt_counts = defaultdict(float)   # FDI -> точек (сумма по сплитам)
    scans_with_total = defaultdict(lambda: defaultdict(int))  # jaw -> FDI -> сканов (по всем сплитам)

    for split in args.splits:
        # Счётчики по челюстям ОБНУЛЯЮТСЯ на каждом сплите: иначе блок
        # "по челюстям" суммировал предыдущие сплиты (накопление).
        jaw_bg_frac = defaultdict(list)   # jaw -> доля фона в кейсе
        jaw_counts = defaultdict(lambda: defaultdict(float))  # jaw -> FDI -> точек
        obj_dir = os.path.join(args.root, split, 'data')
        gt_dir = os.path.join(args.root, split, 'ground-truth')
        if not os.path.isdir(obj_dir) and not (args.classes_only and os.path.isdir(gt_dir)):
            print(f"\n=== {split}: папка {obj_dir} не найдена, пропускаю")
            continue

        # Комплектность датасета: каждому .obj есть .json, число вершин
        # совпадает с числом меток, все FDI-коды известны.
        # (Раньше эта проверка жила в неиспользуемом utils/complete_check.py
        #  в виде скрипта с .ply и жёстко зашитыми путями.)
        report = check_dataset_completeness(obj_dir, gt_dir,
                                            check_geometry=not args.classes_only)
        print("\n" + format_completeness_report(report, split=split))

        if args.classes_only:
            counts, sw = run_classes_only(gt_dir, split, args)
            for c, v in counts.items():
                gt_counts[c] += v
            for jaw, codes in sw.items():
                for code, n in codes.items():
                    scans_with_total[jaw][code] += n
            continue

        all_cases = find_cases(obj_dir)
        cases = sample_by_case(all_cases, args.max_cases)
        print(f"\n=== {split}: всего .obj = {len(all_cases)}, "
              f"кейсов {len(set(case_key(r) for _, r in all_cases))}, разбираю {len(cases)} .obj")

        mismatch, purities, spreads, color_spreads = [], [], [], []
        width_counter = defaultdict(int)
        split_counts = defaultdict(float)
        n_align_ok = 0

        for obj_path, rel in cases:
            json_path = os.path.join(gt_dir, os.path.splitext(rel)[0] + '.json')
            if not os.path.exists(json_path):
                print(f"  ⚠ нет GT: {rel}")
                continue
            xyz, colors, width = read_obj(obj_path)
            width_counter[width] += 1
            labels = read_labels(json_path)
            n_v, n_l = len(xyz), len(labels)
            if n_v != n_l:
                mismatch.append((rel, n_v, n_l))

            m = min(n_v, n_l)
            xyz_s, lab_s = xyz[:m], labels[:m]
            valid = (lab_s >= 0) & (lab_s <= 85)
            lab_s = lab_s[valid]
            xyz_s = xyz_s[valid]

            # распределение классов по сырым FDI-кодам
            ids, cnts = np.unique(lab_s, return_counts=True)
            jaw = 'lower' if 'lower' in os.path.basename(obj_path).lower() else (
                'upper' if 'upper' in os.path.basename(obj_path).lower() else '?')
            for i, c in zip(ids, cnts):
                split_counts[int(i)] += int(c)
                gt_counts[int(i)] += int(c)
                jaw_counts[jaw][int(i)] += int(c)
            if len(lab_s):
                jaw_bg_frac[jaw].append(float((lab_s == 0).mean()))

            pur = knn_purity(xyz_s, lab_s, k=args.knn)
            if pur == pur:
                purities.append(pur)
                if pur > 0.5:
                    n_align_ok += 1
            st = class_stats(xyz_s, lab_s)
            if st:
                spreads.append(float(np.mean([v['spread'] for v in st.values()])))
            cs = color_stats(xyz_s, colors[:m][valid] if len(colors) >= m else None, lab_s)
            if cs is not None:
                color_spreads.append(cs)

        print(f"  число значений на вершину в .obj: {dict(width_counter)}")
        print(f"  count-mismatch (len .obj != len .json): {len(mismatch)}/{len(cases)}")
        for rel, nv, nl in mismatch[:5]:
            print(f"      {rel}: obj={nv} json={nl}")
        if purities:
            p = np.asarray(purities)
            print(f"  kNN-purity (k={args.knn}): mean={p.mean():.4f} median={np.median(p):.4f} "
                  f"min={p.min():.4f} max={p.max():.4f}")
            print(f"      кейсов с чистотой >0.5: {n_align_ok}/{len(purities)}")
            print("      >0.5 = метки согласуются с геометрией (разметка ОК);")
            print("      ~0.05 = метки случайны относительно геометрии (разметка СЛОМАНА)")
        if spreads:
            print(f"  компактность классов (средний разброс / радиус меша): {np.mean(spreads):.4f}")
        if color_spreads:
            print(f"  разброс средних цветов по классам: {np.mean(color_spreads):.5f} "
                  f"(≈0 => метки не соответствуют вершинам)")
        dec_pts = sum(v for k, v in split_counts.items() if k in DECIDUOUS)
        tot = sum(split_counts.values())
        print(f"  точек всего: {int(tot):,} | молочных (FDI 51-85): {int(dec_pts):,} "
              f"({100 * dec_pts / max(tot, 1):.3f}%)")
        present = sorted(split_counts.keys())
        print(f"  классов с ненулевым GT: {len(present)} из 53 "
              f"(отсутствуют: {sorted(set(FDI_CODES) - set(present))})")

        if jaw_bg_frac:
            print("  по челюстям:")
            for jaw in sorted(jaw_bg_frac):
                fr = np.asarray(jaw_bg_frac[jaw])
                jc = jaw_counts[jaw]
                tot_j = sum(jc.values()) or 1
                n_teeth = len([k for k, v in jc.items() if k != 0 and v > 0])
                print(f"      {jaw:5s}: кейсов {len(fr):3d}, доля фона {fr.mean():.3f} "
                      f"(мин {fr.min():.3f}, макс {fr.max():.3f}), "
                      f"зубов с GT {n_teeth}, доля фона в точках {100 * jc.get(0, 0) / tot_j:.1f}%")

    if scans_with_total:
        print("\n=== СВЕРКА С ЭТАЛОНОМ (Teeth3DS+ arXiv 2210.06094, 900 пациентов) ===")
        for jaw in sorted(scans_with_total):
            exp = OFFICIAL_SCANS_WITH_TOOTH.get(jaw, {})
            got = scans_with_total[jaw]
            if not exp:
                continue
            ref_n = sum(exp.values())
            n = sum(got.values())
            print(f"  {jaw}: сканов с размеченным зубом {n} / эталон ~{ref_n} "
                  f"(масштаб {n / ref_n:.3f})")
            bad = []
            for code in sorted(exp):
                g, e = got.get(code, 0), exp[code]
                ok = abs(g - e) <= max(5, 0.05 * e)
                if not ok:
                    bad.append(f"FDI {code}: {g} против {e}")
            if bad:
                print("    расхождения: " + "; ".join(bad))
            else:
                print("    все 16 постоянных зубов совпадают с эталоном (±5%)")
        print("  Молочных зубов (51-85) в эталоне НЕТ - их отсутствие в разметке норма.")

    print("\n=== СВОДКА: точки по FDI-кодам (все разобранные сплиты) ===")
    for c in FDI_CODES:
        v = gt_counts.get(c, 0)
        mark = ' (молочный)' if c in DECIDUOUS else ''
        if v == 0:
            print(f"  FDI {c:2d}: 0{mark}")
    if args.out:
        with open(args.out, 'w', newline='') as f:
            f.write('fdi_code,is_deciduous,gt_points\n')
            for c in FDI_CODES:
                f.write(f"{c},{1 if c in DECIDUOUS else 0},{int(gt_counts.get(c, 0))}\n")
        print(f"\nCSV -> {args.out}")

    print("\nГотово.")


if __name__ == '__main__':
    sys.exit(main())
