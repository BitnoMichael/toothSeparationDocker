"""Инспектор одного сэмпла датасета 3DTeethSeg'22.

Что было в оригинале
--------------------
`ExploreSample.py` у авторов был «скриптом-заготовкой»: он брал один .json
разметки (путь через переменную окружения SAMPLE_JSON), печатал набор
меток и НИЧЕГО больше не делал. Хуже того, он использовал СВОЙ ремаппинг
FDI-кодов (11-27 -> 1-17, 31-47 -> 18-34), который НЕ совпадает с
ремаппингом основного пайплайна (53 класса, см.
dataloader/PreprocessingPaper.remap_labels_fdi). Смешивать эти две схемы
нельзя: индексы классов указывают на разные зубы.

Что здесь
---------
Полноценный инспектор:
  * число вершин, bbox, диапазон цветов;
  * распределение FDI-кодов (точки) и их доля;
  * перевод в схему 53 классов пайплайна + печать таблицы
    "FDI-код -> класс 53 -> число точек";
  * инстансы (поле 'instances' в разметке), если они есть;
  * сравнение со «старой» 35-классовой схемой авторов (чтобы видеть, где
    именно они расходятся);
  * необязательный PNG с раскраской по меткам (--plot).

Запуск:

    python ExploreSample.py --json Dataset_900/test/ground-truth/013NUWYR/013NUWYR_lower.json \
        --obj Dataset_900/test/data/013NUWYR/013NUWYR_lower.obj --plot out.png
"""

import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np

from dataloader.PreprocessingPaper import (PAPER_NUM_POINTS, read_obj_features,
                                          remap_labels_fdi)

# «Старая» схема авторов (35 классов), как в оригинальном ExploreSample.py.
LEGACY_UPPER = (11, 27)
LEGACY_LOWER = (31, 47)


def legacy_remap(labels):
    """Ремаппинг авторов: верхние 11-27 -> 1-17, нижние 31-47 -> 18-34."""
    out = np.where(labels == 0, 0, labels)
    out = np.where((out >= LEGACY_UPPER[0]) & (out <= LEGACY_UPPER[1]), out - 10, out)
    out = np.where((out >= LEGACY_LOWER[0]) & (out <= LEGACY_LOWER[1]), out - 13, out)
    return out


def fdi_to_class53(code):
    """FDI-код -> класс схемы 53 (или -1, если кода нет в таблице).

    Та же таблица, что в dataloader.PreprocessingPaper.remap_labels_fdi, но
    без clip: неизвестные коды не схлопываются в 0, а остаются -1, чтобы
    их было видно в отчёте.
    """
    code = int(code)
    if code == 0:
        return 0
    if 11 <= code <= 18:
        return code - 10
    if 21 <= code <= 28:
        return code - 20 + 8
    if 31 <= code <= 38:
        return code - 30 + 16
    if 41 <= code <= 48:
        return code - 40 + 24
    if 51 <= code <= 55:
        return code - 50 + 32
    if 61 <= code <= 65:
        return code - 60 + 37
    if 71 <= code <= 75:
        return code - 70 + 42
    if 81 <= code <= 85:
        return code - 80 + 47
    return -1


def describe_json(json_path):
    """Читает разметку и печатает сводку."""
    with open(json_path, 'r') as f:
        data = json.load(f)

    labels = np.asarray(data['labels'], dtype=np.int64)
    print(f"Файл: {json_path}")
    print(f"Ключи в json: {sorted(data.keys())}")
    print(f"Вершин в разметке: {labels.size}")

    counts = Counter(labels.tolist())
    print(f"\nУникальных FDI-кодов: {len(counts)}")
    total = max(labels.size, 1)
    print(f"{'FDI':>6}{'точек':>12}{'доля':>10}   класс 53")
    mapped = remap_labels_fdi(labels.copy(), num_classes=53)
    for code, n in sorted(counts.items()):
        cls = fdi_to_class53(code)
        name = 'фон' if code == 0 else (f'класс {cls}' if cls >= 0 else 'НЕИЗВЕСТНЫЙ -> -1')
        print(f"{code:>6}{n:>12,}{n / total * 100:>9.2f}%   {name}")

    teeth = {c: n for c, n in counts.items() if c != 0}
    print(f"\nЗубов в скане (FDI-кодов > 0): {len(teeth)} -> {sorted(teeth)}")
    print(f"Доля фона: {counts.get(0, 0) / total * 100:.2f}%")

    if 'instances' in data:
        inst = np.asarray(data['instances'], dtype=np.int64)
        uniq = np.unique(inst)
        print(f"\nИнстансы: поле есть, {inst.size} значений, "
              f"{uniq.size} уникальных (мин {uniq.min()}, макс {uniq.max()})")
        # Сколько инстансов на каждый FDI-класс (проверка 1 зуб = 1 инстанс).
        per_class = defaultdict(set)
        for i, c in enumerate(np.asarray(data['labels'], dtype=np.int64)):
            per_class[int(c)].add(int(inst[i]))
        multi = {c: len(v) for c, v in per_class.items() if c != 0 and len(v) > 1}
        if multi:
            print(f"⚠️ Классы с несколькими инстансами на зуб: {multi}")
        else:
            print("✅ Каждому FDI-классу соответствует ровно один инстанс")
    else:
        print("\nИнстансы: поля 'instances' в разметке нет")

    # Сравнение со схемой авторов.
    legacy = legacy_remap(labels.copy())
    diff = int((legacy != mapped).sum())
    print(f"\nСравнение схем ремаппинга: legacy(35) и пайплайн(53) расходятся "
          f"на {diff} из {labels.size} точек "
          f"({diff / total * 100:.1f}%). В пайплайне используется схема 53 классов.")

    return labels


def describe_obj(obj_path, labels):
    """Сводит геометрию .obj с разметкой."""
    features = read_obj_features(obj_path)
    xyz = features[:, :3]
    rgb = features[:, 3:]
    print(f"\nФайл: {obj_path}")
    print(f"Вершин в .obj: {features.shape[0]}")
    print(f"bbox xyz: min {np.round(xyz.min(0), 3)} max {np.round(xyz.max(0), 3)}")
    print(f"диагональ bbox: {np.linalg.norm(xyz.max(0) - xyz.min(0)):.3f}")
    print(f"цвета: min {rgb.min():.3f} max {rgb.max():.3f} "
          f"уникальных значений {np.unique(rgb).size}")
    if labels is not None and features.shape[0] != labels.size:
        print(f"⚠️ Число вершин .obj ({features.shape[0]}) != число меток ({labels.size})")
    else:
        print("✅ Число вершин .obj совпадает с числом меток")
    return features


def plot_sample(features, labels, out_path):
    """Сохраняет 3D-раскраску по меткам."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"⚠️ matplotlib недоступен ({exc}) — график не сохранён")
        return False

    xyz = features[:, :3]
    step = max(1, xyz.shape[0] // 20000)
    xyz_s = xyz[::step]
    lab_s = labels[::step]

    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')
    sc = ax.scatter(xyz_s[:, 0], xyz_s[:, 1], xyz_s[:, 2],
                    c=lab_s, cmap='tab20', s=1.5)
    ax.set_title('3DTeethSeg\'22: метки зубов')
    fig.colorbar(sc, ax=ax, shrink=0.6, label='FDI-код')
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"График сохранён: {out_path}")
    return True


def main():
    p = argparse.ArgumentParser(description='Инспектор одного сэмпла 3DTeethSeg\'22')
    p.add_argument('--json', default=os.environ.get(
        'SAMPLE_JSON', './Dataset_900/train/ground-truth/013NUWYR/013NUWYR_lower.json'),
        help='путь к .json разметке')
    p.add_argument('--obj', default=os.environ.get(
        'SAMPLE_OBJ', './Dataset_900/train/data/013NUWYR/013NUWYR_lower.obj'),
        help='путь к .obj (необязательно)')
    p.add_argument('--plot', default='', help='сохранить PNG с раскраской по меткам')
    p.add_argument('--num_points', type=int, default=PAPER_NUM_POINTS,
                   help='точек после сэмплирования пайплайном (для справки)')
    args = p.parse_args()

    if not os.path.exists(args.json):
        print(f"❌ Файл разметки не найден: {args.json}")
        print("   Укажите --json / --obj или задайте SAMPLE_JSON / SAMPLE_OBJ.")
        return

    labels = describe_json(args.json)

    features = None
    if args.obj and os.path.exists(args.obj):
        features = describe_obj(args.obj, labels)
    elif args.obj:
        print(f"\n⚠️ .obj не найден: {args.obj} — геометрия не проверена")

    if args.plot:
        if features is None:
            print("⚠️ Для графика нужен .obj")
        else:
            plot_sample(features, labels, args.plot)

    print(f"\n(Пайплайн сэмплирует {args.num_points} точек из "
          f"{features.shape[0] if features is not None else '?'} вершин.)")


if __name__ == '__main__':
    main()
