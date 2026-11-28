"""Создание структуры каталога эксперимента и текстового логгера.

История модуля: в оригинальном репозитории авторов функция `creat_loggings`
создавала каталог вида `<experiment_dir>/<experiment_name>` с подкаталогами
`logs/`, `checkpoints/` и снимком кода в `code/`. При этом, если каталог уже
существовал, она БЕЗУСЛОВНО удаляла его целиком (`shutil.rmtree`) — то есть
любой до-обучающий запуск с `resume` уничтожил бы чекпоинты.

Здесь поведение исправлено:
  * `clean=False` (по умолчанию) — существующие файлы НЕ удаляются,
    каталоги создаются с `exist_ok=True`. Это безопасно для дообучения.
  * `clean=True` — старое разрушительное поведение (нужно явно попросить).
  * `copy_code=True` — снимок кода в `<file_dir>/code`; рекурсия копирования
    в себя исключена (в оригинале `copytree('.')` упал бы, если
    `experiment_dir` лежит внутри текущего каталога).

Модуль подключён к `Train_Hybrid.py`: каталог `<save_path>/run/` создаётся
при старте обучения, туда пишется текстовый лог, а по окончании обучения
финальные чекпоинты копируются в `run/checkpoints/`.
"""

import logging
import os
import shutil


def _copy_code_snapshot(source_dir, dest_dir):
    """Копирует снимок кода в dest_dir, не заходя в сам dest_dir.

    Исключаются также кэши Python и каталог .git — они не нужны для
    воспроизводимости эксперимента и только раздувают архив.
    """
    if os.path.abspath(dest_dir).startswith(os.path.abspath(source_dir) + os.sep):
        # destination внутри source — исключаем его по имени,
        # иначе copytree ушёл бы в бесконечную рекурсию.
        rel = os.path.relpath(dest_dir, source_dir)
        parts = [p for p in rel.split(os.sep) if p not in ('.', '..')]
        ignore_names = set(parts)
    else:
        ignore_names = set()

    ignore_names.update({'experiments', 'experiments_cv', 'dataset', '__pycache__',
                         '.git', 'checkpoints', 'runs'})

    if os.path.exists(dest_dir):
        shutil.rmtree(dest_dir)
    shutil.copytree(source_dir, dest_dir,
                    ignore=shutil.ignore_patterns(*sorted(ignore_names)),
                    dirs_exist_ok=False)
    return dest_dir


def creat_loggings(experiment_dir='./experiment/3DTeethSeg/',
                   experiment_name='THISNet',
                   clean=False,
                   copy_code=True,
                   log_name='log.txt',
                   logger_name='toothseg'):
    """Создаёт структуру каталога эксперимента и возвращает (logger, log_dir, checkpoints_dir).

    Parameters:
    - experiment_dir: корневой каталог (например `<save_path>`).
    - experiment_name: имя подкаталога эксперимента ('' — использовать сам experiment_dir).
    - clean: True — удалить существующий каталог эксперимента (старое поведение).
    - copy_code: True — сохранить снимок кода в `<file_dir>/code`.
    - log_name: имя файла лога в log_dir.
    - logger_name: имя logging-логгера (чтобы не плодить дубликаты хендлеров).
    """
    os.makedirs(experiment_dir, exist_ok=True)

    file_dir = os.path.join(experiment_dir, experiment_name) if experiment_name else experiment_dir
    if clean and os.path.exists(file_dir):
        shutil.rmtree(file_dir)
    os.makedirs(file_dir, exist_ok=True)

    log_dir = os.path.join(file_dir, 'logs')
    checkpoints = os.path.join(file_dir, 'checkpoints')
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(checkpoints, exist_ok=True)

    if copy_code:
        _copy_code_snapshot('.', os.path.join(file_dir, 'code'))

    formatter = logging.Formatter('%(asctime)s - %(name)s - %(message)s')
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    # Не копим одинаковые хендлеры при повторных вызовах (resume-циклы).
    for h in list(logger.handlers):
        logger.removeHandler(h)
    file_handler = logging.FileHandler(os.path.join(log_dir, log_name), encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.propagate = False

    return logger, log_dir, checkpoints
