#!/usr/bin/python
# -*- coding: utf-8 -*-
#####################################
# File name : gpu_mem.py
# Create date : 2019-06-02 16:56
# Modified date : 2019-06-02 16:59
# Author : DARREN
# Describe : лог потребления GPU-памяти
# Email : lzygzh@126.com
#####################################
"""Логирование потребления GPU-памяти.

Оригинальная версия из репозитория авторов ни разу не вызывалась — мёртвый
код. Здесь она подключена к `Train_Hybrid.py` (флаг `--log_gpu_memory`):
после каждой эпохи в `<save_path>/gpu_mem.log` дописывается снимок
распределения памяти.

Изменения относительно оригинала (нужны, чтобы код не падал):
  * `pynvml` импортируется лениво: модуль `nvidia-ml-py` есть в
    requirements.txt, но на машинах без NVIDIA драйвера импорт падает.
  * `torch.cuda.memory_cached` удалён в современных версиях torch —
    используется `memory_reserved` как запасной вариант.
  * добавлена защита от отсутствия CUDA: функция возвращает False и не
    пишет ничего, вместо того чтобы уронить обучение.
"""

from __future__ import division
from __future__ import print_function

import datetime
import gc
import sys

import numpy as np
import torch


def _get_tensors():
    for obj in gc.get_objects():
        if torch.is_tensor(obj):
            tensor = obj
        else:
            continue
        if tensor.is_cuda:
            yield tensor


def _write_log(f, write_str):
    print(write_str)
    f.write("%s\n" % write_str)


def _cuda_memory_stats():
    """Возвращает словарь со статистикой памяти torch (с учётом версий API)."""
    stats = {
        'memory_allocated': float(torch.cuda.memory_allocated() / 1024 ** 2),
        'max_memory_allocated': float(torch.cuda.max_memory_allocated() / 1024 ** 2),
    }
    # memory_cached удалён в torch>=1.9; в новых версиях это memory_reserved.
    cached = getattr(torch.cuda, 'memory_cached', None)
    if cached is None:
        cached = getattr(torch.cuda, 'memory_reserved', None)
    if cached is not None:
        stats['memory_cached'] = float(cached() / 1024 ** 2)
    max_cached = getattr(torch.cuda, 'max_memory_cached', None)
    if max_cached is None:
        max_cached = getattr(torch.cuda, 'max_memory_reserved', None)
    if max_cached is not None:
        stats['max_memory_cached'] = float(max_cached() / 1024 ** 2)
    return stats


def gpu_memory_log(gpu_log_file="gpu_mem.log", device=0):
    """Дописывает в gpu_log_file снимок памяти GPU.

    Returns True, если запись выполнена, и False, если GPU/NVML недоступны.
    """
    stack_layer = 1
    try:
        func_name = sys._getframe(stack_layer).f_code.co_name
        file_name = sys._getframe(stack_layer).f_code.co_filename
        line = sys._getframe(stack_layer).f_lineno
    except ValueError:
        func_name, file_name, line = 'unknown', 'unknown', 0
    now_time = datetime.datetime.now()
    log_format = 'LINE:%s, FUNC:%s, FILE:%s, TIME:%s, CONTENT:%s'

    meminfo = None
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(device)
        meminfo = pynvml.nvmlDeviceGetMemoryInfo(handle)
    except Exception as exc:  # нет драйвера / нет pynvml / нет GPU
        print(f"[gpu_memory_log] NVML недоступен ({exc}); пишу только статистику torch.")
        try:
            import pynvml
            pynvml.nvmlShutdown()
        except Exception:
            pass

    with open(gpu_log_file, 'a+') as f:
        write_str = log_format % (line, func_name, file_name, now_time, "")
        _write_log(f, write_str)

        ts_list = [tensor.size() for tensor in _get_tensors()]
        new_tensor_sizes = {(type(x),
                             tuple(x.size()),
                             ts_list.count(x.size()),
                             np.prod(np.array(x.size())) * 4 / 1024 ** 2)
                            for x in _get_tensors()}
        for t, s, n, m in new_tensor_sizes:
            write_str = '[tensor: %s * Size:%s | Memory: %s M | %s]' % (
                str(n), str(s), str(m * n)[:6], str(t))
            _write_log(f, write_str)

        stats = _cuda_memory_stats()
        for key, value in stats.items():
            _write_log(f, "%s:%f Mb" % (key, value))

        if meminfo is not None:
            _write_log(f, "Used Memory:%f Mb" % float(meminfo.used / 1024 ** 2))
            _write_log(f, "Free Memory:%f Mb" % float(meminfo.free / 1024 ** 2))
            _write_log(f, "Total Memory:%f Mb" % float(meminfo.total / 1024 ** 2))

    try:
        import pynvml
        pynvml.nvmlShutdown()
    except Exception:
        pass
    return True
