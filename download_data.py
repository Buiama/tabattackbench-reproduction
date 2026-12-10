"""
Шаг 1. Скачивание данных.

Берёт нужные файлы из репозитория авторов TabAttackBench (папка data/datasets)
и кладёт их в data/raw/ рядом с этим скриптом. Потом проверяет, что каждый файл
открывается и в нём ровно столько строк и столбцов, сколько ожидается
(числа строк совпадают с Table 3 из статьи).

Можно запускать повторно: уже скачанные и корректные файлы повторно не качаются.
"""
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd
from scipy.io import arff

# Чтобы русские буквы не ломались в консоли (на всякий случай)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent          # папка, где лежит этот скрипт (корень проекта)
RAW_DIR = ROOT / "data" / "raw"                 # сюда складываем данные
BASE_URL = "https://raw.githubusercontent.com/ZhipengHe/TabAttackBench/main/data/datasets/"

# файл -> (ожидаемое число строк, ожидаемое число столбцов, описание)
FILES = {
    "BreastCancer.csv": (569, 32, "BreastCancer"),
    "WineQuality.arff": (6497, 12, "WineQuality: красное = первые 1599 строк, белое = остальные 4898"),
    "phoneme.arff": (5404, 6, "phoneme"),
    "Adult.data": (32561, 15, "Adult (смешанный: числа + категории)"),
    "jm1.arff": (10885, 22, "jm1 (запасной датасет)"),
    "house_16H.arff": (22784, 17, "house_16H (запасной датасет)"),
}


def read_shape(path):
    """Открывает файл подходящим способом и возвращает (строки, столбцы)."""
    if path.suffix == ".csv":
        df = pd.read_csv(path)
    elif path.suffix == ".arff":
        data, _meta = arff.loadarff(str(path))
        df = pd.DataFrame(data)
    else:  # Adult.data: без строки заголовков, разделитель - запятая и пробелы
        df = pd.read_csv(path, header=None, sep=r",\s*", engine="python")
    return df.shape


def check_file(name):
    """Возвращает None, если файл в порядке, иначе текст проблемы."""
    path = RAW_DIR / name
    if not path.exists() or path.stat().st_size == 0:
        return "файла нет"
    try:
        shape = read_shape(path)
    except Exception as e:
        return f"не открывается: {type(e).__name__}: {e}"
    rows, cols, _ = FILES[name]
    if shape != (rows, cols):
        return f"размер {shape}, ожидали {(rows, cols)}"
    return None


def download(name):
    """Скачивает один файл (3 попытки). Возвращает None при успехе, иначе текст ошибки."""
    url = BASE_URL + name
    target = RAW_DIR / name
    tmp = target.with_name(name + ".part")  # сначала во временный файл, чтобы не оставить битый
    last_error = None
    for _attempt in range(3):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=60) as response:
                tmp.write_bytes(response.read())
            tmp.replace(target)
            return None
        except Exception as e:
            last_error = e
            time.sleep(2)
    return f"{type(last_error).__name__}: {last_error}"


RAW_DIR.mkdir(parents=True, exist_ok=True)
print(f"Папка для данных: {RAW_DIR}\n")

failed = []
for file_name, (n_rows, n_cols, description) in FILES.items():
    problem = check_file(file_name)
    if problem is None:
        status = "уже есть"
    else:
        error = download(file_name)
        problem = error if error else check_file(file_name)
        status = "скачан" if problem is None else "ОШИБКА"
    path = RAW_DIR / file_name
    size_kb = path.stat().st_size / 1024 if path.exists() else 0
    print(f"{file_name:18s} {size_kb:8.0f} КБ   {n_rows:>6d} x {n_cols:<3d}  {status:9s} {description}")
    if problem is not None:
        failed.append((file_name, problem))
        print(f"    причина: {problem}")

print()
if failed:
    print("ЕСТЬ ПРОБЛЕМЫ с файлами:", ", ".join(n for n, _ in failed))
    if any("CERTIFICATE_VERIFY_FAILED" in p for _, p in failed):
        print("Подсказка (macOS): запусти 'Install Certificates.command' из папки установленного Python.")
    print("Запасной вариант: открой ссылку в браузере, сохрани файл вручную в папку data/raw/:")
    for n, _ in failed:
        print("   ", BASE_URL + n)
else:
    print("ГОТОВО: все файлы на месте и проверены")
