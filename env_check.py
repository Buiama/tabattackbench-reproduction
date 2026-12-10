"""
Шаг 1. Проверка окружения.

Скрипт НИЧЕГО не меняет на компьютере: он печатает версии библиотек и делает мини-тест
"обучить крошечную модель -> атаковать её тремя атаками из Foolbox".
Если мини-тест проходит, значит весь наш будущий пайплайн на этой машине заработает.
"""
import importlib
import platform
import sys

# Чтобы русские буквы не ломались в консоли (на всякий случай)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def version_of(name):
    """Возвращает версию библиотеки или текст ошибки, если она не импортируется."""
    try:
        module = importlib.import_module(name)
        return getattr(module, "__version__", "версия неизвестна")
    except Exception as e:
        return f"!!! НЕ РАБОТАЕТ: {type(e).__name__}: {e}"


print("=== СИСТЕМА ===")
print("Python :", sys.version.split()[0])
print("Путь   :", sys.executable)
print("ОС     :", platform.system(), platform.release(), platform.machine())

print("\n=== БИБЛИОТЕКИ ===")
for lib in ["numpy", "pandas", "scipy", "sklearn", "matplotlib", "torch", "foolbox", "eagerpy"]:
    print(f"{lib:11s}:", version_of(lib))

problems = []

print("\n=== МИНИ-ТЕСТ ===")
try:
    import numpy as np
    import torch
    import torch.nn as nn
    import foolbox as fb
    from scipy.io import arff  # noqa: F401  (чтение .arff файлов, понадобится для данных)
    from scipy.stats import chi2  # noqa: F401  (понадобится для outlier rate)
    from sklearn.model_selection import train_test_split  # noqa: F401
    from sklearn.preprocessing import MinMaxScaler  # noqa: F401

    torch.manual_seed(0)
    np.random.seed(0)
    print("PyTorch видит GPU:", torch.cuda.is_available(), "(нам GPU не нужен, это нормально)")

    # Игрушечные данные: 600 "анкет", 5 признаков в диапазоне [0, 1].
    # Правильный ответ (класс) = 1, если сумма первых двух признаков больше 1.
    X = np.random.rand(600, 5).astype(np.float32)
    y = (X[:, 0] + X[:, 1] > 1.0).astype(np.int64)
    X_t, y_t = torch.tensor(X), torch.tensor(y)

    # Модель "логистическая регрессия" = один линейный слой: 5 входов -> 2 выхода (2 класса)
    model = nn.Linear(5, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(300):
        optimizer.zero_grad()
        loss_fn(model(X_t), y_t).backward()
        optimizer.step()

    model.eval()  # режим предсказаний (важно для Foolbox)
    accuracy = (model(X_t).argmax(1) == y_t).float().mean().item()
    print(f"Точность игрушечной модели: {accuracy:.3f}   (ожидаем > 0.90)")
    if accuracy < 0.9:
        problems.append("игрушечная модель обучилась плохо")

    # Оборачиваем модель для Foolbox: значения признаков лежат в диапазоне [0, 1]
    fmodel = fb.PyTorchModel(model, bounds=(0, 1))
    attacks = [
        ("FGSM", fb.attacks.LinfFastGradientAttack(), 0.3),
        ("PGD", fb.attacks.LinfProjectedGradientDescentAttack(), 0.3),
        ("DeepFool", fb.attacks.L2DeepFoolAttack(), 1.0),
    ]
    for attack_name, attack, eps in attacks:
        _, adversarial, success = attack(fmodel, X_t, y_t, epsilons=[eps])
        asr = success[0].float().mean().item()  # доля успешно "обманутых" примеров
        print(f"Атака {attack_name:9s} eps={eps}: ASR = {asr:.3f}   (ожидаем 0.7 - 1.0)")
        if asr < 0.5:
            problems.append(f"атака {attack_name} почти ничего не ломает (ASR={asr:.3f})")
except Exception as e:
    import traceback

    traceback.print_exc()
    problems.append(f"мини-тест упал с ошибкой: {type(e).__name__}: {e}")

print()
if problems:
    print("ЕСТЬ ПРОБЛЕМЫ:")
    for p in problems:
        print(" -", p)
else:
    print("ГОТОВО: все проверки пройдены")
