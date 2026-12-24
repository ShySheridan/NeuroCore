# NeuroCore

Нейронная сеть с одним скрытым слоем на C17 без ML-фреймворков. Библиотека поддерживает прямой проход, оценку потерь и обучение по батчам. Матричное умножение доступно на C, NEON Intrinsics и ARM64 Assembly.

| Задача | Размеры слоёв | Скрытая активация | Выход | Функция потерь | Обучение |
| --- | --- | --- | --- | --- | --- |
| XOR | 2 → 4 → 1 | ReLU | Sigmoid | BCE | Градиентный спуск |
| MNIST | 784 → 128 → 10 | ReLU | Softmax | Категориальная кросс-энтропия | Mini-batch SGD |

## Требования

- macOS или Linux.
- Компилятор C17, например GCC или Clang.
- CMake 3.21 или новее и Make.
- Для загрузки MNIST нужны `sh`, `gzip`, `mktemp` и `curl`. Можно использовать уже распакованные файлы IDX.
- Для распознавания PNG и JPEG нужны Python 3 и Pillow.

## Сборка

Выполните из корня репозитория.

```shell
make
```

Исходный код на C и ARM64 Assembly лежит в `src/`. После сборки в `build-release/` появляются исполняемые файлы `neurocore_xor` и `neurocore_mnist`.

## Запуск

Проверка XOR на встроенных данных.

```shell
./build-release/neurocore_xor
```

Загрузка MNIST, обучение и оценка на тестовой выборке.

```shell
sh scripts/download_mnist.sh data/mnist
./build-release/neurocore_mnist data/mnist 5
```

Распознавание одной рукописной цифры на своей картинке. Укажите путь к PNG или JPEG с однотонным фоном. Команда использует Pillow, установленный для `python3`.

```shell
python3 scripts/predict_digit.py "example.png"
```

Программа напечатает предсказанную цифру и оценку модели. По умолчанию сеть обучается пять эпох при каждом запуске. Число эпох можно задать параметром `--epochs`.

## Документы

- [docs/documentation.md](docs/documentation.md) — цель, результат, архитектура, использование и ограничения NeuroCore.
- [docs/matmul-optimization.md](docs/matmul-optimization.md) — оптимизация матричного умножения на ARM64 Assembly, замеры и воспроизведение.
- [VIDEO.md](VIDEO.md) — видеодемонстрация.
