# Курсовой проект по фреймворкам Python для анализа данных

Сравниваем, как ручное и искусственное обогащение данных влияет на качество и устойчивость моделей.

## Данные

- [Отзывы о товарах](https://huggingface.co/datasets/ai-forever/ru-reviews-classification/tree/0f67d914f396ce22917dc6463ec619799b3b08d2). Скачайте `train.jsonl`, `validation.jsonl` и `test.jsonl` в `data/raw/reviews/`.
- [Фото со стройки, Roboflow v8](https://universe.roboflow.com/constructionsatefy/bac_hien_construction_safety_2024/dataset/8). Скачайте выгрузку в формате COCO JSON и распакуйте в `data/raw/safety/`. В папках `train/`, `valid/` и `test/` должны лежать фото и файлы `_annotations.coco.json`.

Папка `data/` хранится только локально и не входит в репозиторий.

## Запуск

Нужен Python 3.12 или новее. Для анализа используем pandas, NumPy, SciPy и scikit-learn. Снимки обрабатываем в OpenCV, графики строим в Matplotlib и seaborn.

Запустите Jupyter из корня проекта.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m jupyter lab
```

Откройте нужный ноутбук и выполните ячейки по порядку. Размеры выборок, доли и seed заданы в [config.yaml](config.yaml).

- [reviews.ipynb](notebooks/reviews.ipynb) готовит 3 000 отзывов для классификации тональности, по 1 000 на класс. В train 1 800 записей, в validation и test по 600. Выборки сохраняются в `data/processed/reviews/`.
- [helmets.ipynb](notebooks/helmets.ipynb) отбирает 3 500 фотографий с 18 957 рамками классов `Helmet`, `No-Helmet` и `Person`. В train 2 800 фото, в valid и test по 350. Список фото и рамки сохраняются в `data/processed/safety/images.csv` и `boxes.csv`. Оригиналы остаются в `data/raw/safety/`.

Для фото используйте разбиение из столбца `split`. Столбец `source_split` указывает папку с исходным файлом. При кросс-валидации оставляйте фото с `train_only=True` в обучении на каждом разбиении. Для генерации новых примеров используйте только train.

Для сверки разметки в конце ноутбуков положите JSON двух аннотаторов из Label Studio в `data/label-studio/`. Для EDA эти файлы не нужны.
