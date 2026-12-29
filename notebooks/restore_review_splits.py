"""Восстановить исходные JSONL для обучения по спискам ID. Уже изменённые данные сохраняются."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT/"data/raw/reviews")
    parser.add_argument("--output", type=Path, default=ROOT/"data/processed/reviews")
    args = parser.parse_args()
    manifest = json.loads((ROOT/"results/reviews/source_ids.json").read_text(encoding="utf-8"))
    hashes = json.loads((ROOT/"notebooks/review_training_v4_1/design.json").read_text(encoding="utf-8"))["inputs"]
    prepared = {}
    for split, ids in manifest.items():
        fname = split + ".jsonl"
        wanted = set(ids)
        with (args.raw/fname).open(encoding="utf-8") as stream:
            rows = {r["id"]:r for r in map(json.loads,stream) if r["id"] in wanted}
        if len(rows) != len(ids):
            raise ValueError(f"Для {split} проверьте версию исходного датасета и ID")
        part = pd.DataFrame([rows[k] for k in ids], columns=["id","text","label","label_text"])
        data = part.to_json(orient="records", lines=True, force_ascii=False).encode("utf-8")
        if hashlib.sha256(data).hexdigest() != hashes["data/processed/reviews/"+fname]:
            raise ValueError(f"Содержимое {fname} отличается от использованного при обучении")
        path = args.output/fname
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"Локальный файл {path} отличается. Укажите отдельный каталог через --output.")
        prepared[path] = data

    args.output.mkdir(parents=True, exist_ok=True)
    for path, data in prepared.items():
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(data)
        print(path.name, len(data.splitlines()), "отзывов, SHA-256 проверена")


if __name__ == "__main__":
    main()
