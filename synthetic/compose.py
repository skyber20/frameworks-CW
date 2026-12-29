import argparse
import json
import os
import random
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import yaml


config = yaml.safe_load(Path("config.yaml").read_text())
settings = config["synthetic"]
seed = config["seed"]
root = Path(os.getenv("HELMET_OUTPUT", settings["output"]))
models = Path(os.getenv("HELMET_MODELS", "data/models")).resolve()
assets = root / "assets"
size = settings["image_size"]
classes = {1: "Helmet", 2: "No-Helmet", 3: "Person"}


def save_json(path, value):
    pending = path.with_suffix(".part")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    pending.replace(path)


def place(worker, ground, horizon, slot, count, rng):
    photo = cv.imread(str(assets / (worker["name"] + ".png")), cv.IMREAD_UNCHANGED)
    h, w = photo.shape[:2]
    x1, y1, x2, y2 = worker["head"]
    small, large = settings["head_width_range"]
    for _ in range(25):
        cx = round(size * (slot + rng.uniform(0.20, 0.80)) / count)
        feet = round(size * rng.uniform(0.73, 0.97))
        standing_height = round((feet - horizon) * rng.uniform(1.10, 1.32))
        scale = standing_height / worker.get("standing_height", h)
        height = round(h * scale)
        width = round(w * scale)
        x, y = cx - width // 2, feet - height
        if x < 0 or y < 0 or x + width > size:
            continue
        if not ground[feet - height // 14:feet + size // 60, x:x+width].all():
            continue

        figure = cv.resize(photo, (width, height), interpolation=cv.INTER_AREA)
        figure[:, :, 3] = cv.erode(figure[:, :, 3], np.ones((3, 3), "uint8"))
        silhouette = np.zeros_like(ground)
        silhouette[y:feet, x:x+width] = figure[:, :, 3] >= 128
        head = np.zeros_like(ground)
        rows = slice(y + round(y1 * scale), y + round(y2 * scale))
        cols = slice(x + round(x1 * scale), x + round(x2 * scale))
        head[rows, cols] = silhouette[rows, cols]
        head_box = cv.boundingRect(head.astype("uint8"))
        if not small <= head_box[2] / size <= large:
            continue
        if not silhouette[feet - height // 10:feet].any():
            continue
        return dict(name=worker["name"], x=x, y=y, feet=feet, figure=figure,
                    body=silhouette, head=head, head_box=head_box, helmet=worker["helmet"])


def draw_person(image, person):
    x, y, feet = person["x"], person["y"], person["feet"]
    figure = person["figure"]
    h, w = figure.shape[:2]
    shoes = person["body"][feet - h // 9:feet]
    cols = np.flatnonzero(shoes.any(axis=0))
    soles = feet - 1 - shoes[::-1, cols].argmax(axis=0)
    shadow = np.zeros((size, size), "float32")
    center = (int(cols.mean()), int(np.median(soles)))
    cv.ellipse(shadow, center, (max(w // 2, h // 5), h // 24), 0, 0, 360, 0.33, -1)
    shadow = cv.GaussianBlur(shadow, (0, 0), h / 23)
    contact = np.zeros_like(shadow)
    contact[soles, cols] = 1
    contact = cv.dilate(contact, np.ones((max(2, h // 80), 3), "uint8"))
    shadow += 0.65 * cv.GaussianBlur(contact, (0, 0), h / 120)
    image *= 1 - shadow[:, :, None]

    region = image[y:feet, x:x+w]
    light = region.mean(axis=(0, 1))
    color = figure[:, :, :3] * 0.95 + light * 0.05 + np.clip((light.mean() - 150) / 4, -20, 10)
    alpha = cv.GaussianBlur(figure[:, :, 3], (3, 3), 0.5)[:, :, None] / 255
    region[:] = color * alpha + region * (1 - alpha)


def make_scene(background, workers, rng):
    mask = cv.imread(str(assets / f"{background}.png"), cv.IMREAD_GRAYSCALE)
    ground = cv.resize(mask, (size, size), interpolation=cv.INTER_NEAREST) > 0
    edge = ground.argmax(axis=0)[ground.any(axis=0)]
    horizon = np.clip(np.median(edge) - size * 0.12, size * 0.25, size * 0.47)
    people = []
    for slot, worker in enumerate(workers):
        person = place(worker, ground, horizon, slot, len(workers), rng)
        if person is None:
            return None
        people.append(person)

    people.sort(key=lambda p: p["feet"])
    covered = np.zeros_like(ground)
    boxes = []
    for p in reversed(people):
        visible = p["body"] & ~covered
        if (p["head"] & covered).any() or visible.sum() < 0.8 * p["body"].sum():
            return None
        boxes.append((3, cv.boundingRect(visible.astype("uint8"))))
        boxes.append((1 if p["helmet"] else 2, p["head_box"]))
        covered |= p["body"]

    original = cv.imread(str(root / "sources" / f"{background}.png"))
    image = cv.resize(original, (size, size)).astype("float32")
    for person in people:
        draw_person(image, person)
    layout = [dict(name=p["name"], x=p["x"], y=p["y"], height=p["feet"] - p["y"]) for p in people]
    image = cv.GaussianBlur(image, (3, 3), 0.45)
    return image.clip(0, 255).astype("uint8"), boxes, layout


def phash(gray):
    low = cv.dct(gray.astype("float32"))[:8, :8].ravel()[1:]
    return int.from_bytes(np.packbits(low > np.median(low)).tobytes(), "big")


def signatures(image):
    gray = cv.resize(cv.cvtColor(image, cv.COLOR_BGR2GRAY), (32, 32), interpolation=cv.INTER_AREA)
    return phash(gray), phash(cv.flip(gray, 1))


def load_dataset():
    (root / "images").mkdir(exist_ok=True)
    if (root / "annotations.json").exists():
        coco = json.loads((root / "annotations.json").read_text())
        scenes = json.loads((root / "scenes.json").read_text())[:len(coco["images"])]
        if [s["id"] for s in scenes] != [p["id"] for p in coco["images"]]:
            raise ValueError("ID в annotations.json и scenes.json расходятся")
        return coco, scenes
    categories = [dict(id=i, name=label) for i, label in classes.items()]
    return dict(images=[], annotations=[], categories=categories), []


def add_frame(coco, scenes, name, jpeg, boxes, **details):
    index = len(coco["images"]) + 1
    filename = f"images/{name}.jpg"
    pending = (root / filename).with_suffix(".part")
    pending.write_bytes(jpeg)
    pending.replace(root / filename)
    coco["images"].append(dict(id=index, file_name=filename, width=size, height=size))
    for category, box in boxes:
        coco["annotations"].append(dict(id=len(coco["annotations"]) + 1, image_id=index,
                                        category_id=category, bbox=box, area=box[2] * box[3], iscrowd=0))
    scenes.append(dict(id=index, **details))


def save_dataset(coco, scenes):
    save_json(root / "scenes.json", scenes)
    save_json(root / "annotations.json", coco)
    print(f"Фотографий {len(scenes)}, рамок {len(coco['annotations'])}")


def load_hashes(coco):
    hashes = []
    for photo in coco["images"]:
        hashes.extend(signatures(cv.imread(str(root / photo["file_name"]))))
    return hashes


def unique_jpeg(image, previous):
    _, jpeg = cv.imencode(".jpg", image, [cv.IMWRITE_JPEG_QUALITY, 95])
    signature, mirror = signatures(cv.imdecode(jpeg, cv.IMREAD_COLOR))
    max_bits = config["datasets"]["safety"]["phash_max_bits"]
    if any((signature ^ old).bit_count() <= max_bits for old in previous):
        return
    previous.extend((signature, mirror))
    return jpeg


def compose(total=None):
    rng = random.Random(seed)
    parts = json.loads((root / "assets.json").read_text())
    backgrounds, workers = parts["backgrounds"], parts["workers"]
    coco, scenes = load_dataset()
    if total is None:
        used = {s.get("background") for s in scenes}
        plan = [bg for bg in backgrounds if bg not in used]
    else:
        count = sum(s.get("method") == "composed" for s in scenes)
        plan = [None] * max(0, total - count)
    if not plan:
        print("Новых сборных кадров не требуется")
        return
    weights = settings["people_weights"]
    cutoffs = np.round(np.cumsum(weights) / sum(weights) * len(plan)).astype(int)
    counts = np.repeat(np.arange(1, len(weights) + 1), np.diff(cutoffs, prepend=0)).tolist()
    rng.shuffle(counts)
    hashes = load_hashes(coco)
    uses = Counter(s["background"] for s in scenes if "background" in s)
    uses.update(p["name"] for s in scenes for p in s.get("people", []))
    used_on_site = {(s["background"], p["name"]) for s in scenes for p in s.get("people", [])}

    for added, (selected, count) in enumerate(zip(plan, counts), 1):
        index = len(scenes) + 1
        for attempt in range(100):
            if selected is None:
                rng.shuffle(backgrounds)
                if attempt < 10:
                    backgrounds.sort(key=lambda bg: uses[bg])
            background = selected or backgrounds[0]
            rng.shuffle(workers)
            if attempt < 10:
                workers.sort(key=lambda p: uses[p["name"]])
            group = workers[:count]
            if len({p["source"] for p in group}) != count:
                continue
            combinations = {(background, p["name"]) for p in group}
            if combinations & used_on_site:
                continue
            result = make_scene(background, group, rng)
            if result is None:
                continue
            image, boxes, layout = result
            jpeg = unique_jpeg(image, hashes)
            if jpeg is None:
                continue
            break
        else:
            print(f"Не удалось собрать кадр {index} из доступных фигур и фонов")
            continue

        name = f"composed_{index:04}"
        add_frame(coco, scenes, name, jpeg, boxes, method="composed", background=background, people=layout)
        uses.update([background] + [p["name"] for p in group])
        used_on_site.update(combinations)
        if added % 50 == 0:
            save_dataset(coco, scenes)

    save_dataset(coco, scenes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--total", type=int, help="Сколько всего сборных кадров требуется")
    args = parser.parse_args()
    start = perf_counter()
    compose(args.total)
    print(f"Сборка за {perf_counter() - start:.2f} с")
