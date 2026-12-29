import argparse
import json
from time import perf_counter

import cv2 as cv
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from compose import add_frame, load_dataset, load_hashes, models, root, save_dataset, save_json, size, unique_jpeg


@torch.inference_mode()
def detect(image, processor, model):
    inputs = processor(images=image, text="person. construction hard hat. human head.", return_tensors="pt")
    result = processor.post_process_grounded_object_detection(
        model(**inputs), inputs.input_ids, threshold=0.35, text_threshold=0.2, target_sizes=[(size, size)]
    )[0]
    people, heads = [], []
    for i in result["scores"].argsort(descending=True).tolist():
        label = result["text_labels"][i]
        box = result["boxes"][i].clamp(0, size).round().int().tolist()
        if label == "person":
            people.append(box)
        elif ("hat" in label) != ("head" in label):
            heads.append((1 if "hat" in label else 2, box))
    return sorted(people, key=lambda p: p[0] + p[2]), heads


def match(people, heads, helmets):
    if len(people) != len(helmets):
        return
    boxes = []
    for (left, top, right, bottom), expected in zip(people, helmets):
        for category, head in heads:
            x, y, x2, y2 = head
            if left < (x + x2) / 2 < right and top < (y + y2) / 2 < top + (bottom - top) / 2:
                break
        else:
            return
        if (category == 1) != expected:
            return
        heads.remove((category, head))
        left, top = min(left, x), min(top, y)
        boxes.append((3, (left, top, max(right, x2) - left, max(bottom, y2) - top)))
        boxes.append((category, (x, y, x2 - x, y2 - y)))
    return boxes


def annotate(total=None):
    coco, scenes = load_dataset()
    sources = root / "sources"
    catalog = sources / "index.json"
    index = json.loads(catalog.read_text())
    count = sum(s.get("method") == "direct" for s in scenes)
    done = {s.get("source") for s in scenes}
    paths = [p for p in sorted(sources.glob("direct_*.png"))
             if p.stem in index and p.stem not in done and "rejection" not in index[p.stem]]
    if not paths or (total is not None and count >= total):
        print("Новых сцен нет")
        return
    hashes = load_hashes(coco)
    processor = AutoProcessor.from_pretrained(models / "dino", backend="pil")
    model = AutoModelForZeroShotObjectDetection.from_pretrained(models / "dino").eval()
    for checked, path in enumerate(paths, 1):
        original = cv.imread(str(path))
        image = Image.fromarray(cv.cvtColor(original, cv.COLOR_BGR2RGB))
        people, heads = detect(image, processor, model)
        info = index[path.stem]
        boxes = match(people, heads, info["helmets"])
        if not boxes:
            info["rejection"] = "Число людей или наличие касок расходится с запросом"
            print(f"Проверить разметку {path.name}")
        else:
            photo = cv.resize(original, (size, size), interpolation=cv.INTER_AREA)
            jpeg = unique_jpeg(photo, hashes)
            if jpeg is None:
                info["rejection"] = "Похожий кадр уже есть в данных"
                print(f"Похожий кадр {path.name}")
            else:
                add_frame(coco, scenes, path.stem, jpeg, boxes, method="direct", source=path.stem)
                count += 1
        if checked % 20 == 0:
            save_dataset(coco, scenes)
            save_json(catalog, index)
        if total is not None and count >= total:
            break
    save_dataset(coco, scenes)
    save_json(catalog, index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--total", type=int, help="Сколько всего самостоятельных кадров требуется")
    args = parser.parse_args()
    torch.set_num_threads(5)
    start = perf_counter()
    annotate(args.total)
    print(f"Разметка за {perf_counter() - start:.1f} с")
