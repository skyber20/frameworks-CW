import json
from time import perf_counter

import cv2 as cv
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from compose import assets, models, root, save_json


sources = root / "sources"


def split_grids(index, rejected):
    for path in sorted(sources.glob("grid_*.png")):
        if path.stem not in index:
            continue
        grid = cv.imread(str(path))
        h, w = grid.shape[0] // 2, grid.shape[1] // 2
        margin = round(min(h, w) * 0.005)
        for i, site in enumerate(index[path.stem]["sites"]):
            name = f"backgrounds_{path.stem}_{i}"
            if name in index or name in rejected:
                continue
            row, col = divmod(i, 2)
            tile = grid[row*h:(row+1)*h, col*w:(col+1)*w]
            tile = tile[margin:-margin, margin:-margin]
            cv.imwrite(str(sources / f"{name}.png"), tile)
            index[name] = dict(site=site, grid=path.stem, tile=i)


@torch.inference_mode()
def find_ground(image, processor, model):
    inputs = processor(images=image, return_tensors="pt")
    labels, second = model(**inputs).logits[0].topk(2, dim=0).indices.numpy()
    names = model.config.id2label
    floor = {"floor", "earth", "road", "sidewalk", "path", "dirt track", "sand"}
    allowed = [i for i, name in names.items() if name in floor]
    ground = np.isin(labels, allowed)
    ground |= (labels == model.config.label2id["bridge"]) & np.isin(second, allowed)
    people = (labels == model.config.label2id["person"]).astype("uint8")
    if cv.morphologyEx(people, cv.MORPH_OPEN, np.ones((3, 3), "uint8")).any() or ground.mean() < 0.12:
        return None
    return cv.resize(ground.astype("uint8") * 255, image.size, interpolation=cv.INTER_NEAREST)


def remove_background(image, session):
    rgb = np.asarray(image.convert("RGB"))
    scaled = cv.resize(rgb, (1024, 1024)).astype("float32")
    tensor = (scaled / 255 - 0.5).transpose(2, 0, 1)[None]
    mask = session.run(None, {session.get_inputs()[0].name: tensor})[0].squeeze()
    alpha = cv.resize(cv.normalize(mask, None, 0, 1, cv.NORM_MINMAX), image.size)
    return Image.fromarray(np.dstack((rgb, np.round(alpha.clip(0, 1) * 255).astype("uint8"))))


def cut_people(image):
    rgba = np.asarray(image)
    alpha = rgba[:, :, 3]
    count, labels, stats, centers = cv.connectedComponentsWithStats((alpha >= 128).astype("uint8"))
    people = []
    for i in sorted(range(1, count), key=lambda j: centers[j, 0]):
        x, y, w, h, area = stats[i]
        if h < image.height * 0.35 or area < alpha.size * 0.015:
            continue
        if x == 0 or y == 0 or x + w == image.width or y + h == image.height:
            people.append(None)
            continue
        crop = rgba[y:y+h, x:x+w].copy()
        mask = labels[y:y+h, x:x+w] == i
        crop[:, :, 3] *= cv.dilate(mask.astype("uint8"), np.ones((3, 3), "uint8"))
        people.append(Image.fromarray(crop))
    return people


@torch.inference_mode()
def find_head(person, processor, detector):
    w, h = person.size
    side = round(max(h * 0.42, min(w * 1.12, h * 0.64)))
    left, top = (w - side) // 2, -round(side * 0.1)
    crop = Image.new("RGB", (side, side), "lightgrey")
    crop.paste(person, (-left, -top), person)
    inputs = processor(images=crop, text="construction hard hat. human head.",
                       size={"shortest_edge": 480, "longest_edge": 480}, return_tensors="pt")
    result = processor.post_process_grounded_object_detection(
        detector(**inputs), inputs.input_ids, threshold=0.35, text_threshold=0.2,
        target_sizes=[crop.size]
    )[0]
    for i in result["scores"].argsort(descending=True).tolist():
        label = result["text_labels"][i]
        hat = "hat" in label
        if hat == ("head" in label):
            continue
        x1, y1, x2, y2 = result["boxes"][i].round().int().tolist()
        x1, y1 = max(0, x1 + left), max(0, y1 + top)
        x2, y2 = min(w, x2 + left), min(h, y2 + top)
        if y1 < 0.2 * h and 0 < y2 - y1 < 0.3 * h and 0 < x2 - x1 < 0.4 * h:
            return dict(helmet=hat, head=[x1, y1, x2, y2], score=round(result["scores"][i].item(), 3))


def prepare():
    if not sources.is_dir():
        raise FileNotFoundError(f"Нет папки с исходниками {sources}")
    assets.mkdir(parents=True, exist_ok=True)
    catalog = sources / "index.json"
    index = json.loads(catalog.read_text()) if catalog.exists() else {}
    for path in sorted(sources.glob("*.png")):
        record = path.with_suffix(".json")
        if path.stem not in index and record.exists():
            index[path.stem] = json.loads(record.read_text())
    library = root / "assets.json"
    parts = dict(backgrounds=[], workers=[], rejected={})
    if library.exists():
        parts = json.loads(library.read_text())
    backgrounds, workers, rejected = parts["backgrounds"], parts["workers"], parts["rejected"]
    split_grids(index, rejected)
    save_json(catalog, index)

    done = set(backgrounds) | set(rejected) | {p["source"] for p in workers}
    paths = [p for p in sorted(sources.glob("backgrounds_*.png")) if p.stem not in done]
    if paths:
        processor = AutoImageProcessor.from_pretrained(models / "ground", backend="pil")
        model = AutoModelForSemanticSegmentation.from_pretrained(models / "ground").eval()
    for path in paths:
        name = path.stem
        image = Image.open(path).convert("RGB")
        ground = find_ground(image, processor, model)
        if ground is None:
            rejected[name] = "Мало свободного места или в кадре уже есть человек"
            continue
        cv.imwrite(str(assets / f"{name}.png"), ground)
        backgrounds.append(name)

    panels = sorted(sources.glob("pairs_*.png")) + sorted(sources.glob("workers_*.png"))
    panels = [p for p in panels if p.stem not in done and p.stem in index]
    if panels:
        processor = AutoProcessor.from_pretrained(models / "dino", backend="pil")
        detector = AutoModelForZeroShotObjectDetection.from_pretrained(models / "dino").eval()
    session = None
    for path in panels:
        source = path.stem
        info = index[source]
        image = Image.open(path)
        if image.mode != "RGBA" or image.getextrema()[3][0] == 255:
            if session is None:
                import onnxruntime as ort

                ort.disable_telemetry_events()
                options = ort.SessionOptions()
                options.intra_op_num_threads = torch.get_num_threads()
                session = ort.InferenceSession(str(models / "isnet.onnx"), sess_options=options,
                                               providers=["CPUExecutionProvider"])
            image = remove_background(image, session)
        people = cut_people(image)
        if len(people) != len(info["helmets"]):
            rejected[source] = "Число отдельных фигур расходится с запросом"
            save_json(library, parts)
            continue
        standing_height = max((p.height for p in people if p is not None), default=0)
        for i, person in enumerate(people):
            name = f"{source}_{i}"
            if person is None:
                rejected[name] = "Фигура касается края снимка"
                continue
            head = find_head(person, processor, detector)
            if not head or head["helmet"] != info["helmets"][i]:
                rejected[name] = "Статус неясен или расходится с запросом"
                continue
            person.save(assets / f"{name}.png")
            workers.append(dict(name=name, source=source, standing_height=standing_height, **head))
        if not any(w["source"] == source for w in workers):
            rejected[source] = "Не удалось разметить ни одну фигуру"
        save_json(library, parts)

    save_json(library, parts)
    print(f"Фонов {len(backgrounds)}, рабочих {len(workers)}")


if __name__ == "__main__":
    torch.set_num_threads(5)
    start = perf_counter()
    prepare()
    print(f"Подготовка за {perf_counter() - start:.1f} с")
