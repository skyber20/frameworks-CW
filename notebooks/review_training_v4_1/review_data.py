"""Подготовка источников, единые группы и точные списки ID для всех вариантов."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import os
import random
import re


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("REVIEWS_TRAINING_OUT", ROOT / "reports/reviews_training_v4_1")).resolve()
SEED = 42
LABELS = ("negative", "neutral", "positive")
CASES = ("R", "RH", "RC", "RHC", "RS", "RHS")
FILES = {k: ROOT / f"data/processed/reviews/{k}.jsonl" for k in ("train", "validation", "test")}
FILES["S"] = ROOT / "data/augmented/reviews_v4_1/train_synthetic.jsonl"
FILES["H"] = ROOT / "data/processed/reviews_manual/train_manual.jsonl"
LOCK = Path(__file__).resolve().parent / "design.json"
PILOT = Path(__file__).resolve().parent / "validation_pilot.json"

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def hash_file(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fingerprints():
    return {str(p.relative_to(ROOT)): hash_file(p) for p in FILES.values()}


def key(text):
    return " ".join(re.findall(r"[а-яa-z0-9]+", text.lower().replace("ё", "е")))


def load():
    result = {}
    for name, path in FILES.items():
        rows = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]
        assert len(rows) == len({r["id"] for r in rows})
        assert all(r["text"].strip() and LABELS[r["label"]] == r["label_text"] for r in rows)
        result[name] = rows
    return result


def groups(real, syn):
    """Связь через source_id и совпадения нормализованных текстов, включая межсемейные."""
    parents = {r["id"]: r["id"] for r in real}

    def find(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    owner = {}
    # Тексты T-pro не связаны с исходниками. Их совпадения исключаются в eligible_for.
    for r in real + [s for s in syn if s["source_id"] is not None]:
        sid = r.get("source_id", r["id"])
        left, right = find(sid), find(owner.setdefault(key(r["text"]), sid))
        parents[max(left, right)] = min(left, right)
    return {i: find(i) for i in parents}


def ids(rows):
    return [r["id"] for r in rows]


def class_counts(rows):
    return dict(sorted(Counter(r["label_text"] for r in rows).items()))



def eligible_for(syn, fit, check):
    allowed = set(ids(fit))
    held = {key(r["text"]) for r in check}
    return [r for r in syn if (r["source_id"] is None or r["source_id"] in allowed)
            and key(r["text"]) not in held]


def control_sample(syn, eligible, manual):
    """Сохраняем долю аугментаций 25% и те же классы, что в ручной выборке."""
    methods = ("tpro", "synonym", "back_translation")
    # 117, 19, 20. Две равные доли по 19,5 округлены в разные стороны.
    quotas = ((42, 7, 7), (37, 6, 7), (38, 6, 6))
    allowed = set(ids(eligible))
    rng = random.Random(SEED)
    result = []
    for label, counts in zip(LABELS, quotas):
        for method, n in zip(methods, counts):
            pool = sorted([r for r in syn if r["label_text"] == label and r["method"] == method],
                          key=lambda r: r["id"])
            rng.shuffle(pool)  # один порядок приоритетов для всех разбиений
            selected = [r for r in pool if r["id"] in allowed][:n]
            assert len(selected) == n
            result.extend(selected)
    assert class_counts(result) == class_counts(manual)
    return result


def make_plan(create=False):
    """Фиксируем индексы фолдов один раз. При повторе используем те же ID на любой версии sklearn."""
    data = load()
    base, val, test, manual, syn = (data[k] for k in ("train", "validation", "test", "H", "S"))
    assert [len(d) for d in (base, val, test, manual, syn)] == [1800, 600, 600, 156, 3000]
    assert {key(r["text"]) for r in val}.isdisjoint(key(r["text"]) for r in test)
    held = {key(r["text"]) for r in val + test}
    real = [r for r in base if key(r["text"]) not in held]
    excluded = sorted(set(ids(base)) - set(ids(real)))
    ref = {r["id"]: r for r in real}
    assert len(real) == 1794 and len(set(ids(real + manual + syn))) == len(real + manual + syn)
    assert held.isdisjoint(key(r["text"]) for r in syn + manual)
    assert {key(r["text"]) for r in manual}.isdisjoint(key(r["text"]) for r in real + syn)
    assert Counter(x["method"] for x in syn) == {"synonym":375, "back_translation":375, "tpro":2250}
    for x in syn:
        if x["method"] == "tpro":
            assert x["source_id"] is None and x["source_split"] is None
        else:
            assert x["source_split"] == "train" and x["label"] == ref[x["source_id"]]["label"]
    group = groups(real, syn)
    if create:
        from sklearn.model_selection import StratifiedGroupKFold
        from sklearn import __version__
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        folds = [[real[i]["id"] for i in idx] for _, idx in
                 splitter.split(real, [r["label"] for r in real], [group[r["id"]] for r in real])]
        assert not LOCK.exists(), "Разбиение уже зафиксировано"
        write(LOCK, dict(inputs=fingerprints(), pilot_sha256=hash_file(PILOT), sklearn=__version__,
                         algorithm="StratifiedGroupKFold", seed=SEED, eval_ids=folds))
    lock = read(LOCK)
    assert lock["inputs"] == fingerprints() and lock["seed"] == SEED and hash_file(PILOT) == lock["pilot_sha256"]
    assert len(lock["eval_ids"]) == 5 and Counter(sum(lock["eval_ids"], [])) == Counter(ids(real))
    counts = {k: class_counts(v) for k, v in {"R":real,"H":manual,"S":syn,"validation":val,"test":test}.items()}
    plan = dict(seed=SEED, inputs=fingerprints(), excluded_from_train=excluded, counts=counts, source_group=group,
                n_groups=len(set(group.values())), manual_pages=len({r["page"] for r in manual}),
                validation=ids(val), test=ids(test), runs={})
    for n, withheld in enumerate([*lock["eval_ids"], []], 1):
        name = "final" if n == 6 else f"fold_{n}"
        removed = set(withheld)
        fit = [r for r in real if r["id"] not in removed]
        check = val if n == 6 else [ref[i] for i in withheld]
        assert {group[i] for i in ids(fit)}.isdisjoint(group[i] for i in removed)
        eligible = eligible_for(syn, fit, check)
        ctrl = control_sample(syn, eligible, manual)
        train_keys = {key(r["text"]) for r in fit + manual + eligible}
        assert train_keys.isdisjoint(key(r["text"]) for r in check)
        assert train_keys.isdisjoint(held)
        part = {"R":ids(fit), "H":ids(manual), "S":ids(eligible), "C":ids(ctrl), "eval":ids(check)}
        part["n_real_groups"] = len({group[i] for i in ids(fit)})
        part["n_eval_groups"] = len({key(r["text"]) if n == 6 else group[r["id"]] for r in check})
        part["counts"] = {k: class_counts(v) for k,v in zip(("R","H","S","C","eval"),(fit,manual,eligible,ctrl,check))}
        part["methods"] = {k:dict(Counter(x["method"] for x in a)) for k,a in (("C",ctrl),("S",eligible))}
        plan["runs"][name] = part
    assert plan["runs"]["final"]["S"] == ids(syn)
    return plan


def noise(test, seed=SEED):
    """Одна внутренняя перестановка на слово. Уровни вложены, доля от числа пригодных слов."""
    rng = random.Random(seed)
    edits = []
    for row in test:
        text = row["text"]
        for word in re.finditer(r"(?<!\w)[А-Яа-яЁё]{4,}(?!\w)", text):
            starts = [i for i in range(word.start()+1, word.end()-2) if text[i] != text[i+1]]
            if starts:
                edits.append([row["id"], rng.choice(starts)])
    rng.shuffle(edits)
    rates = (0, 5, 10, 20)
    levels, stats = {}, {}
    for rate in rates:
        limit = round(len(edits) * rate / 100)
        strings = {r["id"]: list(r["text"]) for r in test}
        for idx, offset in edits[:limit]:
            s = strings[idx]
            s[offset], s[offset+1] = s[offset+1], s[offset]
        levels[rate] = ["".join(strings[r["id"]]) for r in test]
        stats[rate] = {"words": limit, "reviews": sum(a != b["text"] for a, b in zip(levels[rate], test))}
    return levels, dict(seed=seed, eligible=len(edits), levels=stats, swaps=edits[:stats[20]["words"]])


if __name__ == "__main__":
    p = make_plan(create=not LOCK.exists())
    print(p["counts"], p["excluded_from_train"])
    for name, part in p["runs"].items():
        print(name, [sum(len(part[k]) for k in case) for case in CASES], part["counts"]["eval"], part["methods"])
