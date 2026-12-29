"""Парные оценки на фиксированных предсказаниях. Доли в файлах лежат в диапазоне 0..1."""
import math
import csv
import numpy as np
from scipy.stats import t
from review_data import OUT, CASES, read, write, load, ids, key, hash_file, fingerprints

CONTRASTS = [(a,b) for i,a in enumerate(CASES) for b in CASES[:i]]
CONTRASTS.append(("RH","RC"))


def fold_interval(v):
    """Описательный t-интервал среднего по фолдам. Обучающие части пересекаются."""
    m = float(np.mean(v))
    d = float(t.ppf(.975, len(v)-1) * np.std(v, ddof=1) / np.sqrt(len(v)))
    return m-d, m+d


def tab(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def group_bootstrap(y, predicted, group_ids, rng, n):
    """Ресэмплинг целых групп. Индексы одного повтора общие для всех моделей."""
    _, g = np.unique(group_ids, return_inverse=True)
    ng = int(g.max()) + 1
    counts = np.zeros((ng, len(CASES), 9), dtype=np.int32)
    for j, preds in enumerate(predicted):
        np.add.at(counts[:, j, :], (g, np.asarray(y) * 3 + np.asarray(preds)), 1)
    results = []
    for start in range(0, n, 100):
        draw = rng.integers(0, ng, size=(min(n - start, 100), ng))
        cm = counts[draw].sum(axis=1).reshape(len(draw), len(CASES), 3, 3)
        tp = np.diagonal(cm, axis1=-2, axis2=-1)
        f1 = 2 * tp / np.maximum(1, cm.sum(axis=2) + cm.sum(axis=3))
        acc = tp.sum(axis=2) / cm.sum(axis=(2, 3))
        results.append(np.stack((f1.mean(axis=2), acc), axis=2))
    return np.concatenate(results)


def interval(v):
    return np.quantile(v, [0.025, 0.975]).tolist()


def report():
    plan = read(OUT / "splits.json")
    cfg = read(OUT / "config.json")
    assert plan["inputs"] == fingerprints()
    assert hash_file(OUT / "config.json") == read(OUT / "execution.json")["config_sha256"]
    folds = [k for k in plan["runs"] if k != "final"]
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    n = cfg["bootstrap_repeats"]
    history, resources, cv, noise, convergence = [], [], [], [], []
    for fold in [*folds, "final"]:
        runs = [read(OUT / "runs" / f"{fold}_{case}.json") for case in CASES]
        assert all(r["run"] == fold and r["case"] == c for r, c in zip(runs, CASES))
        assert len({(r["feature_hash"], r["init_hash"]) for r in runs}) == 1
        assert len({tuple(r["predictions"]["y"]) for r in runs}) == 1
        for r in runs:
            assert r["config_hash"] == hash_file(OUT / "config.json")
            assert r["predictions"]["ids"] == plan["runs"][fold]["eval"]
            assert math.ceil(r["n_train"] / cfg.get("batch_size", 1)) * cfg["epochs"] == r["steps"]
            assert len(r["history"]) == cfg["epochs"]
            resources.append({k: r[k] for k in ("run", "case", "n_train", "n_eval", "n_real_groups",
                                "n_manual_pages", "features", "steps", "features_s", "updates_s", "fit_s",
                                "wall_s", "peak_mib", "gpu_peak_mib", "gpu_reserved_mib", "parameters",
                                "train_truncated", "eval_truncated", "device")})
            history.extend(dict(run=fold, case=r["case"], **h) for h in r["history"])
        if fold == "final":
            break
        pred = [r["predictions"] for r in runs]
        gs = [plan["source_group"][i] for i in pred[0]["ids"]]
        for r in runs:
            sc = r["eval"]
            cv.append(dict(fold=fold, case=r["case"], n_train=r["n_train"], n_eval=r["n_eval"],
                           n_groups=len(set(gs)), macro_f1=sc["macro_f1"],
                           accuracy=sc["accuracy"], precision=sc["precision"], recall=sc["recall"], loss=sc["loss"]))
    test = load()["test"]
    assert all(r["test_ids"] == ids(test) and r["test_y"] == [i["label"] for i in test] for r in runs)
    test_groups = [key(t["text"]) for t in test]
    test_draw = group_bootstrap(runs[0]["test_y"], [r["test"]["0"]["yhat"] for r in runs],
                                test_groups, rng, n)

    by_case, comparisons = [], []
    fold_f1 = np.array([[r["macro_f1"] for r in cv if r["fold"] == f] for f in folds])
    clean = np.array([r["test"]["0"]["metrics"]["macro_f1"] for r in runs])
    for i, r in enumerate(runs):
        case = r["case"]
        selected = [c for c in cv if c["case"] == case]
        ts = r["test"]["0"]["metrics"]
        for rate, item in r["test"].items():
            score = item["metrics"]
            noise.append(dict(case=case, pct=int(rate), macro_f1=score["macro_f1"], accuracy=score["accuracy"],
                              drop_f1=ts["macro_f1"]-score["macro_f1"], drop_accuracy=ts["accuracy"]-score["accuracy"]))
        summary = dict(case=case, n=r["n_train"])
        curve = r["history"]
        minimum = min(curve,key=lambda h:h["eval_loss"])
        convergence.append(dict(case=case, val_min_epoch=minimum["epoch"], val_min_loss=minimum["eval_loss"],
                                val_loss_rise=curve[-1]["eval_loss"]-minimum["eval_loss"],
                                train_loss=curve[-1]["train_loss"], val_loss=curve[-1]["eval_loss"],
                                train_acc=curve[-1]["train_accuracy"], val_acc=curve[-1]["eval_accuracy"],
                                gap=curve[-1]["train_accuracy"]-curve[-1]["eval_accuracy"],
                                train_real_acc=curve[-1]["real_accuracy"],
                                val_f1=curve[-1]["eval_macro_f1"]))
        for metric in ("macro_f1", "accuracy", "precision", "recall", "loss"):
            values = [s[metric] for s in selected]
            summary["cv_"+metric] = float(np.mean(values))
            summary["sd_"+metric] = float(np.std(values, ddof=1))
            summary["test_"+metric] = ts[metric]
            summary["cv_"+metric+"_low"], summary["cv_"+metric+"_high"] = fold_interval(values)
        for k, metric in enumerate(["macro_f1", "accuracy"]):
            summary["test_"+metric+"_low"], summary["test_"+metric+"_high"] = interval(test_draw[:, i, k])
        summary.update(ts["f1_per_class"])
        summary["noise20_drop"] = float(clean[i])-r["test"]["20"]["metrics"]["macro_f1"]
        summary["steps"] = r["steps"]
        summary["cv_wall_s"] = sum(a["wall_s"] for a in resources if a["case"] == case and a["run"] != "final")
        summary.update({k: r[k] for k in ("features_s", "updates_s", "fit_s", "wall_s", "peak_mib",
                                         "gpu_peak_mib", "gpu_reserved_mib", "parameters")})
        by_case.append(summary)
    for plus, minus in CONTRASTS:
        a, b = CASES.index(plus), CASES.index(minus)
        diffs = fold_f1[:, a] - fold_f1[:, b]
        low_cv, high_cv = fold_interval(diffs)
        low, high = interval(test_draw[:, a, 0] - test_draw[:, b, 0])
        comparisons.append(dict(case=plus, reference=minus, cv_delta=float(diffs.mean()), cv_sd=float(diffs.std(ddof=1)),
                                cv_low=low_cv, cv_high=high_cv, folds_won=int((diffs > 0).sum()),
                                test_delta=float(clean[a]-clean[b]), test_low=low, test_high=high,
                                **{f"fold_{j+1}":float(x) for j,x in enumerate(diffs)}))
    for name, table in [("folds", cv), ("history", history), ("costs", resources), ("noise", noise),
                        ("comparisons", comparisons), ("convergence", convergence), ("summary", by_case)]:
        tab(name+".csv", table)
    write(OUT / "summary.json", {"cases": by_case, "comparisons": comparisons, "noise": noise,
          "test_groups": len(set(test_groups)), "cv_groups": plan["n_groups"],
          "summed_wall_s": sum(r["wall_s"] for r in resources), "replicates": n,
          "convergence": convergence,
          "method": "CV: approximate t interval across 5 fold scores, df=4. Test: percentile paired group bootstrap conditional on trained models."})
    for row in by_case:
        print(row["case"], "CV / SD / test / change at 20% (pp)",
              *[round(100*row[k], 3) for k in ("cv_macro_f1", "sd_macro_f1", "test_macro_f1", "noise20_drop")])


if __name__ == "__main__":
    report()
