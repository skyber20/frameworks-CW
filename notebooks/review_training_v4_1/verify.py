"""Пересчёт по прогнозам, проверка разбиений и повтор инференса шести моделей."""
import os
os.environ.update(OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1")
import argparse
from collections import Counter
from pathlib import Path
from math import ceil
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, log_loss
from review_data import OUT, CASES, read, write, load, make_plan, ids, key, hash_file, noise


def check_prediction(y, pred, m):
    prob = np.asarray(pred["probabilities"])
    assert np.isfinite(prob).all() and (prob>=0).all() and (prob<=1).all()
    assert np.allclose(prob.sum(1), 1, atol=1e-6)
    guess = prob.argmax(1)
    assert guess.tolist() == pred["yhat"]
    assert confusion_matrix(y, guess).tolist() == m["confusion"]
    assert np.isclose(f1_score(y,guess,average="macro"),m["macro_f1"])
    assert np.allclose(f1_score(y,guess,average=None),list(m["f1_per_class"].values()))
    assert np.isclose(precision_score(y,guess,average="macro",zero_division=0),m["precision"])
    assert np.isclose(recall_score(y,guess,average="macro",zero_division=0),m["recall"])
    assert np.isclose(accuracy_score(y,guess),m["accuracy"])
    assert np.isclose(log_loss(y,prob/prob.sum(1,keepdims=True)),m["loss"],atol=1e-6)


def verify(models=False):
    data = load()
    plan = make_plan()
    assert read(OUT/"splits.json") == plan
    cfg = read(OUT/"config.json")
    execution = read(OUT/"execution.json")
    for k,h in execution["code_sha256"].items():
        assert hash_file(Path(__file__).parent/k) == h
    assert cfg["seed"] == 42 and cfg["init"] == "random" and cfg["checkpoint"] == "last"
    assert execution["config_sha256"] == hash_file(OUT/"config.json") and execution["runs"] == 36
    idx = {r["id"]:r for src in ("train","S","H") for r in data[src]}
    levels, changes = noise(data["test"])
    assert read(OUT/"noise_plan.json")["swaps"] == changes["swaps"]
    assert len(set(plan["runs"]["final"]["S"])) == 3000
    assert set(ids(data["train"])) - set(plan["excluded_from_train"]) == set(plan["runs"]["final"]["R"])
    assert len(plan["excluded_from_train"]) == 6
    checked = Counter()
    scored = repeated = differences = 0
    max_delta = 0.0
    if models:
        import torch
        from run import load_trained
        from bert_model import weight_id, encode, predict
        torch.set_num_threads(1)
    for name, part in plan["runs"].items():
        final = name == "final"
        evaluation = data["validation"] if final else [idx[i] for i in part["eval"]]
        if not final:
            checked.update(part["eval"])
        unseen = {key(r["text"]) for r in evaluation + data["validation"] + data["test"]}
        fit_ids = set(part["R"])
        assert set(part["C"]).issubset(part["S"]) and len(set(part["C"])) == len(part["H"]) == 156
        assert Counter(idx[i]["label"] for i in part["H"]) == Counter(idx[i]["label"] for i in part["C"])
        assert set(part["H"])==set(ids(data["H"]))
        assert set(part["S"])=={r["id"] for r in data["S"] if
             (r["source_id"] is None or r["source_id"] in fit_ids) and key(r["text"]) not in unseen}
        features, initial = set(), set()
        for case in CASES:
            obj = read(OUT/"runs"/f"{name}_{case}.json")
            assert obj["run"] == name and obj["case"] == case and obj["config_hash"] == execution["config_sha256"]
            train_ids = [i for k in case for i in part[k]]
            assert obj["n_train"] == len(set(train_ids)) == len(train_ids)
            assert unseen.isdisjoint(key(idx[i]["text"]) for i in train_ids)
            assert all(idx[i].get("source_id") in fit_ids or idx[i].get("source_id") is None for i in train_ids)
            assert obj["steps"] == ceil(len(train_ids)/cfg["batch_size"])*cfg["epochs"]
            assert len(obj["history"]) == cfg["epochs"]
            assert obj["trained_hash"] != obj["init_hash"]
            assert obj["predictions"]["ids"] == ids(evaluation)
            assert obj["predictions"]["y"] == [r["label"] for r in evaluation]
            assert obj["wall_s"] >= obj["updates_s"] > 0 and obj["peak_mib"] > 0
            if obj["device"].startswith("cuda"):
                assert obj["gpu_reserved_mib"] >= obj["gpu_peak_mib"] > 0
            features.add(obj["feature_hash"])
            initial.add(obj["init_hash"])
            check_prediction(obj["predictions"]["y"], obj["predictions"], obj["eval"])
            for metric in ("loss","accuracy","macro_f1"):
                assert np.isclose(obj["eval"][metric],obj["history"][-1]["eval_"+metric])
            scored += 1
            if not final:
                assert "test" not in obj
                continue
            assert obj["test_ids"] == ids(data["test"]) and obj["test_y"] == [r["label"] for r in data["test"]]
            assert obj["feature_hash"] == hash_file(OUT/"models"/f"{case}.tokenizer.json")
            if models:
                tok, model = load_trained(OUT/"models",case,cfg,torch.device("cpu"))
                assert weight_id(model)==obj["trained_hash"]
            for rate,texts in levels.items():
                pred = obj["test"][str(rate)]
                check_prediction(obj["test_y"],pred,pred["metrics"])
                scored += 1
                if models:
                    seq, _ = encode(tok,texts)
                    p = predict(model,seq,cfg["batch_size"])
                    repeated += len(p)
                    differences += int((p.argmax(1) != pred["yhat"]).sum())
                    max_delta = max(max_delta, float(np.max(np.abs(p-np.asarray(pred["probabilities"])))))
        assert len(features) == len(initial) == 1
    assert checked == Counter(plan["runs"]["final"]["R"])
    assert scored == 60
    info = dict(fits=36, checked_score_sets=scored, real_oof=len(checked), common_initializations=True,
                checked_predictions_cpu=repeated, different_labels=differences, max_probability_error=max_delta)
    if models:
        assert repeated == 14400 and differences == 0 and max_delta < 1e-4, info
        write(OUT/"verification.json",info)
    print(info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models",action="store_true")
    verify(ap.parse_args().models)
