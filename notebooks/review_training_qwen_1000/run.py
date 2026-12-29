"""Шесть вариантов × (пять фолдов + итог). Запуск на GPU, затем тест сохранённых моделей."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
os.environ.update(TOKENIZERS_PARALLELISM="false", CUBLAS_WORKSPACE_CONFIG=":4096:8", HF_HUB_OFFLINE="1")
import argparse
from datetime import datetime, timezone
import gc
import hashlib
from importlib.metadata import version
from pathlib import Path
import platform
import subprocess
import threading
import time

import numpy as np
import psutil
import torch
from tokenizers import Tokenizer
from safetensors.torch import save_file, load_file
from review_data import (OUT, SEED, LOCK, PILOT, CASES, load, read, write, make_plan, hash_file,
                         fingerprints, ids, noise, class_counts)
from bert_model import (ReviewBERT, encode, settings, init, weight_id, tokenizer_fit, learn,
                        sync, target, metrics, predict)

HERE = Path(__file__).resolve().parent
MIB = 1024 ** 2


def utc():
    return datetime.now(timezone.utc).isoformat()


def machine(device):
    packages = ["torch", "numpy", "transformers", "tokenizers", "huggingface-hub",
                "safetensors", "scipy", "scikit-learn", "psutil"]
    info = dict(python=platform.python_version(), os=platform.platform(), device=str(device),
                versions={p:version(p) for p in packages}, threads=torch.get_num_threads(),
                cpu_count=os.cpu_count(), start=utc(), cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), CUBLAS_WORKSPACE_CONFIG=os.environ["CUBLAS_WORKSPACE_CONFIG"])
    if device.type == "cuda":
        info.update(gpu=torch.cuda.get_device_name(device), vram_mib=torch.cuda.get_device_properties(device).total_memory/MIB,
                    capability=list(torch.cuda.get_device_capability(device)))
        try:
            info["driver"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return info


class Monitor:
    """RSS процесса каждые 20 мс. Для CUDA учитываем память тензоров и резерв аллокатора."""
    def __init__(self, device):
        self.device = device
        self.proc = psutil.Process()
        self.done = threading.Event()
        self.worker = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        while not self.done.wait(0.02):
            self.rss = max(self.rss, self.proc.memory_info().rss)

    def __enter__(self):
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)
        self.rss = self.start = self.proc.memory_info().rss
        self.worker.start()
        return self

    def __exit__(self, *args):
        sync(self.device)
        self.done.set()
        self.worker.join()
        self.rss = max(self.rss, self.proc.memory_info().rss)
        self.record = dict(peak_mib=self.rss/MIB, start_rss_mib=self.start/MIB,
                           gpu_peak_mib=0.0, gpu_reserved_mib=0.0)
        if self.device.type == "cuda":
            self.record.update(gpu_peak_mib=torch.cuda.max_memory_allocated(self.device)/MIB,
                               gpu_reserved_mib=torch.cuda.max_memory_reserved(self.device)/MIB)


def train_one(fold, case, data, plan, cfg, device):
    part = plan["runs"][fold]
    idx = {r["id"]:r for k in ("train","S","H") for r in data[k]}
    train = [idx[i] for code in case for i in part[code]]
    real = [idx[i] for i in part["R"]]
    check = data["validation"] if fold=="final" else [idx[i] for i in part["eval"]]
    assert ids(check) == part["eval"] and ids(train[:len(real)]) == ids(real)
    assert len(set(ids(train))) == len(train)
    y, yval = target(train), target(check)
    with Monitor(device) as monitor:
        start = time.perf_counter()
        tok = tokenizer_fit(real, cfg)
        vocab = tok.get_vocab_size()
        digest = hashlib.sha256(tok.to_str().encode()).hexdigest()
        seq, trimmed = encode(tok, [r["text"] for r in train])
        val, val_trim = encode(tok, [r["text"] for r in check])
        prep = time.perf_counter() - start
        model, hist, update, initial, p = learn(cfg, vocab, seq, y, val, yval, len(real), device)
        sync(device)
        wall = time.perf_counter()-start
    obj = dict(run=fold, case=case, n_train=len(train), n_eval=len(check),
               n_real_groups=part["n_real_groups"], n_manual_pages=plan["manual_pages"] if "H" in case else 0,
               counts=class_counts(train), features=vocab, feature_hash=digest, init_hash=initial,
               trained_hash=weight_id(model), config_hash=hash_file(OUT/"config.json"),
               parameters=sum(t.numel() for t in model.parameters()), steps=hist[-1]["steps"],
               train_truncated=trimmed, eval_truncated=val_trim, features_s=prep, updates_s=update,
               fit_s=prep+update, wall_s=wall, device=str(next(model.parameters()).device),
               history=hist, eval=metrics(yval,p), predictions=dict(ids=ids(check), y=yval.tolist(),
               yhat=p.argmax(axis=1).tolist(), probabilities=p.tolist()), **monitor.record)
    assert initial != obj["trained_hash"]
    if fold == "final":
        folder = OUT/"models"
        folder.mkdir(exist_ok=True, parents=True)
        save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},
                  str(folder/f"{case}.safetensors"), metadata={"case":case,"init":"random"})
        tok.save(str(folder/f"{case}.tokenizer.json"), pretty=False)
        assert digest == hash_file(folder/f"{case}.tokenizer.json")
    write(OUT/"runs"/f"{fold}_{case}.json", obj)
    print(f"{fold:7s} {case:3s} n={len(train)} F1(eval)={obj['eval']['macro_f1']:.4f} "
          f"updates={update:.2f}s GPU={obj['gpu_peak_mib']:.1f} MiB", flush=True)
    return digest, initial, obj["config_hash"]


def load_trained(folder, case, cfg, device):
    tok = Tokenizer.from_file(str(folder/f"{case}.tokenizer.json"))
    model = ReviewBERT(cfg, tok.get_vocab_size())
    model.load_state_dict(load_file(str(folder/f"{case}.safetensors")), strict=True)
    return tok, model.to(device).eval()


def test_all(test, cfg, device):
    levels, changes = noise(test, seed=cfg["noise_seed"])
    write(OUT/"noise_plan.json", changes)
    y = target(test)
    for case in CASES:
        path = OUT/"runs"/f"final_{case}.json"
        obj = read(path)
        tok, model = load_trained(OUT/"models",case,cfg,device)
        assert weight_id(model) == obj["trained_hash"]
        obj.update(test_ids=ids(test), test_y=y.tolist(), test={})
        for rate, strings in levels.items():
            seq, truncated = encode(tok, strings)
            prob = predict(model,seq,cfg["batch_size"])
            obj["test"][str(rate)] = dict(metrics=metrics(y,prob), yhat=prob.argmax(axis=1).tolist(),
                                          probabilities=prob.tolist(), truncated=truncated)
        write(path,obj)
        print(case, "test F1", round(obj["test"]["0"]["metrics"]["macro_f1"],5),flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    ap.add_argument("--check", action="store_true", help="Подготовка и одна эпоха без теста в отдельном каталоге")
    args = ap.parse_args()
    if args.check:
        assert os.environ.get("REVIEWS_TRAINING_OUT") and OUT.name != "reviews_training_v4_1"
    if (OUT/"execution.json").exists():
        raise FileExistsError("Серия сохранена. Для нового запуска укажите другой REVIEWS_TRAINING_OUT.")
    device = torch.device(args.device)
    assert device.type != "cuda" or torch.cuda.is_available(), "Для серии требуется GPU с CUDA"
    torch.set_num_threads(1)
    init(SEED)
    tic = time.perf_counter()
    info = machine(device)
    cfg = settings()
    plan = make_plan()
    data = load()
    if args.check:
        cfg["epochs"] = 1
    write(OUT/"environment.json",info)
    write(OUT/"splits.json",plan)
    write(OUT/"config.json",cfg)
    lock = hash_file(OUT/"config.json")
    code = {p.name:hash_file(p) for p in [LOCK,PILOT,HERE/"run.py",HERE/"review_data.py",HERE/"bert_model.py"]}
    print(info.get("gpu","CPU"),"mode",args.device,"config",lock,flush=True)
    # Разогрев общих библиотек до замеров. Случайная модель для разогрева не используется в серии.
    warm = ReviewBERT(cfg, cfg["vocab_limit"]).to(device)
    temp = torch.ones((cfg["batch_size"],32), dtype=torch.long,device=device)
    opt = torch.optim.AdamW(warm.parameters(),lr=cfg["learning_rate"],foreach=False)
    warm(temp).sum().backward()
    opt.step()
    sync(device)
    del warm, opt, temp
    if args.check:
        train_one("fold_1","R",data,plan,cfg,device)
        return
    for fold in plan["runs"]:
        matches = [train_one(fold,c,data,plan,cfg,device) for c in CASES]
        assert len(set(matches)) == 1 and matches[0][2] == lock
    finished = utc()
    # Единый тест после всех 36 обучений. По тесту не меняем ни веса, ни номер эпохи.
    test_all(data["test"], cfg, device)
    assert plan["inputs"] == fingerprints() and hash_file(OUT/"config.json") == lock
    write(OUT/"execution.json",dict(seed=SEED, config_sha256=lock, code_sha256=code, runs=36,
          trained_at=finished, completed=utc(), series_seconds=time.perf_counter()-tic))
    print("DONE 36", flush=True)


if __name__ == "__main__":
    main()
