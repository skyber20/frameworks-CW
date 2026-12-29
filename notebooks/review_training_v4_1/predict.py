"""Инференс одной сохранённой модели. Например, python predict.py R 'Куртка сидит отлично'."""
import argparse
import json
from review_data import OUT, LABELS, CASES, read, hash_file
from run import load_trained
from bert_model import encode, predict, weight_id
import torch


def classify(texts, case):
    cfg = read(OUT/"config.json")
    meta = read(OUT/"runs"/f"final_{case}.json")
    assert hash_file(OUT/"models"/f"{case}.tokenizer.json")==meta["feature_hash"]
    tok, model = load_trained(OUT/"models",case,cfg,torch.device("cpu"))
    assert weight_id(model)==meta["trained_hash"]
    seq, _ = encode(tok,texts)
    out = predict(model,seq,cfg["batch_size"])
    return [{"label":LABELS[p.argmax()], "scores":dict(zip(LABELS,p.tolist()))} for p in out]


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("case", choices=CASES)
    parser.add_argument("text",nargs="+")
    args=parser.parse_args()
    print(json.dumps(classify(args.text,args.case),ensure_ascii=False,indent=2))
