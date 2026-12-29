"""Компактный BERT с нуля. Веса, словарь и сегментация не загружаются из внешних источников."""
import hashlib
import math
import random
import time
import numpy as np
import torch
from torch import nn
from transformers import BertConfig, BertModel
from review_data import SEED, LABELS, read, PILOT
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors, trainers


def target(rows):
    return np.asarray([r["label"] for r in rows], dtype=int)


def metrics(y, prob):
    pred = prob.argmax(axis=1)
    cm = np.bincount(y * 3 + pred, minlength=9).reshape(3, 3)
    tp = cm.diagonal()
    precision = tp / np.maximum(1, cm.sum(axis=0))
    recall = tp / np.maximum(1, cm.sum(axis=1))
    f1 = 2 * tp / np.maximum(1, cm.sum(axis=0) + cm.sum(axis=1))
    loss = -np.log(np.maximum(prob[np.arange(len(y)), y], 1e-15)).mean()
    return dict(loss=float(loss), accuracy=float(tp.sum() / len(y)), macro_f1=float(f1.mean()),
                precision=float(precision.mean()), recall=float(recall.mean()),
                f1_per_class=dict(zip(LABELS, f1.tolist())), confusion=cm.tolist())


def settings():
    # Результат ранее выполненного подбора только на validation. Веса не переносим.
    best = read(PILOT)["best"]
    rate, epochs = best["learning_rate"], best["epochs"]
    assert (rate, epochs) == (0.0005, 10)
    return dict(architecture="compact_bert_mean", init="random", seed=SEED,
                max_length=128, vocab_limit=4096, min_freq=2, normalization="NFC and lowercase",
                tokenizer="BPE fit only on R in each training split", pooling="mean over unpadded tokens",
                hidden=64, layers=2, heads=4, intermediate=128, dropout=0.1,
                optimizer="AdamW", learning_rate=rate, weight_decay=0.01, betas=[0.9, 0.999],
                eps=1e-8, gradient_clip=1.0, batch_size=64, epochs=epochs, schedule="constant",
                checkpoint="last", pilot_metric="macro_f1", outer_folds=5, control_seed=SEED,
                noise_seed=SEED, bootstrap_seed=SEED, bootstrap_repeats=5000, precision="FP32",
                attention="eager", deterministic=True, tf32=False, loss="cross_entropy")


def tokenizer_fit(rows, cfg):
    special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.normalizer = normalizers.Sequence([normalizers.NFC(), normalizers.Lowercase()])
    tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always")
    trainer = trainers.BpeTrainer(vocab_size=cfg["vocab_limit"], min_frequency=cfg["min_freq"],
                                  special_tokens=special, show_progress=False)
    tok.train_from_iterator((r["text"] for r in rows), trainer=trainer, length=len(rows))
    tok.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    tok.enable_truncation(max_length=cfg["max_length"])
    return tok


def encode(tok, texts):
    items = tok.encode_batch(texts)
    return [x.ids for x in items], sum(bool(x.overflowing) for x in items)


class ReviewBERT(nn.Module):
    def __init__(self, cfg, vocab_size):
        super().__init__()
        spec = BertConfig(vocab_size=vocab_size, hidden_size=cfg["hidden"], num_hidden_layers=cfg["layers"],
                          num_attention_heads=cfg["heads"], intermediate_size=cfg["intermediate"],
                          hidden_act="gelu", hidden_dropout_prob=cfg["dropout"],
                          attention_probs_dropout_prob=cfg["dropout"], max_position_embeddings=cfg["max_length"],
                          pad_token_id=0, type_vocab_size=1, initializer_range=0.02)
        spec._attn_implementation = cfg["attention"]
        self.encoder = BertModel(spec, add_pooling_layer=False)
        self.head = nn.Sequential(nn.Dropout(cfg["dropout"]), nn.Linear(cfg["hidden"], len(LABELS)))

    def forward(self, tokens):
        mask = tokens.ne(0)
        outputs = self.encoder(input_ids=tokens, attention_mask=mask).last_hidden_state
        pooled = (outputs * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        return self.head(pooled)


def init(seed):
    random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def weight_id(model):
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def batches(seqs, size, seed=None):
    # Перемешиваем строки и объединяем схожие длины для сокращения паддинга.
    order = list(range(len(seqs)))
    if seed is not None:
        rng = random.Random(seed)
        rng.shuffle(order)
    width = len(order) if seed is None else size*8
    parts = []
    for start in range(0, len(order), width):
        chunk = sorted(order[start:start+width], key=lambda i: len(seqs[i]))
        parts.extend(chunk[pos:pos+size] for pos in range(0, len(chunk), size))
    if seed is not None:
        rng.shuffle(parts)
    for indices in parts:
        maxlen = max(len(seqs[i]) for i in indices)
        tensor = torch.tensor([seqs[i] + [0]*(maxlen-len(seqs[i])) for i in indices], dtype=torch.long)
        yield indices, tensor


@torch.inference_mode()
def predict(model, seqs, size):
    device = next(model.parameters()).device
    model.eval()
    probs = np.zeros((len(seqs), 3), dtype=np.float64)
    for idx, x in batches(seqs, size):
        probs[idx] = torch.softmax(model(x.to(device)), 1).cpu().numpy()
    assert np.isfinite(probs).all() and np.allclose(probs.sum(axis=1), 1)
    return probs


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def learn(cfg, vocab, seqs, labels, validation, targets, nr, device):
    init(cfg["seed"])
    model = ReviewBERT(cfg, vocab)
    original = weight_id(model)
    model.to(device)
    assert next(model.parameters()).device.type == device.type
    assert all(p.requires_grad for p in model.parameters())
    assert set(labels) == set(range(3)) and len(labels) == len(seqs)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"],
                            betas=tuple(cfg["betas"]), eps=cfg["eps"], foreach=False)
    criterion = nn.CrossEntropyLoss()
    y = torch.as_tensor(labels, dtype=torch.long, device=device)
    history = []
    step = 0
    update_s = 0.0
    for epoch in range(1, cfg["epochs"]+1):
        sync(device)
        tick = time.perf_counter()
        model.train()
        for index, x in batches(seqs, cfg["batch_size"], cfg["seed"]+epoch):
            opt.zero_grad(set_to_none=True)
            logits = model(x.to(device))
            loss = criterion(logits, y[index])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"], error_if_nonfinite=True)
            opt.step()
            step += 1
        sync(device)
        update_s += time.perf_counter()-tick
        assert step == epoch*math.ceil(len(y)/cfg["batch_size"])
        if epoch == 1:
            assert original != weight_id(model)
        train_prob = predict(model, seqs, cfg["batch_size"])
        val_prob = predict(model, validation, cfg["batch_size"])
        record = dict(epoch=epoch, steps=step)
        for name, truth, prob in (("train", labels, train_prob), ("real", labels[:nr], train_prob[:nr]),
                                  ("eval", targets, val_prob)):
            sc = metrics(truth, prob)
            record.update({name+"_"+k: sc[k] for k in ("loss", "accuracy", "macro_f1")})
        history.append(record)
    return model, history, update_s, original, val_prob
