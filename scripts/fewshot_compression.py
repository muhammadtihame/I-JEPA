"""Few-shot probe and weight compression test (2026-12-30).

Needs a trained checkpoint (JEPA_CKPT), CIFAR-10 python batches in
data/cifar-10-batches-py/, torch and scikit-learn. See README section
"How small can it go?" for measured results and limits.
"""

import json
import os
import pickle
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "src")
from jepa_lite.models.encoder import ViTEncoder  # noqa: E402

BASE = "data/cifar-10-batches-py/"  # CIFAR-10 python batches


def load(name):
    with open(BASE + name, "rb") as f:
        d = pickle.load(f, encoding="bytes")
    return d[b"data"].reshape(-1, 3, 32, 32), np.array(d[b"labels"])


Xtr, ytr = [], []
for i in range(1, 6):
    x, y = load(f"data_batch_{i}")
    Xtr.append(x)
    ytr.append(y)
Xtr = np.concatenate(Xtr)
ytr = np.concatenate(ytr)
Xte, yte = load("test_batch")
mean = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32).reshape(1, 3, 1, 1)
std = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32).reshape(1, 3, 1, 1)


def norm(X):
    return torch.from_numpy(((X.astype(np.float32) / 255.0) - mean) / std)


CKPT = os.environ.get("JEPA_CKPT", "runs/full-normal-vicreg-s7/checkpoints/latest.pt")
ck = torch.load(CKPT, map_location="cpu", weights_only=False)


def make(state=None, seed=0):
    torch.manual_seed(seed)
    m = ViTEncoder(image_size=32, patch_size=4, embed_dim=128, depth=4, num_heads=4)
    if state:
        m.load_state_dict(state)
    m.eval()
    return m


@torch.no_grad()
def feats(model, X, bs=256):
    out = []
    for i in range(0, len(X), bs):
        out.append(model.encode_pooled(norm(X[i : i + bs])).numpy())
    return np.concatenate(out)


def probe(Ftr, Fte, n_per, seed, labels=None):
    labels = ytr if labels is None else labels
    rng = np.random.default_rng(seed)
    idx = []
    for c in range(10):
        idx.extend(rng.choice(np.where(labels == c)[0], size=n_per, replace=False))
    idx = np.array(idx)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
    clf.fit(Ftr[idx], labels[idx])
    return clf.score(Fte, yte) * 100


def quantize_state(state, bits):
    # Per-tensor symmetric fake-quant for 2D+ weights.
    # Biases and norms are kept fp16 in the size calculation.
    out = {}
    for k, v in state.items():
        if v.ndim >= 2 and bits == 1:
            out[k] = torch.sign(v) * v.abs().mean()
        elif v.ndim >= 2:
            q = 2 ** (bits - 1) - 1
            s = v.abs().max() / q
            out[k] = torch.round(v / s).clamp(-q, q) * s if s > 0 else v
        else:
            out[k] = v
    return out


def size_bytes(state, bits):
    total = 0
    for v in state.values():
        if v.ndim >= 2:
            total += int(np.ceil(v.numel() * bits / 8)) + 4  # scale fp32
        else:
            total += v.numel() * 2  # fp16
    return total


results = {}
trained = make(ck["target_encoder_state"])
print("encoder params", sum(p.numel() for p in trained.parameters()))
if os.path.exists("wild-feats.npz"):
    d = np.load("wild-feats.npz")
    Ftr, Fte = d["Ftr"], d["Fte"]
else:
    Ftr = feats(trained, Xtr)
    Fte = feats(trained, Xte)
    np.savez_compressed("wild-feats.npz", Ftr=Ftr, Fte=Fte)
for n in [1, 5, 10, 25, 100, 500]:
    accs = [probe(Ftr, Fte, n, s) for s in range(5)]
    results[f"fewshot_{n}_per_class"] = {
        "mean": float(np.mean(accs)),
        "std": float(np.std(accs)),
        "runs": accs,
    }
    print(n, results[f"fewshot_{n}_per_class"])
# Full probe, sklearn.
clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
clf.fit(Ftr, ytr)
results["full_50k_probe_pct"] = clf.score(Fte, yte) * 100
print("full", results["full_50k_probe_pct"])
# Random control few-shot.
rand = make(seed=123)
Rtr = feats(rand, Xtr[:10000])
Rte = feats(rand, Xte)
for n in [10, 100]:
    accs = [probe(Rtr, Rte, n, s, ytr[:10000]) for s in range(5)]
    results[f"random_fewshot_{n}"] = {
        "mean": float(np.mean(accs)),
        "std": float(np.std(accs)),
    }
    print("random", n, results[f"random_fewshot_{n}"])
# Compression: quantize encoder, probe on quantized features.
for bits in [8, 4, 2, 1]:
    qm = make(quantize_state(ck["target_encoder_state"], bits))
    Qtr = feats(qm, Xtr[:10000])
    Qte = feats(qm, Xte)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
    clf.fit(Qtr, ytr[:10000])
    acc = clf.score(Qte, yte) * 100
    acc10 = np.mean([probe(Qtr, Qte, 10, s, ytr[:10000]) for s in range(5)])
    results[f"quant_{bits}bit"] = {
        "bytes": size_bytes(ck["target_encoder_state"], bits),
        "full_probe_pct": acc,
        "fewshot10_mean": float(acc10),
    }
    print(bits, results[f"quant_{bits}bit"])
clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
clf.fit(Ftr[:10000], ytr[:10000])
results["fp32_10k_probe_pct"] = clf.score(Fte, yte) * 100
print("fp32_10k", results["fp32_10k_probe_pct"])
results["encoder_params"] = int(sum(p.numel() for p in trained.parameters()))
results["fp32_bytes"] = results["encoder_params"] * 4
with open("wild-results.json", "w") as f:
    json.dump(results, f, indent=2)
print(json.dumps(results, indent=2))
