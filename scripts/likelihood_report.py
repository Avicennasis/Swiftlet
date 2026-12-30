#!/usr/bin/env python3
"""Scoring and report for scripts/likelihood_check.sh.

usage: likelihood_report.py score <text.ids> <off.logits> <on.logits> <out.npz>
       likelihood_report.py report <text.npz>...

score reads two dumps of float32 logits, one row per prompt token, and keeps
for every token the negative log-likelihood of the token that really comes
next, the top choice, and how far that choice leads the second one.

report prints Markdown tables: the paired difference (on minus off) over all
texts with a 95% interval, then per text. The interval comes from resampling
blocks of 64 tokens within each text, because neighbouring tokens are related.
"""
import os
import sys

import numpy as np


def log_softmax(x):
    x = x.astype(np.float64)
    x -= x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def score(ids_path, off_path, on_path, out_path):
    with open(ids_path) as f:
        ids = np.array([int(x) for x in f.read().split(",")])
    n = len(ids)
    off, on = (np.memmap(p, dtype=np.float32, mode="r") for p in (off_path, on_path))
    if len(off) != len(on) or len(off) % n or len(off) // n <= ids.max():
        sys.exit(f"{off_path} and {on_path} do not hold one row of logits for each of {n} tokens")
    off, on = off.reshape(n, -1), on.reshape(n, -1)

    rows = {k: [] for k in ("nll_off", "nll_on", "kl", "top_off", "top_on", "lead")}
    for i in range(0, n - 1, 32):
        j = min(i + 32, n - 1)
        a, b = log_softmax(off[i:j]), log_softmax(on[i:j])
        k, y = np.arange(j - i), ids[i + 1:j + 1]
        top2 = np.partition(a, -2, axis=1)[:, -2:]
        rows["nll_off"].append(-a[k, y])
        rows["nll_on"].append(-b[k, y])
        rows["kl"].append((np.exp(a) * (a - b)).sum(1))
        rows["top_off"].append(a.argmax(1))
        rows["top_on"].append(b.argmax(1))
        rows["lead"].append(top2[:, 1] - top2[:, 0])
    np.savez(out_path, next=ids[1:], **{k: np.concatenate(v) for k, v in rows.items()})


def report(paths):
    texts = {os.path.splitext(os.path.basename(p))[0]: dict(np.load(p)) for p in paths}
    for r in texts.values():
        r["diff"] = r["nll_on"] - r["nll_off"]
        r["changed"] = r["top_off"] != r["top_on"]
    every = {k: np.concatenate([r[k] for r in texts.values()]) for k in next(iter(texts.values()))}

    rng = np.random.default_rng(0)
    blocks = [np.array_split(r["diff"], max(1, len(r["diff"]) // 64)) for r in texts.values()]
    means = [np.concatenate([b[i] for b in blocks for i in rng.integers(0, len(b), len(b))]).mean()
             for _ in range(4000)]
    low, high = np.percentile(means, [2.5, 97.5])

    d, changed = every["diff"], every["changed"]
    print(f"| {len(d)} tokens | |\n|---|---|")
    print(f"| Mean negative log-likelihood, flag off | {every['nll_off'].mean():.4f} |")
    print(f"| Mean negative log-likelihood, flag on | {every['nll_on'].mean():.4f} |")
    print(f"| Difference (95% interval) | {d.mean():+.4f} ({low:+.4f} to {high:+.4f}) |")
    print(f"| Largest change for one token | {np.abs(d).max():.2f} |")
    print(f"| Top choice changed | {changed.sum()} tokens ({100 * changed.mean():.2f}%) |")
    if changed.any():
        print(f"| Its lead with the flag off, where it changed | median {np.median(every['lead'][changed]):.2f} |")
    hit = [100 * (every[k] == every["next"]).mean() for k in ("top_off", "top_on")]
    print(f"| Top choice was the real next token, off / on | {hit[0]:.2f}% / {hit[1]:.2f}% |")
    print(f"| Mean KL divergence, off to on | {every['kl'].mean():.6f} |")
    print("\n| Text | Tokens | Flag off | Flag on | Difference | Top choice changed |\n|---|---|---|---|---|---|")
    for name, r in texts.items():
        print(f"| {name} | {len(r['diff'])} | {r['nll_off'].mean():.4f} | {r['nll_on'].mean():.4f} "
              f"| {r['diff'].mean():+.4f} | {r['changed'].sum()} |")


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "score":
        score(*sys.argv[2:])
    elif len(sys.argv) > 2 and sys.argv[1] == "report":
        report(sys.argv[2:])
    else:
        sys.exit(__doc__)
