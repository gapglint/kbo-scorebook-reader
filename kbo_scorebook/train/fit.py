"""기본 모델 학습과 추가 학습.

기본:  python -m kbo_scorebook.train.fit --out models/base
추가:  python -m kbo_scorebook.train.fit --base models/base --labels 라벨폴더 --images 사진폴더 --out models/ours
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ..core import cells, grid, labels
from . import net as N
from . import synth

IGNORE = -100


def _row(y):
    return [IGNORE if y[h] is None else y[h] for h in N.HEADS]


def _make(args):
    seed, n = args
    cells.cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    x, y = np.empty((n, 2, cells.SIZE, cells.SIZE), np.uint8), np.empty((n, len(N.HEADS)), np.int64)
    for i in range(n):
        x[i], t = synth.sample(rng)
        y[i] = _row(t)
    return x, y


def synthetic(n, seed, workers):
    x, y = np.empty((n, 2, cells.SIZE, cells.SIZE), np.uint8), np.empty((n, len(N.HEADS)), np.int64)
    jobs = [([seed, i], min(500, n - i)) for i in range(0, n, 500)]
    with ProcessPoolExecutor(workers) as ex:
        for (s, k), (a, b) in zip(jobs, ex.map(_make, jobs)):
            x[s[1]:s[1] + k], y[s[1]:s[1] + k] = a, b
    return x, y


def labelled(label_dir, image_dir, reviewed_only=True):
    """사람이 검수한 라벨만 쓴다. {기록지 이름: (입력, 정답)}"""
    out = {}
    for path in sorted(Path(label_dir).glob("*.json")):
        d = labels.load_sheet(path)
        if reviewed_only and not d["reviewed"]:
            print(f"건너뜀(검수 전): {path.name}")
            continue
        g = grid.detect(Path(image_dir) / d["image"])
        inputs, xs, ys = cells.cell_inputs(g), [], []
        for col, reading in d["columns"].items():
            for row in range(len(g.rows)):
                cell = reading["cells"].get(f"r{row + 1}")
                if cell is not None:
                    xs.append(inputs[int(col) - 1, row])
                    ys.append(_row(labels.targets(cell)))
        out[path.stem] = np.stack(xs), np.array(ys, np.int64)
    return out


def loss_fn(outs, y):
    return sum(F.cross_entropy(o, y[:, i], ignore_index=IGNORE, label_smoothing=.05)
               for i, o in enumerate(outs) if (y[:, i] != IGNORE).any())


def accuracy(net, x, y):
    net.eval()
    hit = np.zeros(len(N.HEADS))
    n = (y != IGNORE).sum(0)
    with torch.inference_mode():
        for i in range(0, len(x), 512):
            outs = net(torch.from_numpy(x[i:i + 512]).float() / 255)
            for h, o in enumerate(outs):
                hit[h] += (o.argmax(1).numpy() == y[i:i + 512, h]).sum()
    return {h: round(float(a / max(1, b)), 4) for h, a, b in zip(N.HEADS, hit, n)}


def train(net, x, y, epochs, lr, batch=128, extra=None, extra_share=.3):
    """extra: 실제 라벨. 한 묶음의 extra_share 만큼 섞어 합성 데이터에서 배운 것을 잊지 않게 한다."""
    net.to(memory_format=torch.channels_last)  # CPU에서 약 1.5배 빠르다
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=.01)
    steps = epochs * (len(x) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.15)
    rng, t0 = np.random.default_rng(0), time.time()
    for e in range(epochs):
        net.train()
        order, total = rng.permutation(len(x)), 0.0
        for i in range(len(x) // batch):
            k = np.sort(order[i * batch:(i + 1) * batch])
            bx, by = x[k], y[k]
            if extra is not None:
                j = rng.integers(len(extra[0]), size=int(batch * extra_share))
                bx, by = np.concatenate([bx[len(j):], extra[0][j]]), np.concatenate([by[len(j):], extra[1][j]])
            bx = torch.from_numpy(bx).float() / 255
            dx, dy = rng.integers(-5, 6, 2)
            bx = torch.roll(bx, (int(dx), int(dy)), (2, 3)) * float(rng.uniform(.8, 1.1))
            loss = loss_fn(net(bx.clamp(0, 1).to(memory_format=torch.channels_last)), torch.from_numpy(by))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        print(f"{e + 1}/{epochs} loss {total / (len(x) // batch):.3f} {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="확장자 없는 저장 경로")
    ap.add_argument("--base", help="추가 학습의 출발 모델(확장자 없는 경로)")
    ap.add_argument("--labels")
    ap.add_argument("--images")
    ap.add_argument("--synthetic", type=int, default=60000)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if bool(a.labels) != bool(a.images):
        ap.error("--labels와 --images는 함께 써야 합니다")
    torch.manual_seed(a.seed)
    net = N.CellNet()
    if a.base:
        N.load_weights(net, a.base + ".npz")
    x, y = synthetic(a.synthetic, a.seed, a.workers)
    vx, vy = synthetic(4000, a.seed + 10_000, a.workers)
    extra, real = None, {}
    if a.labels:
        real = labelled(a.labels, a.images)
        if not real:
            raise SystemExit("검수된 라벨이 없습니다")
        extra = tuple(np.concatenate(v) for v in zip(*real.values()))
    train(net, x, y, a.epochs, a.lr or (3e-4 if a.base else 3e-3), extra=extra)
    acc = accuracy(net, vx, vy)
    print("합성 검증:", acc)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    N.save_weights(net, a.out + ".npz")
    N.export_onnx(net, a.out + ".onnx")
    info = {"base": Path(a.base).name if a.base else None, "synthetic": a.synthetic, "epochs": a.epochs, "seed": a.seed,
            "real_sheets": len(real), "real_cells": 0 if extra is None else len(extra[0]), "synthetic_accuracy": acc}
    Path(a.out + ".json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
