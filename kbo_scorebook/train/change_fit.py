"""투수 교체선 모델을 학습해 ONNX로 내보낸다. python -m kbo_scorebook.train.change_fit --out runs/change"""
import argparse
import json
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel

from ..predict import pitches as R
from . import change_net, change_synth, net as N, real

BATCH = 64


def _batch(seed):
    cv2.setNumThreads(1)
    r = np.random.default_rng(seed)
    cells = []
    while len(cells) < BATCH:
        x, top, y = change_synth.sample(r)
        if top or y is not None or r.random() < .6:
            cells.append((x, top, change_synth.target(y)))
    x, top, mid = zip(*cells)
    return np.stack(x), np.array(top, np.float32), np.stack(mid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", help="이어서 학습할 모델(확장자 없는 경로)")
    ap.add_argument("--labels", help="검수한 라벨 폴더. --images와 함께 주면 실제 칸을 섞어 학습한다")
    ap.add_argument("--images")
    ap.add_argument("--cells", type=int, default=96000)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    cells, rng = [], np.random.default_rng(a.seed)
    if a.labels:
        cells = real.strips(a.labels, a.images)
        print(f"실제 칸 {len(cells)}개를 섞습니다", flush=True)
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    net, total, t0, losses = change_net.ChangeNet(), a.cells // BATCH, time.time(), []
    if a.base:
        N.load_weights(net, a.base + ".npz")
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=total, pct_start=.1)
    ema = AveragedModel(net, multi_avg_fn=N.average, use_buffers=True)
    with N.workers(a.workers) as ex:
        queue, sent = [], 0
        for step in range(1, total + 1):
            while sent < total and len(queue) < 12:
                queue.append(ex.submit(_batch, (a.seed, sent)))
                sent += 1
            x, top, mid = queue.pop(0).result()
            if cells:
                real.mix_change(x, top, mid, cells, rng)
            x = torch.from_numpy(x).float().div_(255)
            x[:, :2] = (x[:, :2] * torch.empty(len(x), 1, 1, 1).uniform_(.7, 1.15)).clamp_(0, 1)
            z = net(x)
            loss = (F.binary_cross_entropy_with_logits(z[:, 0], torch.from_numpy(top) * .96 + .02)
                    + F.cross_entropy(z[:, 1:], torch.from_numpy(mid), label_smoothing=.02))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            ema.update_parameters(net)
            losses.append(loss.item())
            if step % 100 == 0 or step == total:
                print(f"{step}/{total} loss {np.mean(losses[-100:]):.3f} {time.time() - t0:.0f}s", flush=True)
        test = list(ex.map(_batch, [(a.seed, 10**6 + i) for i in range(30)]))
    N.save_weights(ema.module, a.out + ".npz")
    change_net.export_onnx(ema.module, a.out + ".onnx")
    p, mid = R.ChangeModel(a.out + ".onnx").probs(np.concatenate([x for x, _, _ in test]))
    y, t = np.concatenate([y for _, y, _ in test]) > .5, np.concatenate([t for _, _, t in test])
    has, at = t[:, 0] < .5, (t[:, 1:] * (np.arange(t.shape[1] - 1) * 8 + 4)).sum(1)
    q = np.array([v for v, _ in mid])
    near = np.abs(np.array([v for _, v in mid]) - at) < 10
    share = lambda v: round(float(v.mean()), 4)
    acc = {"새 타자부터 교체": share(p[y] > .5), "잘못 찾음": share(p[~y] > .5), "타석 도중 교체": share(q[has] > .5),
           "자리까지 맞음": share((q[has] > .5) & near[has]), "도중 교체를 잘못 찾음": share(q[~has] > .5)}
    print("합성 검증:", acc)
    with open(a.out + ".json", "w", encoding="utf-8") as f:
        json.dump({"synthetic_cells": a.cells, "real_cells": len(cells), "synthetic_check": acc}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
