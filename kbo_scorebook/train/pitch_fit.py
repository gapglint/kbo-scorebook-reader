"""투구란 모델을 학습해 ONNX로 내보낸다. 회마다 칸을 새로 그린다.

  python -m kbo_scorebook.train.pitch_fit --out runs/pitches
"""
import argparse
import json
import time

import cv2
import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel

from ..predict import pitches as R
from . import net as N, real, pitch_net, pitch_synth

BATCH = 64


def _batch(seed):
    cv2.setNumThreads(1)
    r = np.random.default_rng(seed)
    cells = [pitch_synth.sample(r) for _ in range(BATCH)]
    t = [pitch_synth.target(m) for _, m in cells]
    return np.stack([x for x, _ in cells]), np.stack([h for h, _ in t]).astype(np.float16), np.stack([m for _, m in t]).astype(np.uint8)


def truth_text(marks):
    return " ".join(R.P.NAMES[m[0]] + ("-" if m[1] else "") for m in marks)


def check(path, seed, n=600):
    """새로 그린 칸에서 투구 순서를 통째로 맞힌 비율"""
    r = np.random.default_rng(seed)
    cells = [pitch_synth.sample(r) for _ in range(n)]
    maps = R.PitchModel(path).maps(np.stack([x for x, _ in cells]))
    got = [R.text(R.decode(R.peaks(m))) for m in maps]
    want = [truth_text(m) for _, m in cells]
    return {"순서와 가로선까지 일치": round(float(np.mean([a == b for a, b in zip(got, want)])), 3),
            "투구 순서 일치": round(float(np.mean([a.replace("-", "") == b.replace("-", "") for a, b in zip(got, want)])), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="확장자 없는 저장 경로")
    ap.add_argument("--base", help="이어서 학습할 모델(확장자 없는 경로)")
    ap.add_argument("--labels", help="검수한 라벨 폴더. --images와 함께 주면 실제 칸을 섞어 학습한다")
    ap.add_argument("--images")
    ap.add_argument("--picked", help="teach.py가 고른 실제 칸의 폴더. 라벨 대신 쓴다")
    ap.add_argument("--cells", type=int, default=160000)
    ap.add_argument("--share", type=float, default=real.SHARE, help="한 묶음에서 실제 칸의 비율")
    ap.add_argument("--rare", default="", help="더 자주 보여 줄 드문 기호. 예: BW,BF")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    rare = [R.P.NAMES.index(k) for k in a.rare.split(",") if k]
    cells, rng = [], np.random.default_rng(a.seed)
    if a.labels:
        cells = real.strips(a.labels, a.images)
        few = sum(any(m[0] in rare for m in q[1]) for q in cells)
        print(f"실제 칸 {len(cells)}개를 섞습니다" + (f"({a.rare}가 든 칸 {few}개)" if rare else ""), flush=True)
    if a.picked:
        from . import teach
        cells = teach.Picked(a.picked)
        print(f"실제 칸 {len(cells)}개를 섞습니다(어려운 칸 {len(cells.hard)}개를 절반)", flush=True)
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net, total, t0, losses = pitch_net.PitchNet(), a.cells // BATCH, time.time(), []
    if a.base:
        N.load_weights(net, a.base + ".npz")
    net.to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=total, pct_start=.1)
    ema = AveragedModel(net, multi_avg_fn=N.average, use_buffers=True)
    with N.workers(a.workers) as ex:
        queue, sent = [], 0
        for step in range(1, total + 1):
            while sent < total and len(queue) < 12:
                queue.append(ex.submit(_batch, (a.seed, sent)))
                sent += 1
            x, h, m = queue.pop(0).result()
            if a.picked:
                cells.mix(x, h, m, rng, a.share)
            elif cells:
                real.mix_pitches(x, h, m, cells, rng, a.share, rare)
            x = torch.from_numpy(x).to(device).float().div_(255).mul_(float(np.random.uniform(.8, 1.1))).clamp_(0, 1)
            loss = net.loss(x.to(memory_format=torch.channels_last), torch.from_numpy(h).to(device).float(), torch.from_numpy(m).to(device).float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            ema.update_parameters(net)
            losses.append(loss.item())
            if step % 100 == 0 or step == total:
                print(f"{step}/{total} loss {np.mean(losses[-100:]):.3f} {time.time() - t0:.0f}s", flush=True)
            if step % 300 == 0 or step == total:
                N.save_weights(ema.module, a.out + ".npz")
                pitch_net.export_onnx(ema.module.to("cpu"), a.out + ".onnx")
                ema.module.to(device).train()
    acc = check(a.out + ".onnx", (a.seed, 10**6))
    print("합성 검증:", acc)
    with open(a.out + ".json", "w", encoding="utf-8") as f:
        json.dump({"synthetic_cells": a.cells, "real_cells": len(cells), "synthetic_check": acc}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
