"""이름·숫자 판독 모델을 학습해 ONNX로 내보낸다. 손글씨 글꼴(.woff/.ttf)이 든 폴더가 필요하다.

  python -m kbo_scorebook.train.text_fit --fonts fonts/ --out runs/text
"""
import argparse
import json
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel

from ..core import text as T
from ..predict import text as R
from . import net as N, real, text_net, text_synth

BATCH = 128
_fonts = None


def _start(folder):
    global _fonts
    cv2.setNumThreads(1)
    _fonts = text_synth.Fonts(folder)


def _batch(seed):
    r = np.random.default_rng(seed)
    cells = [text_synth.sample(r, _fonts) for _ in range(BATCH)]
    return np.stack([x for x, _ in cells]), [s for _, s in cells]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fonts", required=True)
    ap.add_argument("--out", required=True, help="확장자 없는 저장 경로")
    ap.add_argument("--base")
    ap.add_argument("--labels", help="검수한 라벨 폴더. --images와 함께 주면 실제 칸을 섞어 학습한다")
    ap.add_argument("--images")
    ap.add_argument("--cells", type=int, default=400000)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    cells, rng = [], np.random.default_rng(a.seed)
    if a.labels:
        cells = real.words(a.labels, a.images)
        print(f"실제 칸 {len(cells)}개를 섞습니다", flush=True)
    torch.manual_seed(a.seed)
    torch.set_num_threads(3)
    net, total, t0, losses = text_net.TextNet(), a.cells // BATCH, time.time(), []
    if a.base:
        N.load_weights(net, a.base + ".npz")
    net.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=total, pct_start=.1)
    ema = AveragedModel(net, multi_avg_fn=N.average, use_buffers=True)
    with N.workers(a.workers, initializer=_start, initargs=(a.fonts,)) as ex:
        queue, sent = [], 0
        for step in range(1, total + 1):
            while sent < total and len(queue) < 10:
                queue.append(ex.submit(_batch, (a.seed, sent)))
                sent += 1
            x, words = queue.pop(0).result()
            if cells:
                real.mix_words(x, words, cells, rng)
            y = [T.encode(s) for s in words]
            z = net((torch.from_numpy(x)[:, None].float() / 255 * float(np.random.uniform(.8, 1.1))).to(memory_format=torch.channels_last))
            loss = F.ctc_loss(z.log_softmax(2).transpose(0, 1), torch.tensor([c for s in y for c in s]),
                              torch.full((len(y),), z.shape[1]), torch.tensor([len(s) for s in y]), zero_infinity=True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
            opt.step()
            sched.step()
            ema.update_parameters(net)
            losses.append(loss.item())
            if step % 100 == 0 or step == total:
                print(f"{step}/{total} loss {np.mean(losses[-100:]):.3f} {time.time() - t0:.0f}s", flush=True)
            if step % 500 == 0 or step == total:
                N.save_weights(ema.module, a.out + ".npz")
                text_net.export_onnx(ema.module, a.out + ".onnx")
                ema.module.train()
        x, words = zip(*ex.map(_batch, [(a.seed, 10**6 + i) for i in range(10)]))
    words = [s for w in words for s in w]
    logp = R.TextModel(a.out + ".onnx").logp(np.concatenate(x))
    hit = {k: [] for k in ("이름", "숫자")}
    for p, s in zip(logp, words):
        if s:
            digits = s[0] in T.DIGITS
            hit["숫자" if digits else "이름"].append((R.number(p)[0] if digits else R.name(p)[0]) == s)
    acc = {k: round(float(np.mean(v)), 3) for k, v in hit.items()}
    print("합성 검증:", acc)
    with open(a.out + ".json", "w", encoding="utf-8") as f:
        json.dump({"synthetic_cells": a.cells, "real_cells": len(cells), "synthetic_check": acc}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
