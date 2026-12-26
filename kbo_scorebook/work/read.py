"""사진을 읽어 초벌 라벨과 물어볼 항목을 만든다. 여러 장이면 CPU 수만큼 동시에 읽는다."""
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from .. import predict
from ..core import grid, labels
from ..train.label import extra
from . import ask, compare, queue


def draft(path, out, names, asks=None, ref=None, only=False):
    """사진 하나를 읽어 초벌 라벨과 물어볼 항목을 만든다. asks: AI에 물을 것이면 (이름도 물을지, 종류들). ref: 이 경기의 기존 기록. only: 투구만 읽는다"""
    from ..predict import model
    out.mkdir(parents=True, exist_ok=True)
    g = grid.detect(path)
    got = model.read_sheet(g)
    labels.save_sheet(out / "초벌.json", path, [(c + 1, r) for c, r in got], "model", **extra(g, got, compare.names(ref) or names, only))
    d = labels.load_sheet(out / "초벌.json")
    items = queue.make(path.stem, d)
    if only:
        items = [q for q in items if q["kind"] == "투구"]
    if ref:
        compare.check(d, items, ref, more=True)
    if asks:
        ask.cut(out, g, items, *asks)
    queue.save(out / "항목.json", items)


def _alone(models):
    """일꾼 하나가 CPU 하나만 쓰게 한다. 사진을 여러 장 동시에 읽는 쪽이 한 장을 여럿이 나누는 것보다 빠르다."""
    import cv2
    from ..predict import text
    cv2.setNumThreads(1)
    text.THREADS = 1
    if models:
        predict.use(models)


def _try(*job):
    try:
        draft(*job)
    except grid.GridError as e:
        return str(e)


def _memory():
    """이 컴퓨터의 메모리(GB). 모르면 None"""
    try:
        if os.name == "nt":
            import ctypes
            kb = ctypes.c_ulonglong()
            return kb.value / 2 ** 20 if ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kb)) else None
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
    except (AttributeError, OSError, ValueError):
        return None


def at_once():
    """동시에 읽을 사진 수: CPU 수만큼. 하나에 1GB쯤 쓰므로 메모리가 적으면 줄인다. 윈도우는 61개를 넘기지 못한다."""
    memory = _memory()
    return max(1, min(os.cpu_count() or 1, 61, *([int(memory - 1)] if memory else [])))


def read_all(photos, check, names, models, jobs, asks=None, refs=None, only=False):
    """새 사진을 모두 읽는다. 읽은 것은 바로 저장하므로 멈췄다 다시 돌려도 이어서 한다. [(사진, 오류)]"""
    jobs = min(jobs or at_once(), 61, len(photos))
    if jobs <= 1:
        for p in photos:
            print(f"읽는 중: {p.name}", flush=True)
            yield p, _try(p, check / p.stem, names, asks, (refs or {}).get(p.stem), only)
        return
    start = time.time()
    print(f"사진 {len(photos)}장을 {jobs}장씩 동시에 읽는 중", flush=True)
    with ProcessPoolExecutor(jobs, multiprocessing.get_context("spawn"), _alone, (models,)) as pool:
        work = {pool.submit(_try, p, check / p.stem, names, asks, (refs or {}).get(p.stem), only): p for p in photos}
        for n, f in enumerate(as_completed(work), 1):
            yield work[f], f.result()
            if n % max(1, len(photos) // 20) == 0:
                print(f"  {n}/{len(photos)}장, {(time.time() - start) / 60:.0f}분 지남", flush=True)
