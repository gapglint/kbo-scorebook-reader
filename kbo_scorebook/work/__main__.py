"""폴더에 기록지를 넣고 돌린다. 같은 명령을 다시 돌리면 남은 일만 이어서 한다. 폴더를 적지 않으면 "작업"을 쓴다.

  python -m kbo_scorebook.work                           처음 한 번 돌리면 폴더가 생긴다. 작업/넣기 에 사진을 넣고 다시 돌린다
  python -m kbo_scorebook.work --ask-only           애매한 칸을 모은 그림을 만들고 질문을 화면에 적는다. 켜 둔 AI가 보고 답.txt를 쓴다
  python -m kbo_scorebook.work --ai claude          켜 둔 AI 없이 로그인된 CLI를 부른다(claude, codex, gemini 또는 직접 쓴 명령)
  python -m kbo_scorebook.work --ai claude --agents 8   많이 읽을 때. 읽는 동안 AI 8개가 바로 뒤따라 확인한다
  python -m kbo_scorebook.work --review             남은 칸을 사람이 화면에서 고른다
  python -m kbo_scorebook.work --sample 200         확정된 칸을 무작위로 뽑아 사람이 확인하고 실제로 틀린 비율을 잰다
  python -m kbo_scorebook.work --truth 정답.csv      정답을 아는 경기가 있으면 사람 대신 그것으로 채점하고 규칙을 확인한다
  python -m kbo_scorebook.work --teach 학습정답.csv --exam 채점폴더 --truth 채점정답.csv 학습폴더   기록이 있는 경기로 투구 모델을 더 가르친다
  python -m kbo_scorebook.work --left               검수할 것이 얼마나 쌓였는지 본다. 검수 화면을 켜지 않아도 쌓인다
  python -m kbo_scorebook.work --learn              고친 기록지로 추가 학습하고 나아졌으면 새 모델로 바꾼다
  python -m kbo_scorebook.work --clean              AI의 답을 받은 질문 그림을 지운다
  python -m kbo_scorebook.work --export             학습된 모델과 점수표만 모델공유.zip으로 묶는다
"""
import argparse
import glob
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

from .. import predict
from ..__main__ import roster
from ..train.label import IMAGES
from . import ask, awake, compare, learn, queue, read, result, review, sample, split, tidy, trust, truth
from .desk import Desk

MANY = 30
TOGETHER = 20, 100  # 사진을 이만큼(전체의 8분의 1, 이 범위 안에서) 읽을 때마다 AI에 맡긴다. 너무 적으면 그림에 빈자리가 많아 토큰이 더 든다


def several(ap, a, typed):
    """폴더를 하나씩 끝까지 돌린다. 한 폴더가 CPU를 모두 쓰므로 동시에 돌리지 않는다."""
    if a.sample or a.ask_only or a.learn or a.export or a.truth or a.teach:
        ap.error("이 일은 폴더 하나씩 하세요")
    rest, bad = [x for x in sys.argv[1:] if x not in typed], []
    awake.keep()
    everything = a.folder
    if a.review:  # 볼 것이 없는 폴더의 화면은 열지 않는다
        a.folder = [f for f in a.folder if (d := Desk(f, not a.no_rules)).waiting() or any(not (d.check / p.stem / "항목.json").exists() for p in d.photos())]
        if not a.folder:
            print("검수할 것이 없습니다")
    first = [["--read-first"]] if a.ai and a.per_hour else []  # AI가 천천히 가도 읽기는 기다리지 않는다
    for more in [*first, []]:
        for n, folder in enumerate(a.folder, 1):
            print(f"\n=== {'읽기 ' if more else ''}{n}/{len(a.folder)} {folder}", flush=True)
            if subprocess.run([sys.executable, "-m", "kbo_scorebook.work", *rest, *more, folder]).returncode and folder not in bad:
                bad.append(folder)
    if a.left or a.clean:
        return
    keep = [*(["--pitches"] if a.pitches else []), *(["--no-rules"] if a.no_rules else []), *(["--roster", a.roster] if a.roster else []), *(["--models", a.models] if a.models else [])]
    for f in everything:  # 뒤 폴더의 검수로 확인된 규칙을 앞 폴더의 결과에도 쓴다
        if f not in bad and Desk(f, not a.no_rules).stale():
            print(f"\n=== 결과 다시 쓰기 {f}", flush=True)
            if subprocess.run([sys.executable, "-m", "kbo_scorebook.work", *keep, f]).returncode:
                bad.append(f)
    place = Path(everything[0]).resolve().parent / "모은결과"
    result.gather(everything, place)
    print(f"\n모든 폴더의 요약과 투수별 투구수: {place}")
    if bad:
        raise SystemExit(f"\n끝까지 돌지 못한 폴더: {', '.join(bad)}. 같은 명령을 다시 돌리면 이어서 합니다")


def show(desk, a):
    """검수 화면을 열고 마칠 때까지 기다린다."""
    server = review.serve(desk, a.port, not a.no_browser)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    server.server_close()


def check_sample(a):
    desk = sample.Sample(a.folder)
    if review.running(desk.place, a.port, not a.no_browser):
        return
    if not desk.draw(a.sample):
        raise SystemExit("확정된 투구 칸이 없습니다. 기록지를 먼저 읽으세요")
    if any(q["human"] is None for q in desk.rows):
        show(desk, a)
    plain = Desk(a.folder, not a.no_rules)
    games = plain.games()
    for g in games if plain.stale() else plain.fixed():  # 표본에서 규칙이 틀린 것으로 드러나면 모두 다시 쓴다
        plain.settle(g)
    queue.save(plain.check / "쓴규칙.json", plain.proven())
    text = sample.report(desk.rows)
    (desk.out / "표본정확도.txt").write_text(text, encoding="utf-8")
    print("\n" + text + f"\n{desk.out / '표본정확도.txt'}")


def check_truth(a):
    desk = Desk(a.folder, not a.no_rules)
    known = truth.load(a.truth)
    queue.save(desk.check / "정답.json", known)
    desk = Desk(a.folder, not a.no_rules)
    games = desk.games()
    if not any(g in known["칸"] for g in games):
        raise SystemExit("정답 파일의 경기 이름과 같은 이름의 읽은 사진이 없습니다. 경기는 사진 파일 이름(확장자 제외)입니다")
    for g in games:
        desk.settle(g)
    queue.save(desk.check / "쓴규칙.json", desk.proven())
    text = truth.report(desk, games, known)
    (desk.out / "정답채점.txt").write_text(text, encoding="utf-8")
    print("\n" + text + f"\n{desk.out / '정답채점.txt'}")


def main():
    ap = argparse.ArgumentParser(prog="kbo_scorebook.work", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="*", default=["작업"], help="작업 폴더. 여럿이면 차례로 돌린다")
    ap.add_argument("--ai", help="claude, codex, gemini 또는 질문을 표준 입력으로 받는 명령. {image}는 그림 경로로 바뀐다")
    ap.add_argument("--second", metavar="AI", help="모델과 다르게 읽은 투구 칸을 크게 한 번 더 물을 AI(기본: 다시 묻지 않음). 다시 물은 답은 정답이나 검수로 확인된 종류에만 쓴다. 예: --ai claude --second codex")
    ap.add_argument("--once", action="store_true", help=argparse.SUPPRESS)  # 전에 쓰던 선택 항목. 지금은 기본이다
    ap.add_argument("--truth", metavar="정답.csv", help="정답을 아는 경기로 채점하고, 모델과 AI가 다를 때 누가 맞는지 사람 대신 센다. 열: 경기, 칸, 투구")
    ap.add_argument("--teach", metavar="학습정답.csv", help="투구 기록이 있는 경기로 투구 모델을 더 가르친다. --exam과 --truth로 채점할 폴더와 정답을 함께 준다")
    ap.add_argument("--exam", metavar="채점폴더", help="--teach에서 학습에 쓰지 않고 채점만 할 폴더")
    ap.add_argument("--agents", type=int, help="--ai로 동시에 부를 AI 수(기본: CPU 수의 3분의 1, 적어도 3). 많을수록 빠르고 사용 한도에 빨리 닿는다")
    ap.add_argument("--per-hour", type=int, help="AI를 한 시간에 이만큼만 부른다. 사진부터 모두 읽고, 사용 한도에 닿으면 쉬었다가 스스로 잇는다")
    ap.add_argument("--read-first", action="store_true", help="사진만 읽고 AI에 물을 칸을 잘라 둔다. 나중에 --ai로 다시 돌린다")
    ap.add_argument("--ai-names", action="store_true", help="투수 이름 칸도 AI에 보낸다(기본은 보내지 않음)")
    ap.add_argument("--ask-only", action="store_true", help="그림과 질문만 만든다. 켜 둔 AI가 직접 답할 때")
    ap.add_argument("--only", choices=list(ask.ASK), nargs="+", default=list(ask.ASK), help="AI에 물을 종류(기본: 모두). 나머지는 사람이 본다")
    ap.add_argument("--pitches", action="store_true", help="투구 종류만 읽는다. 타석 결과와 투수 기록표는 묻지 않아 빠르고 검수할 것도 적다")
    ap.add_argument("--review", action="store_true", help="검수 화면을 연다")
    ap.add_argument("--sample", type=int, nargs="?", const=200, help="확정된 투구 칸을 무작위로 뽑아(기본 200칸) 사람이 확인하고 실제로 틀린 비율을 잰다")
    ap.add_argument("--split", metavar="원본폴더", help="원본 폴더의 사진을 하위 폴더까지 찾아 작업폴더/묶음001, 묶음002, ...에 나눠 담는다. 원본은 그대로 둔다")
    ap.add_argument("--size", type=int, default=500, help="--split에서 묶음 하나에 담을 사진 수(기본 500)")
    ap.add_argument("--no-rules", action="store_true", help="검수로 확인된 규칙으로 정하지 않고, 모델과 AI가 다른 칸을 모두 사람이 본다")
    ap.add_argument("--left", action="store_true", help="검수할 것이 얼마나 쌓였는지만 본다")
    ap.add_argument("--learn", action="store_true", help="검수를 마친 기록지로 추가 학습한다")
    ap.add_argument("--clean", action="store_true", help="답을 받은 질문 그림만 지운다")
    ap.add_argument("--export", action="store_true", help="학습된 모델과 점수표만 압축한다")
    ap.add_argument("--quick", action="store_true", help="--learn이나 --teach가 끝까지 도는지만 본다")
    ap.add_argument("--roster", help="선수 명단(기본: 작업폴더/명단.txt)")
    ap.add_argument("--models", help="추가 학습한 모델 폴더(기본: 작업폴더/모델)")
    ap.add_argument("--jobs", type=int, help="동시에 읽을 사진 수(기본: CPU 수, 메모리가 적으면 그보다 적게)")
    ap.add_argument("--port", type=int, default=8765, help="검수 화면 주소의 번호")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    if a.split:
        if len(a.folder) > 1 or a.size < 1:
            ap.error("--split 원본폴더 작업폴더 처럼 쓰세요")
        boxes = split.split(a.split, a.folder[0], a.size)
        print(f"묶음 {len(boxes)}개: {Path(a.folder[0]) / '묶음001'} 부터. 모두 읽기: --pitches --ai claude \"{Path(a.folder[0]) / '묶음*'}\"")
        return
    typed = set(a.folder)
    a.folder = [x for f in a.folder for x in (sorted(p for p in glob.glob(f) if Path(p).is_dir()) if "*" in f else [f])]  # 윈도우는 *를 풀어 주지 않는다
    if not a.folder:
        raise SystemExit("맞는 폴더가 없습니다")
    if a.teach:
        if not (a.exam and a.truth):
            ap.error("--teach 학습정답.csv --exam 채점폴더 --truth 채점정답.csv 학습폴더 처럼 쓰세요")
        awake.keep()
        learn.tools()
        from ..train import teach
        teach.run(a.folder, a.teach, a.exam, a.truth, a.jobs or read.at_once(), a.quick)
        return
    if len(a.folder) > 1:
        return several(ap, a, typed)
    a.folder = a.folder[0]
    if a.sample:
        return check_sample(a)
    if a.truth:
        return check_truth(a)
    desk = Desk(a.folder, not a.no_rules)
    root, inbox, check, out = desk.root, desk.inbox, desk.check, desk.out
    if a.left:
        left = desk.waiting()
        new = [p.name for p in desk.photos() if not (check / p.stem / "항목.json").exists()]
        print(f"검수할 항목 {sum(left.values())}개" + "".join(f"\n  {g}: {n}개" for g, n in left.items()) + f"\n아직 읽지 않은 사진 {len(new)}장")
        kinds = Counter(k for _, items in desk.games().values() for q in items if q["human"] is None and queue.settled(q)[1] is None and (k := trust.sort(q)))
        if kinds or desk.table:
            print("모델과 AI가 다른 칸의 종류\n" + trust.report(desk.table, kinds))
        return
    if a.review and review.running(root, a.port, not a.no_browser):
        return
    names = roster(a.roster or (root / "명단.txt" if (root / "명단.txt").exists() else None))
    if a.learn:
        learn.run(root, names, a.quick)
        return
    if a.export:
        path, text = tidy.export(root, names)
        print(f"{text}\n{path.resolve()} ({path.stat().st_size / 1e6:.0f}MB)\n사진, 정답, 이름은 넣지 않았습니다. 올리거나 보내지 않았으니 직접 전달하세요")
    if a.clean:
        count, size, left = tidy.clean(root)
        print(f"질문 그림 {count}장을 지웠습니다({size / 1e6:.0f}MB)" + (f". 답이 없는 {left}장은 남겼습니다" if left else ""))
    if a.export or a.clean:
        return
    models = a.models or (root / "모델" if (root / "모델").is_dir() else None)
    if models:
        print("추가 학습한 모델 사용:", ", ".join(predict.use(models)))
    photos = desk.photos()
    inner = [p.name for p in inbox.iterdir() if p.is_dir()]
    if inner:
        print(f"넣기 안의 하위 폴더는 보지 않습니다: {', '.join(inner[:5])}. 사진을 넣기에 바로 넣거나 --split으로 나누세요")
    other = [p.name for p in inbox.iterdir() if p.is_file() and p.suffix.lower() not in (*IMAGES, ".txt") and not p.name.startswith(".")]
    if other:
        print(f"읽을 수 없는 파일: {', '.join(other)}. 사진 형식({' '.join(sorted(IMAGES))})으로 바꿔 넣으세요")
    if not photos:
        print(f"여기에 기록지 사진을 넣고 다시 돌리세요: {inbox.resolve()}")
        return
    if len({p.stem for p in photos}) < len(photos):
        raise SystemExit("확장자만 다른 같은 이름의 사진이 있습니다. 이름을 바꿔 주세요")
    awake.keep()
    mine, noted = predict.mark(), check / "모델.json"
    before = queue.load(noted) if noted.exists() else mine
    if before != mine and any(not (check / p.stem / "항목.json").exists() for p in photos) and any((check / p.stem / "항목.json").exists() for p in photos):
        print("주의: 이 폴더의 앞 사진들은 다른 모델로 읽었습니다. 새 사진만 지금 모델로 읽습니다. 모두 새 모델로 읽으려면 사진을 새 폴더에 넣으세요")
    if not noted.exists() or any(not (check / p.stem / "항목.json").exists() for p in photos):  # 읽을 것이 없으면 앞 모델의 표시를 둔다
        queue.save(noted, mine)
    desk.near()
    asks = check / "AI"
    asks.mkdir(parents=True, exist_ok=True)
    agents = a.agents or min(16, max(3, (os.cpu_count() or 1) // 3))
    crew = ask.Crew(a.ai, agents, per_hour=a.per_hour) if a.ai and not a.read_first else None

    def send(games, full=False):
        """읽기가 끝나기를 기다리지 않고 AI에 맡긴다."""
        crew.send(ask.build(asks, games, a.ai_names, a.only, full))

    failed, fresh, new = [], {}, 0
    for p, e in read.read_all([p for p in photos if not (check / p.stem / "항목.json").exists()], check, names, models, a.jobs,
                              (a.ai_names, tuple(a.only)) if a.ai or a.ask_only or a.read_first else None, desk.refs, a.pitches):
        if e:
            failed.append([p.stem, "읽지 못함", "", "", "", "", "", "", e])
            print(f"읽지 못함: {p.name}: {e}")
        elif crew:
            fresh[p.stem] = p, desk.items(p.stem)
            new += 1
            if new >= max(TOGETHER[0], min(TOGETHER[1], len(photos) // 8)):
                send(fresh, full=True)
                done, new = ask.asked(asks), 0
                fresh = {g: v for g, v in fresh.items() if any(q["id"] not in done for q in v[1])}  # 그림을 채우지 못해 미룬 것
    games = desk.games()

    def collect():
        ask.collect(asks, games)
        compare.refresh(desk, games, desk.refs)
        desk.learn(games)  # 이미 확인된 종류는 다시 묻지 않는다
        for g, (_, items) in games.items():
            queue.save(check / g / "항목.json", items)

    def wait(crew):
        if crew.work:
            print(f"AI에 묻는 중: 모두 {len(crew.work)}묶음, {agents}개씩 동시에", flush=True)
        for e in crew.finish():
            print(" 실패", e)
        collect()

    collect()
    if crew:
        send(games)
        wait(crew)
        again = ask.build(asks, games, again=True) if a.second and "투구" in a.only else []
        if again:
            print("모델과 다르게 읽은 투구 칸을 크게 한 번 더 묻습니다", flush=True)
            other = ask.Crew(a.second, agents, per_hour=a.per_hour) if a.second != a.ai else crew
            other.send(again)
            wait(other)
    elif a.ask_only:
        waiting = ask.build(asks, games, a.ai_names, a.only)
        if waiting:
            print(ask.question({k for _, k, _ in waiting}))
            for image, kind, n in waiting:
                print(f"{image}  [{kind}] #{n[0]}~#{n[-1]}")
            print(f"\n위 그림을 모두 본 뒤 답을 {asks / '답.txt'} 하나에 쓰고(있으면 이어 쓴다) 다시 돌리세요")
            return

    def wrap():
        """모든 경기의 결과를 새로 쓰고 요약한다."""
        lines = [desk.settle(g) for g in desk.games()]
        queue.save(check / "쓴규칙.json", desk.proven())
        result.summary(out, lines + failed)
        for q in lines if len(lines) <= MANY else ():  # 많으면 요약 파일로 본다
            print(f"{q[0]}: 투구 {q[3]} (투수별 {q[4]}) | 남은 항목 {q[7]}" + (f" | {q[8]}" if q[8] else ""))
        print(f"\n기록지 {len(lines)}장 | 확정: AI와 일치 {sum(q[5] for q in lines)}, 사람 {sum(q[6] for q in lines)}"
              f", 기존 기록과 일치 {sum(q[9] for q in lines)}, 검수로 확인된 규칙 {sum(q[11] for q in lines)}"
              f" | 검수할 항목 {sum(desk.waiting().values())}개\n결과: {out / '전체요약.csv'}")

    if desk.refs:
        lost = sorted(set(desk.refs) - {p.stem for p in photos})
        print(f"기존 기록 {len(desk.refs)}경기" + (f" | 사진이 없는 경기 {len(lost)}: {', '.join(lost[:5])}" if lost else ""))
    wrap()
    if a.review:
        show(desk, a)
        print("\n검수를 마쳤습니다")
        wrap()


if __name__ == "__main__":
    main()
