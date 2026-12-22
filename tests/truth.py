"""표본 2장의 칸별 정답. 형식: 열 -> "타순 결과 가운데표시 타점타순(없으면 -)".
표본: anewgate/baseball-record-analyzer2 의 data/records/20230402-{A,B}.jpg (이미지는 여기 포함하지 않음)
이미지를 보고 옮긴 값이며, 기록지의 이닝별·누적 타수와 점수표에 모두 맞는지 test_game.py 가 확인한다.
"""
A = {
    1: ["1 walk left -", "2 out I -", "3 out II -", "4 walk left -", "5 strikeout III -"],
    2: ["6 error unearned -", "7 strikeout I -", "8 single unearned 2", "9 strikeout II -",
        "1 intentional_walk left -", "2 single left -", "3 out III -"],
    3: ["4 walk earned 8", "5 hit_by_pitch earned 9", "6 walk earned 1", "7 strikeout I -", "8 walk earned 1",
        "9 hit_by_pitch unearned -", "1 single earned 4", "2 walk earned 5", "3 fielders_choice earned 5"],
    4: ["4 walk left -", "5 single left -", "6 walk left -", "7 strikeout II -", "8 strikeout III -"],
    5: ["9 out I -", "1 walk earned 2", "2 out II -", "3 single earned 4", "4 single left -", "5 walk left -",
        "6 hit_by_pitch left -", "7 strikeout III -"],
    6: ["8 out I -", "9 single II -", "1 walk earned 2", "2 triple earned 3", "3 double earned 4",
        "4 double unearned -", "5 error III -"],
}
B = {
    1: ["1 walk earned 3", "2 out I -", "3 single left -", "4 out II -", "5 out III -"],
    2: ["6 single II -", "7 strikeout I -", "8 fielders_choice III -"],
    3: ["9 single earned 2", "1 single earned 4", "2 single earned 4", "3 walk earned 4", "4 double unearned 7",
        "5 single unearned 8", "6 hit_by_pitch I -", "7 fielders_choice unearned 1", "8 single unearned 2"],
    4: ["9 single left -", "1 out II -", "2 single left -", "3 out III -"],
    5: ["4 single left -", "5 single II -", "6 strikeout I -", "7 fielders_choice left -", "8 out III -"],
    6: ["9 out I -", "1 out II -", "2 error unearned 4", "3 single unearned -", "4 single unearned -",
        "5 error unearned -", "6 triple left -", "7 strikeout III -"],
}
LINE = {"A": [0, 2, 8, 2, 4], "B": [1, 0, 8, 0, 4]}
CUMULATIVE = {"A": {1: 3, 2: 9, 4: 15, 5: 20, 6: 26}, "B": {1: 4, 2: 7, 4: 18, 5: 23, 6: 31}}


def readings(sheet):
    out = []
    for col, rows in {"A": A, "B": B}[sheet].items():
        cells = {}
        for r in rows:
            slot, result, center, rbi = r.split()
            cells["r" + slot] = {"pa": True, "result": result, "center": center,
                                 "home": None if rbi == "-" else {"how": "rbi", "by": int(rbi)}}
        out.append((col, {"header": {"cumulative": CUMULATIVE[sheet].get(col)}, "cells": cells}))
    return out
