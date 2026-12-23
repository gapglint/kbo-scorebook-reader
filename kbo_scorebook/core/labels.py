"""모델이 읽는 항목과 라벨 형식. LLM·사람·모델의 판독이 모두 같은 형식을 쓴다.

칸 하나(cell): {"pa": bool, "result": str, "center": str|None, "second"|"third"|"home": None|{"how","by"},
              "unsure": [항목 이름]}
열 하나(reading): {"header": {...}, "cells": {"r1": cell, ...}}
기록지 하나(sheet 파일, JSON): {"version": 1, "image": "파일 이름", "labeler": "human|llm|model",
              "reviewed": bool, "columns": {"1": reading, ...},
              "pitches": {"열-타순": "B- B C S H"},          적은 순서대로. 뒤에 -는 주루 가로선, C는 투수 교체, ?가 있으면 쓰지 않는다
              "pitchers": [{"row": 0, "name": "…", "ip": 2, "third": 1, "batters": 22, "pitches": 85, …, "unsure": []}]}
unsure에 적힌 항목은 학습과 채점에서 뺀다. 확인을 마쳤으면 지운다.
"""
import json
from pathlib import Path

VERSION = 1
CENTER = ("none", "I", "II", "III", "earned", "unearned", "half", "left", "end", "sub")
# 단타·2루타·3루타는 모두 hit로 읽고 trace.py가 선을 보고 나눈다
RESULT = ("empty", "out", "strikeout", "hit", "home_run", "walk", "intentional_walk", "hit_by_pitch", "error",
          "fielders_choice", "sac_bunt", "sac_fly")
HOW = ("none", "advance", "rbi", "steal", "wild_pitch", "passed_ball", "balk", "error", "arrow", "out", "other")
BY = tuple(range(10))  # 0 = 숫자 없음
BASES = ("second", "third", "home")
NOT_PA = ("none", "end", "sub")
BY_HOW = ("advance", "rbi", "steal", "wild_pitch", "passed_ball", "balk")  # 타순 숫자가 붙는 종류


def targets(cell):
    """칸 라벨 -> 모델 출력 번호. 모르는 값은 None(학습에서 뺀다)."""
    def idx(names, v):
        return names.index(v) if v in names else None
    if not cell.get("pa"):
        return {"center": idx(CENTER, cell.get("center") or "none"), "result": 0,
                **{b: 0 for b in BASES}, **{b + "_by": None for b in BASES}}
    result = "hit" if cell.get("result") in ("single", "double", "triple") else cell.get("result")
    out = {"center": idx(CENTER, cell.get("center")), "result": idx(RESULT, result)}
    for b in BASES:
        m = cell.get(b) or {"how": "none"}
        out[b] = idx(HOW, m.get("how"))
        out[b + "_by"] = m.get("by") if m.get("how") in BY_HOW and m.get("by") in BY[1:] else None
    for name in cell.get("unsure") or []:  # 확실하지 않은 라벨은 배우지 않는다
        for k in (name, name + "_by"):
            if k in out:
                out[k] = None
    return out


def save_sheet(path, image, columns, labeler, reviewed=False, **more):
    Path(path).write_text(json.dumps({"version": VERSION, "image": Path(image).name, "labeler": labeler,
                                      "reviewed": reviewed, "columns": {str(c): r for c, r in columns}, **more},
                                     ensure_ascii=False, indent=1), encoding="utf-8")


def load_sheet(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if d.get("version") != VERSION:
        raise ValueError(f"{path}: 라벨 형식 버전 {d.get('version')} (필요 {VERSION})")
    return d
