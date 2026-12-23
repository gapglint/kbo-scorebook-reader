"""사람이 판단하는 화면. 이 컴퓨터에서만 열린다(127.0.0.1)."""
import hashlib
import json
import secrets
import sys
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread
from urllib.parse import unquote

from ..core import grid, labels, pitcher_table
from ..predict.pitcher_table import TITLES
from . import crops, queue

RESULTS = {"out": "아웃", "strikeout": "삼진", "single": "1루타", "double": "2루타", "triple": "3루타", "home_run": "홈런", "walk": "볼넷",
           "intentional_walk": "고의4구", "hit_by_pitch": "몸에 맞는 공", "error": "실책", "fielders_choice": "야수선택", "sac_bunt": "희생번트",
           "sac_fly": "희생플라이", "interference": "타격방해", "strikeout_reached": "낫아웃 출루"}
CENTERS = {"I": "1아웃 I", "II": "2아웃 II", "III": "3아웃 III", "earned": "득점(자책)", "unearned": "득점(비자책)", "half": "득점(반만 칠한 원)",
           "left": "잔루", "none": "없음"}
HOWS = {"none": "없음", "advance": "진루 (한자)", "rbi": "타점 ○한자", "steal": "도루", "wild_pitch": "폭투", "passed_ball": "포일", "balk": "보크",
        "error": "실책", "arrow": "화살표", "out": "아웃", "other": "기타"}


def choices(field):
    if field == "result":
        return RESULTS
    if field == "center":
        return CENTERS
    if field in queue.MOVES:
        out = {}
        for k, v in HOWS.items():
            out[k] = v
            if k in labels.BY_HOW:
                out.update({f"{k} {n}": f"{v} {n}번" for n in range(1, 10)})
        return out
    return None


class Server(ThreadingHTTPServer):
    allow_reuse_address = sys.platform != "win32"  # 윈도우에서는 켜 두면 같은 번호로 두 번 켜진다


def mark(folder):
    """어느 작업 폴더의 화면인지 알아보는 표시"""
    return hashlib.sha256(str(Path(folder).resolve()).encode()).hexdigest()[:16]


def running(folder, port, show=True):
    """이 폴더의 검수 화면이 이미 켜져 있으면 그것을 연다. 두 번 켜면 서로의 답을 덮어쓴다."""
    address = f"http://127.0.0.1:{port}/"
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(address, timeout=2) as r:
            if r.headers.get("X-Review") != mark(folder):
                return False
    except OSError:
        return False
    print(f"검수 화면이 이미 켜져 있습니다: {address}")
    if show:
        webbrowser.open(address)
    return True


def serve(games, settle, folder, port=0, show=True):
    """games: {경기: (사진, 항목들)}. settle(경기): 답을 저장할 때마다 부른다. 화면에서 "검수 마치기"를 누르면 멈춘다."""
    token, lock, grids = secrets.token_urlsafe(16), Lock(), {}
    index = {q["id"]: (game, q) for game, (_, items) in games.items() for q in items}
    page = (Path(__file__).parent / "review.html").read_text(encoding="utf-8").replace("__TOKEN__", token)

    def picture(key):
        game, q = index[key]
        with lock:
            if game not in grids:
                g = grid.detect(games[game][0])
                grids[game] = g, pitcher_table.find(g)
            g, table = grids[game]
        import cv2
        return cv2.imencode(".png", crops.crop(g, q["kind"], q["key"], q["field"], table))[1].tobytes()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body, kind="application/json", code=200):
            self.send_response(code)
            self.send_header("Content-Type", kind + "; charset=utf-8" if kind.startswith(("text", "app")) else kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Review", mark(folder))
            self.end_headers()
            self.wfile.write(body)

        def allowed(self):
            """다른 웹페이지가 이 화면에 요청하지 못하게 한다."""
            host = self.headers.get("Host", "").rsplit(":", 1)[0]
            return host in ("127.0.0.1", "localhost") and (self.path == "/" or token in (self.headers.get("X-Token"), self.path.split("/")[-1]))

        def do_GET(self):
            if not self.allowed():
                return self.reply(b"{}", code=403)
            if self.path == "/":
                return self.reply(page.encode(), "text/html")
            if self.path == "/items":
                out = [{**q, "game": g, "title": queue.KOREAN.get(q["field"]) or TITLES[q["field"]], "choices": choices(q["field"])}
                       for g, q in index.values() if q["human"] is not None or queue.settled(q)[1] is None]
                return self.reply(json.dumps(out, ensure_ascii=False).encode())
            key = unquote(self.path[1:].rsplit("/", 1)[0]).removeprefix("image/")
            return self.reply(picture(key), "image/png") if key in index else self.reply(b"{}", code=404)

        def do_POST(self):
            size = int(self.headers.get("Content-Length", 0))
            if not self.allowed() or size > 10000:
                return self.reply(b"{}", code=403)
            if self.path == "/finish":
                self.reply(b"{}")
                Thread(target=self.server.shutdown).start()  # 이 요청 안에서 부르면 서로 기다린다
                return None
            v = json.loads(self.rfile.read(size))
            if v.get("id") not in index:
                return self.reply(b"{}", code=404)
            game, q = index[v["id"]]
            answer = queue.clean(q["field"], v["value"])
            if answer == queue.UNKNOWN and v["value"] != queue.UNKNOWN:
                return self.reply('{"error": "형식이 맞지 않습니다"}'.encode(), code=400)
            with lock:
                q["human"] = answer
                settle(game)
            return self.reply(json.dumps({"value": answer}, ensure_ascii=False).encode())

        def log_message(self, *_):
            pass
    try:
        server = Server(("127.0.0.1", port), Handler)
    except OSError:  # 다른 프로그램이 쓰는 번호
        server = Server(("127.0.0.1", 0), Handler)
    address = f"http://127.0.0.1:{server.server_port}/"
    print(f"검수 화면: {address}  (고르는 동안 이 창을 닫지 마세요. 다 고르면 화면에서 '검수 마치기')", flush=True)
    if show:
        webbrowser.open(address)
    return server
