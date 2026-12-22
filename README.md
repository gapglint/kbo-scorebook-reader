# kbo-scorebook-reader

KBO 방식으로 손으로 쓴 야구 기록지 사진을 읽어 이닝별 득점과 타순별 성적을 만든다.

1. **격자 찾기** (OpenCV): 이닝 열과 타순 행을 찾아 칸을 자른다. 해상도와 용지 양식에 맞춰 간격을 추정한다.
2. **판독** (비전 LLM): 열마다 한 번 호출한다. 응답은 `runs/cache/`에 저장해 같은 이미지는 다시 호출하지 않는다.
3. **조립과 검산** (순수 코드): 이닝당 3아웃, 타순 연결, 누적 타수, 점수표를 대조해 의심 가는 곳을 알려 준다. 값을 고치지는 않는다.

## 실행
```
pip install -r requirements.txt
export GEMINI_API_KEY=...            # --model claude-... 를 쓰면 ANTHROPIC_API_KEY
python -m kbo_scorebook 기록지.jpg --linescore 0,2,8,2,4 --json out.json
python -m kbo_scorebook 기록지.jpg --grid-only   # 격자만 확인, API 호출 없음
python -m unittest tests.test_game               # API 호출 없음
```

## 현재 정확도 (gemini-3.8-flash)
표본 2장, 75칸. 정답은 이미지를 보고 옮긴 뒤 기록지의 타수·득점 합계와 맞는지 확인했다.

| 항목 | 일치 |
|---|---|
| 아웃·득점·잔루 | 75/75 |
| 타석 결과 | 70/75 |
| 타점 준 타순 | 67/75 |
| 이닝별 득점 | 2/2장 |

프롬프트를 이 표본을 보며 고쳤으므로 다른 기록지에서는 더 낮을 수 있다. 자주 틀리는 것: 2루타·3루타 선, 땅볼 출루(`6-`)와 아웃 구분.

## 아직 안 되는 것
- 선수명, 선수 교체, 투수별 성적
- 타자일순에서 한 칸에 두 번 기록된 경우, 10번째 이후 타순

## 주의
기록지 이미지와 판독 결과에는 실명이 있을 수 있어 `.gitignore`로 제외했다. LLM에 보내는 것은 이닝 칸뿐이며 선수명 칸은 보내지 않는다.

## 출처
격자의 선 검출·기울기 보정은 [yasumorishima/baseball-scorebook-reader](https://github.com/yasumorishima/baseball-scorebook-reader)(MIT, `LICENSE.upstream`)를 바탕으로 했고, 열 단위로 LLM에 읽히는 구조도 참고했다.
