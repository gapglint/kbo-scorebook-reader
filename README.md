# kbo-scorebook-reader

KBO 방식으로 손으로 쓴 야구 기록지 사진을 읽어 이닝별 득점과 타순별 성적을 만든다. 기본 모델이 들어 있어 API 키와 인터넷 없이 돌아간다.

```
kbo_scorebook/
  core/     격자 찾기, 장타 선, 조립과 검산, 칸 이미지(cells.py), 라벨 형식(labels.py)
  predict/  학습된 모델로 판독
  train/    합성 데이터, 초벌 라벨(LLM 또는 모델), 학습
  models/   기본 모델(.onnx 사용, .npz 추가 학습)과 성적표(.json)
```

## 읽기
```
pip install -r requirements.txt
python -m kbo_scorebook 기록지.jpg --linescore 0,2,8,2,4 --json out.json
python -m kbo_scorebook 기록지.jpg --model 우리모델.onnx
python -m kbo_scorebook 기록지.jpg --llm          # 비전 LLM으로 읽기. GEMINI_API_KEY 필요
```
칸마다 `unsure`에 확실하지 않은 항목이 적힌다. 검산은 의심 가는 곳을 알려 줄 뿐 값을 고치지 않는다.

## 자기 기록지로 추가 학습
```
pip install -r requirements-train.txt
python -m kbo_scorebook.train.label 사진폴더 라벨폴더 --by model   # 외부로 보내지 않음. --by llm 은 이닝 칸을 API로 보낸다
# 라벨을 사람이 고치고 "reviewed": true 로 바꾼다. 검수 전 라벨은 학습에 쓰지 않는다
python -m kbo_scorebook.train.fit --base kbo_scorebook/models/base --labels 라벨폴더 --images 사진폴더 --out models/ours
```
일부 기록지는 학습에서 빼 두고 새 모델이 정말 나아졌는지 비교한다. 칸이 아니라 기록지 단위로 나눠야 한다(같은 사람의 글씨가 양쪽에 섞이면 점수가 부풀려진다).

## 정확도
| 항목 | 기본 모델 | LLM(gemini-3.8-flash) |
|---|---|---|
| 타석 결과, 2023년 2장 | 71/75 | 73/75 |
| 아웃·득점·잔루, 2023년 2장 | 74/75 | 75/75 |
| 타점 준 타순, 2023년 2장 | 71/75 | 67/75 |
| 이닝별 득점, 2023년 2장 | 1/2장 | 2/2장 |
| 타석 결과, 2007년 1장 | 32/32 | 32/32 |
| 아웃·득점·잔루, 2007년 1장 | 32/32 | 32/32 |

- 기본 모델은 합성 칸 6만 개로만 학습했다. 표의 기록지는 학습에 쓰지 않았지만, 생성기와 LLM 프롬프트를 이 기록지를 보며 고쳤으므로 처음 보는 기록지에서는 더 낮을 수 있다.
- 칸마다 조금씩 밀어 다섯 번 읽어 평균 내고(`predict/model.py`), 야구 규칙에 맞는 조합 가운데 가장 그럴듯한 것을 고른다(`predict/rules.py`).
- 2023년 2장에서 결과나 가운데 표시를 틀린 5칸은 모두 `unsure`로 표시됐다(전체 75칸 중 30칸이 표시됨).
- 홈런·희생타·선수 교체 표시는 실제 표본이 없어 합성 칸으로만 확인했다.

## 용지
KBO와 아마추어에서 쓰는 갑지(초)·을지(말) 빈 용지 16장(12·15이닝, 볼카운트란 9~18%, 납작한 칸 포함)에서 이닝 열과 타순 행을 모두 찾는다. 여기에 합성 기록을 써 넣고 휴대폰 촬영(원근·조명·흐림)을 흉내 낸 32장에서도 모두 찾았다. 실제 휴대폰 사진으로는 아직 시험하지 못했다. 다른 양식은 빈 용지 이미지로 바로 시험할 수 있다(용지 이미지는 저장소에 넣지 않는다).
```
python -m kbo_scorebook.train.sheet 빈용지.png
```

## 아직 안 되는 것
- 선수명, 선수 교체, 투수별 성적
- 타자일순에서 한 칸에 두 번 기록된 경우, 10번째 이후 타순

## 시험
```
python -m unittest discover tests -t .        # API 호출 없음
python -m tests.score 표본폴더 [--llm]        # 표본 기록지는 저장소에 없다
```

## 주의
기록지 이미지와 판독 결과에는 실명이 있을 수 있어 `.gitignore`로 제외했다. LLM에 보내는 것은 이닝 칸뿐이며 선수명 칸은 보내지 않는다.

## 출처
격자의 선 검출·기울기 보정은 [yasumorishima/baseball-scorebook-reader](https://github.com/yasumorishima/baseball-scorebook-reader)(MIT, `LICENSE.upstream`)를 바탕으로 했고, 열 단위로 LLM에 읽히는 구조도 참고했다.
