# V20 calibrated robust residual stack

## 목표와 기준선

V20은 실제 리더보드 **1026점**을 기록한 V19를 기준선으로 삼는다. V19의 모델과 피처를 다시 학습해 흔들지 않고, 이미 효과가 확인된 두 OOF expert의 전이 강도와 적용 기간을 함께 조정한다.

- baseline: V14 CatBoost 6개 + neural network 5개
- residual expert: 과거 시즌 OOF 오차를 학습한 CatBoost
- lookup expert: OOF 잔차의 계층형 Bayesian lookup
- 최종 예측: baseline + `residual_alpha × residual` + `lookup_alpha × lookup`

## 논문·방법 조사와 선택

- [TabR](https://arxiv.org/abs/2307.14338)는 대규모 표형 데이터에서 retrieval을 결합한다. 이를 모사해 count/투타손 기준 k-NN residual retrieval을 검증했지만 2024 blind fold에서 단독 이득이 약 `+2.35`, 기존 residual과 함께 쓸 때 추가 이득이 약 `+0.7`에 그쳐 제외했다.
- [Calibrated Ensembles Can Mitigate Accuracy Tradeoffs Under Distribution Shift](https://proceedings.mlr.press/v180/kumar22a.html)는 분포 이동에서 단일 모델보다 보정된 앙상블을 뒷받침한다. V20은 이 원칙에 따라 검증된 이질적 expert를 유지하고 강도를 시간 홀드아웃에서 공동 선택한다.
- [MixturePFN](https://openreview.net/forum?id=2fojNANZSv)는 mixture prior를 이용한 tabular foundation model이다. 학습 행 수 약 147만, 제출 ZIP의 독립 실행 제약과 현재 검증 자산을 고려하면 직접 적용 비용과 전이 위험이 커서 채택하지 않았다.
- [Multiaccuracy Under Distribution Shift](https://proceedings.mlr.press/v287/kapash25a.html)의 subgroup correction 관점은 계층형 lookup과 맞닿아 있다. 다만 더 세밀한 투수×count, 투수×base, 팀×손 보정을 동시에 더한 실험은 단순 계층보다 점수가 낮아 V19 구조를 유지했다.
- LightGBM residual expert와 V14 전용 신규 residual CatBoost도 검증했다. 각각 추가 이득이 약 `+0.8`, 기존 expert와 상관 `0.953` 수준이라 복잡도 대비 효과가 작아 제외했다.

## 시간 외삽 검증

모든 expert는 2023년까지의 OOF 정보만 사용하고 2024년 정규시즌을 blind fold로 평가했다. V19에서 사용한 설정과 V20 후보를 같은 기준으로 다시 계산했다.

| 설정 | month cutoff | residual alpha | lookup alpha | CatBoost component 대비 이득 |
|---|---:|---:|---:|---:|
| V19 재현 | 8 | 0.25 | 0.15 | +30.9253 |
| V20 추천 | 7 | 0.45 | 0.15 | **+42.0517** |
| V20 도전 | 7 | 0.50 | 0.15 | **+42.1431** |

V19의 로컬 이득 `+30.9253`은 V11 995.0706 대비 실제 리더보드 상승 `+30.93`과 거의 같았다. 같은 차이를 단순 외삽하면 V20 추천형은 약 **1037.1점**, 도전형은 약 **1037.2점**이다. 이는 유용한 경험적 신호지만 리더보드 점수를 보장하지 않는다.

## 최종 산출물

- 추천형: `submission_issue30_v20_recommended.zip` (`0.45`, `0.15`, 7월 cutoff)
- 도전형: `submission_issue30_v20_challenge.zip` (`0.50`, `0.15`, 7월 cutoff)

추천형은 최고점과 로컬 차이가 `0.092`점뿐인 대신 residual 강도를 낮춰 분포 이동 위험을 줄인다. 첫 제출은 추천형을 사용하고, 도전형은 제출 기회가 남을 때 비교한다. 현재 증거로는 1100점을 예상할 수 없으며, 1100을 위해서는 현재 correction의 약 세 배 규모인 새로운 외부 정보나 구조적 신호가 필요하다.
