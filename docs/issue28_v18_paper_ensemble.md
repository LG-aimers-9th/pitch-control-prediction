# V18 논문 기반 이종 앙상블

## 채택 구조

V18은 검증된 V14의 6개 CatBoost + 5개 신경망 앙상블을 유지하고, V11에서
2023 데이터로 학습해 2024에 완전 OOF로 적용한 잔차 CatBoost를 세 번째 모델군으로
추가한다. 기존 모델을 교체하지 않고 서로 다른 귀납 편향을 가진 expert를 더한다.

## 논문 연결

- CatBoost의 ordered target statistics는 고카디널리티 범주형의 prediction shift와
  target leakage를 줄인다: Prokhorenkova et al., NeurIPS 2018.
- Deep Ensembles는 독립적으로 학습한 신경망의 평균이 단일 모델보다 보정과 분포
  변화 대응에 유리함을 보였다: Lakshminarayanan et al., NeurIPS 2017.
- TabM은 tabular MLP에서 parameter-efficient ensembling 자체가 강력한 성능원임을
  보였다: Gorishniy et al., 2024.
- 대규모 tabular benchmark는 트리와 신경망 어느 한쪽이 항상 우월하지 않음을
  보여 이종 모델 혼합의 근거가 된다: Grinsztajn et al., NeurIPS 2022.
- temperature scaling 연구를 참고해 사후 보정은 자유도가 큰 isotonic 대신 고정
  로짓 offset을 유지한다: Guo et al., ICML 2017.

## 검증

- 기준: V14 CatBoost component, production과 동일한 blind calibration.
- 잔차 expert 학습: 2023까지.
- 검증: 2024 전체 R리그. 2024 라벨은 잔차 모델 학습에 사용하지 않는다.
- alpha 0.25 / 8월 gate는 기준 대비 약 +25.2점, alpha 0.50 / 7월 gate는 약 +35.8점이다.
- 추천 ZIP은 전이 위험을 줄이기 위해 alpha 0.25를 사용한다.
- 공격형 ZIP은 alpha 0.50과 7월 gate를 사용한다.

## 제외

- V16 NN: 실제 점수 989.8607034426으로 하락.
- no-ID CatBoost: 네 시간 fold에서 이겼지만 실제 점수 하락.
- isotonic 및 R/F offset: 과거 실제 제출 또는 nested 검증에서 실패.
- TabPFN: 현재 데이터 규모가 공개 모델의 실용 범위를 크게 넘고 제출 환경 의존성이 큼.
