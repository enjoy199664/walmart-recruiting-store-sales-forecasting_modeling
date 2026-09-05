# Walmart Store Sales Forecasting

모든 매장마다 별개의 부서가 있으며, 부서마다 벌어들이는 주 매출이 다를 때, **매장 x 부서 x 날짜(주) 단위로 매출을 예측할 수 있는 모델을 만들 수 있는가?**

> 세부 EDA 과정, 매장·부서별 시계열 분석 전 과정, 파생변수 비교 실험 상세 결과는 [docs/DETAILED_ANALYSIS.md](docs/DETAILED_ANALYSIS.md) 참고

---

## 핵심 결과

| 실험 조건 | WMSE | RMSE |
|---|---|---|
| 파생변수 없음 (baseline) | 24,668,192.38 | 4,936.77 |
| 전체 파생변수 포함 | 9,782,328.55 | 3,068.52 |
| 최적 조합 (푸리에 대신 원본 날짜 범주형) | **9,583,431.82** | **3,037.10** |
| 최종 TimeSeriesSplit 튜닝 (fold 평균) | 61,057,170.63 | 7,017.33 |

- **자기상관 구조(lag_4, lag_52)가 예측 성능에 가장 크게 기여** — 이 변수를 제거하면 지표 감소폭이 가장 컸음
- 시간 순환성은 sin/cos 푸리에 변환보다 **원본 범주형(month, year, week)을 그대로 쓰는 편이 더 나은 성능**
- TimeSeriesSplit 기반 fold 튜닝 결과(WMAE)는 fold별 데이터량과 공휴일 분포 편차로 왜곡될 수 있어, **튜닝은 파라미터 탐색용으로만 쓰고 최종 모델은 전체 데이터로 재학습**하는 방식을 채택 (다만 라벨 없는 test 데이터 한계로 최종 성능은 미확인)
- 실시간 예측 API에서 lag/rolling처럼 과거 타깃값에 의존하는 피처를 어떻게 재현할지가 핵심 과제였고, **FeatureStore 패턴**(과거 이력을 별도 조회해 요청 시점 기준으로 계산)으로 해결

## 데이터

**Walmart Recruiting - Store Sales Forecasting** — [Kaggle 링크](https://www.kaggle.com/competitions/walmart-recruiting-store-sales-forecasting)

- 미국 45개 Walmart 매장의 부서별 주간 매출 데이터
- 관측 기간: 2010-02-05 ~ 2012-10-26 (train 기준)
- 평가지표(WMAE)는 슈퍼볼, 노동절, 추수감사절, 크리스마스가 포함된 주의 오차에 5배 가중치 부여

### 주요 변수

| 변수명 | 설명 | 단위 |
|---|---|---|
| weekly_sales | 매장·부서·주 매출 (타깃) | USD |
| isholiday | 4대 공휴일 포함 주 여부 | bool |
| temperature / fuel_price | 지역 평균 기온 / 유가 | °F / USD |
| markdown1~5 | 프로모션 마크다운 금액 (2011-11-04부터, 익명 처리) | USD |
| cpi / unemployment | 소비자 물가지수 / 지역 실업률 | - / % |
| type / size | 매장 유형(A/B/C) / 면적 | - / sqft |

변수 단위 구분: `temperature`, `fuel_price`, `markdown1~5`, `cpi`, `unemployment`는 매장×시간 단위, `weekly_sales`, `isholiday`는 매장×부서×시간 단위, `type`, `size`는 매장 단위.

## 사용 모델

**XGBoost** — 약하게 학습한 트리의 잔차를 다음 트리가 순차 학습하는 부스팅 방식. LightGBM과 달리 한 층(level)의 노드를 조건이 되는 한 전부 분할하는 level-wise 성장 방식.

## 분석 흐름

1. 원본 데이터(train, features, stores) 결측치 및 이상치 확인
2. 매장×부서×날짜 단위로 데이터 병합 (SQL)
3. 상위/하위 매출 매장·부서를 선별해 1차 EDA (39번 매장, 92번 부서 중심)
4. 연속형 변수들의 시계열 패턴(추세/계절성) 확인 → **허위상관 문제 발견**, 2차 분석으로 순수 변동량 비교 방식 전환
5. 매장×부서 조합 4종(상위매장×상위부서, 상위매장×하위부서, 하위매장×상위부서, 하위매장×하위부서)으로 3차 분석 확대 → 일반화 가능한 시계열 패턴 확인
6. 파생변수 후보군 설계 및 생성 (공휴일, 자기상관, 차분, 푸리에 변수 등)
7. 고정 파라미터 기준으로 파생변수 유무에 따른 성능(WMSE/RMSE) 비교 → 최종 파생변수 라인업 확정
8. XGBoost + Optuna로 TimeSeriesSplit 기반 하이퍼파라미터 튜닝
9. 튜닝된 파라미터로 전체 데이터를 재학습해 최종 배포 모델 생성
10. FastAPI + FeatureStore 패턴으로 API 서빙 아키텍처 구현 (weekly_sales 과거값 참조 문제 해결)
11. MLflow로 실험 기록 및 Model Registry 등록, Docker로 패키징

## 왜 1차 분석 결과를 그대로 신뢰하지 않았는가 — 허위상관 이슈

1차 분석에서 temperature, fuel_price, cpi, unemployment와 weekly_sales의 관계를 단순 상관관계로 확인했으나, 이 변수들 대부분이 **추세나 계절성을 갖고 있어** 같은 기간 동안 함께 오르내리는 허위상관(spurious correlation)일 가능성이 컸습니다. 예: cpi와 weekly_sales 둘 다 관측기간 내내 우상향해 겉보기엔 강한 양의 상관관계로 보이지만, 실제로는 "시간이 지나서 둘 다 올랐다"는 공통 원인 때문일 수 있습니다. 이를 확인하기 위해 2차 분석에서는 차분·계절차분으로 추세와 계절성을 제거한 순수 변동량 기준으로 재검증했습니다.

## API 구축 시 발생한 문제와 해결 — FeatureStore 패턴

가장 중요한 파생변수인 lag/rolling/expanding은 전 주(past week)의 weekly_sales 값을 필요로 하는데, 실제 API 배포 시점에는 타깃값을 입력으로 받을 수 없다는 문제가 있었습니다. 이를 해결하기 위해 과거 weekly_sales 이력 데이터를 Docker 이미지에 함께 포함시켜, 요청이 들어올 때마다 해당 매장·부서의 과거 값을 조회해 lag/rolling 값을 즉석에서 계산하는 방식(FeatureStore)을 택했습니다. 다만 이 방식은 이력 데이터가 최신 상태로 지속적으로 갱신되어야 한다는 한계가 있으며, 학습 데이터 범위를 벗어난 미래 시점의 거시경제 변수(cpi 등)에 대해서는 트리 모델의 예측 정확도가 떨어질 수 있습니다.

## API 사용법

`docker_deploy/app.py` 기준 입력 스키마와 매장별 `type`/`size` 조회표는 [docs/DETAILED_ANALYSIS.md](docs/DETAILED_ANALYSIS.md)에 정리되어 있습니다. 예측 대상 날짜는 테스트 데이터 마지막 날짜(2013-07-26) 다음 날인 **2013-07-27** 기준으로 입력해야 합니다.

## Docker로 실행하기

```bash
cd docker_deploy
docker build -t walmart-forecast .
docker run -p 8000:8000 walmart-forecast
```

## 프로젝트 구조

```
walmart-store-sales-forecasting/
├── README.md
├── requirements.txt
├── .gitignore
├── docs/
│   └── DETAILED_ANALYSIS.md      # 상세 EDA, 매장·부서별 시계열 분석, 파생변수 실험
├── 01_sql/
├── notebooks/
└── docker_deploy/
    ├── app.py
    ├── Dockerfile
    ├── feature_engineering.py
    ├── feature_store.py
    ├── requirements.txt
    ├── train.parquet              # FeatureStore용 과거 weekly_sales 이력
    └── docker_model/              # MLflow 모델 아티팩트
        ├── model.pkl
        ├── conda.yaml
        ├── python_env.yaml
        ├── MLmodel
        └── registered_model_meta
```
