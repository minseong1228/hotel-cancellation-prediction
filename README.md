# 호텔 예약 취소 예측 및 AI 대시보드

호텔 예약 데이터를 활용하여 **예약 취소 가능성을 예측하는 머신러닝 프로젝트**입니다.
예약 정보를 입력하면 머신러닝 모델을 통해 취소 확률을 계산하고, Streamlit 기반 대시보드에서 예측 결과를 확인할 수 있도록 구현했습니다.

## 프로젝트 소개

호텔 예약 데이터를 분석하여 예약 취소에 영향을 줄 수 있는 다양한 요소를 확인하고, 머신러닝을 활용해 예약 취소 여부를 예측했습니다.

또한 예측 모델을 Streamlit과 연결하여 사용자가 예약 정보를 직접 입력하고 **취소 확률과 위험도**를 확인할 수 있는 웹 대시보드를 구현했습니다.

### 주요 기능

호텔 예약 데이터 전처리 및 탐색적 데이터 분석
예약 취소 여부 예측 모델 구축
Random Forest 기반 분류 모델 적용
StandardScaler를 이용한 데이터 스케일링
예약 정보 입력을 통한 실시간 취소 확률 예측
예약 취소 위험도 시각화
What-If 시나리오를 통한 예약 조건 변화 비교
고객 페르소나 분류
배치 CSV 데이터 분석
Streamlit 기반 웹 대시보드 구현

## 사용 기술

| 분야               | 기술                               |
| ---------------- | -------------------------------- |
| Language         | Python                           |
| Data Analysis    | Pandas, NumPy                    |
| Visualization    | Plotly                           |
| Machine Learning | Scikit-learn                     |
| Model            | Random Forest Classifier         |
| Preprocessing    | StandardScaler, One-Hot Encoding |
| Web Dashboard    | Streamlit                        |
| Development      | Jupyter Notebook                 |

## 프로젝트 구조

```text
hotel-cancellation-prediction/
│
├── README.md
├── hotel_dashboard.py
├── app.py
├── app_advance.py
│
├── hotel_eda.ipynb
├── retrain_model.py
├── inspect_model.py
├── verify_notebook.py
├── fix_notebook.py
│
├── hotel_reservation.csv
└── scaler.pkl
```

`hotel_model.pkl`은 파일 크기 문제로 GitHub 저장소에서 제외하거나 Git LFS를 사용하는 것을 권장합니다.

## 데이터

호텔 예약 데이터를 기반으로 예약 취소 여부를 예측합니다.

주요 변수에는 다음과 같은 정보가 포함됩니다.

예약 리드타임
성인 및 어린이 인원
주말/평일 숙박 일수
객실 가격
식사 플랜
객실 타입
마켓 세그먼트
이전 취소 이력
이전 예약 이력
특별 요청 수
도착 날짜 및 계절 정보

Target 변수는 다음과 같이 처리했습니다.

```text
Canceled     → 1
Not_Canceled → 0
```

## 머신러닝

프로젝트에서는 `RandomForestClassifier`를 사용하여 예약 취소 여부를 분류했습니다.

전체적인 학습 과정은 다음과 같습니다.

```text
Raw Data
   ↓
데이터 전처리
   ↓
Booking ID 제거
   ↓
Target Encoding
   ↓
One-Hot Encoding
   ↓
StandardScaler
   ↓
Train / Test Split
   ↓
Random Forest
   ↓
예약 취소 확률 예측
```

모델 학습 및 재생성에는 `retrain_model.py`를 사용할 수 있습니다.

```bash
python retrain_model.py
```

### 모델 검증 결과

예약 번호를 제외하면 내용이 같은 예약이 10,275건(28%) 있습니다. 데이터를 무작위로 나누면 같은 내용의 예약이 학습과 테스트에 함께 들어가 성능이 높게 측정되므로, 세 가지 방법으로 비교했습니다.

| 평가 방법 | 정확도 | 취소 예약 재현율 |
| --- | ---: | ---: |
| 무작위 8:2 분할 | 90.5% | 82% |
| 같은 예약을 한쪽에만 둔 5-Fold 교차검증 | **85.1%** | **70%** |
| 과거 예약으로 학습, 이후 도착 예약으로 평가 | 83.9% | 63% |

모든 예약을 "취소 안 됨"으로 예측했을 때의 정확도는 약 67%입니다. 새로운 예약에 대한 성능은 **약 85%**로 보는 것이 적절합니다.

`app.py`와 `app_advance.py`는 일부 변수만 입력받고 나머지를 0으로 채우는 간이 버전이므로, 예측에는 `hotel_dashboard.py`를 사용하는 것을 권장합니다.

## Streamlit 대시보드

대시보드는 사용자가 예약 정보를 직접 입력하면 해당 예약의 취소 가능성을 계산하여 보여줍니다.

### 주요 화면

예약 취소 확률
예상 손실 금액
총 숙박 일수
취소 위험도
What-If 시나리오
고객 페르소나
예약 데이터 분석
배치 CSV 분석

### 실행 방법

먼저 필요한 라이브러리를 설치합니다.

```bash
pip install pandas numpy scikit-learn streamlit plotly
```

모델 파일은 저장소에 포함되어 있지 않으므로 먼저 생성합니다.

```bash
python retrain_model.py
```

그 다음 대시보드를 실행합니다.

```bash
streamlit run hotel_dashboard.py
```

브라우저에서 Streamlit 페이지가 실행되면 예약 정보를 입력하여 예측 결과를 확인할 수 있습니다.

## What-If 분석

예약 조건을 변경했을 때 취소 확률이 어떻게 달라지는지 비교할 수 있도록 What-If 기능을 구현했습니다.

예를 들어 다음과 같은 조건을 비교할 수 있습니다.

```text
현재 예약
   ↓
객실 가격 10% 할인
   ↓
선결제 조건 변경
   ↓
특별 요청 조건 변경
```

각 시나리오의 취소 확률을 비교하여 예약 조건 변화에 따른 결과를 확인할 수 있습니다.

## 고객 페르소나

예약 정보를 기반으로 고객의 예약 패턴을 분류하는 기능도 구현했습니다.

예시:

비즈니스 출장객
장기 휴양객
얼리버드 고객
가족 여행객

이를 통해 단순한 취소 여부 예측뿐만 아니라 고객 특성에 따른 예약 패턴도 확인할 수 있도록 구성했습니다.

## 프로젝트를 통해 배운 점

이번 프로젝트를 통해 단순히 머신러닝 모델을 학습시키는 것에서 끝나지 않고,

데이터 전처리 → 모델 학습 → 예측 → 시각화 → 웹 서비스 구현

까지 하나의 흐름으로 연결하는 과정을 경험했습니다.

특히 Python의 Pandas와 Scikit-learn을 활용한 데이터 처리 및 머신러닝 모델 구축과 Streamlit을 활용한 데이터 기반 웹 대시보드 구현 경험을 쌓을 수 있었습니다.

## 향후 개선 방향

*모델 성능 비교 및 하이퍼파라미터 튜닝
*XGBoost, LightGBM 등 다른 모델과 성능 비교
*SHAP을 활용한 모델 예측 설명 기능 추가
*실제 호텔 예약 시스템과 연동
*예약 취소 확률을 활용한 오버부킹 전략 고도화
*클라우드 환경에 대시보드 배포


## Project

**Hotel Reservation Cancellation Prediction**

Python / Machine Learning / Streamlit / Data Analysis
