import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# ─────────────────────────────────────────────
# 1. 페이지 설정
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="AI 기반 예약 관리 및 오버부킹 전략 시스템",
    page_icon="🏨",
    layout="wide"
)

# ─────────────────────────────────────────────
# 2. CSS 스타일 (프리미엄 디자인)
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@300;400;500;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Noto Sans KR', sans-serif;
}

.main-header {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 40%, #0f3460 100%);
    padding: 2.5rem 2rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
    text-align: center;
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
}
.main-header h1 {
    color: #ffffff;
    font-size: 2rem;
    font-weight: 700;
    margin: 0.5rem 0 0.3rem 0;
    letter-spacing: -0.5px;
}
.main-header p {
    color: #a8c1e8;
    font-size: 1rem;
    margin: 0;
}
.main-header .logo {
    font-size: 3rem;
    margin-bottom: 0.5rem;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# 3. 모델 및 스케일러 로딩 (@st.cache_resource)
# ─────────────────────────────────────────────
@st.cache_resource
def load_model_and_scaler():
    """
    모델 및 전처리기(StandardScaler)를 로드하거나,
    실제 파일이 없거나 오류 발생 시 바로 실행 가능한 가상 모델/스케일러를 동적으로 생성합니다.
    """
    model_path = "hotel_model.pkl"
    scaler_path = "scaler.pkl"

    if os.path.exists(model_path) and os.path.exists(scaler_path):
        try:
            with open(model_path, "rb") as f:
                model = pickle.load(f)
            with open(scaler_path, "rb") as f:
                scaler = pickle.load(f)
            if 1 not in model.classes_:
                raise ValueError("정답 라벨이 0/1이 아닌 이전 모델입니다. retrain_model.py로 다시 학습해 주세요.")
            return model, scaler, "real"
        except Exception:
            pass

    # 가상 모델 및 스케일러 생성 (Fallback Logic)
    np.random.seed(42)
    dummy_X = np.array([
        [t, p, w]
        for t in np.linspace(0, 365, 10)
        for p in np.linspace(0, 500, 10)
        for w in range(8)
    ])
    dummy_y = (
        (dummy_X[:, 0] / 365) * 0.5 +
        (1 - dummy_X[:, 1] / 500) * 0.2 +
        (dummy_X[:, 2] / 7) * 0.1 +
        np.random.randn(len(dummy_X)) * 0.15 > 0.35
    ).astype(int)

    scaler = StandardScaler()
    dummy_X_scaled = scaler.fit_transform(dummy_X)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(dummy_X_scaled, dummy_y)

    return model, scaler, "dummy"

model, scaler, model_type = load_model_and_scaler()

# ─────────────────────────────────────────────
# 4. 메인 화면 헤더
# ─────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <div class="logo">🏨</div>
    <h1>AI 기반 예약 관리 및 오버부킹 전략 시스템</h1>
    <p>머신러닝 예측 모델을 활용하여 실시간 예약 취소 가능성을 평가하고 최적의 비즈니스 오버부킹 전략을 제안합니다.</p>
</div>
""", unsafe_allow_html=True)

if model_type == "dummy":
    st.caption("⚠️ 실제 모델 파일(hotel_model.pkl)이 없어 데모용 가상 모델로 실행 중입니다.")

# ─────────────────────────────────────────────
# 5. 사이드바 (고객 예약 정보 입력)
# ─────────────────────────────────────────────
st.sidebar.markdown("## 📋 고객 예약 정보 입력")
st.sidebar.markdown("---")

lead_time = st.sidebar.slider(
    "📅 리드 타임 (lead_time)",
    min_value=0,
    max_value=365,
    value=85,
    step=1,
    help="예약일부터 체크인 날짜까지 남은 일수 (단위: 일)"
)
st.sidebar.caption(f"현재 값: **{lead_time}일**")

st.sidebar.markdown("")

avg_price_per_room = st.sidebar.number_input(
    "💰 객실 평균 가격 (avg_price_per_room, $)",
    min_value=0.0,
    max_value=500.0,
    value=105.0,
    step=5.0,
    help="1박당 객실 평균 단가 (단위: 달러)"
)

st.sidebar.markdown("")

no_of_weekend_nights = st.sidebar.slider(
    "🌙 주말 숙박 일수 (no_of_weekend_nights)",
    min_value=0,
    max_value=7,
    value=2,
    step=1,
    help="주말(금, 토) 숙박 일수 (단위: 일)"
)
st.sidebar.caption(f"현재 값: **{no_of_weekend_nights}일**")

st.sidebar.markdown("---")
st.sidebar.info("📌 슬라이더와 입력창을 조절하면 우측 결과가 실시간으로 업데이트됩니다.")

# ─────────────────────────────────────────────
# 6. 실시간 예측 로직
# ─────────────────────────────────────────────
input_df = pd.DataFrame([{
    'lead_time': lead_time,
    'avg_price_per_room': avg_price_per_room,
    'no_of_weekend_nights': no_of_weekend_nights
}])

try:
    n_feat = scaler.n_features_in_ if hasattr(scaler, 'n_features_in_') else 3

    if n_feat == 3:
        scaled_input = scaler.transform(input_df)
        prob_cancel = float(model.predict_proba(scaled_input)[0][1])
    else:
        feature_names = scaler.feature_names_in_
        full_row = {col: 0.0 for col in feature_names}
        full_row['lead_time'] = lead_time
        full_row['avg_price_per_room'] = avg_price_per_room
        full_row['no_of_weekend_nights'] = no_of_weekend_nights
        full_df = pd.DataFrame([full_row])
        scaled_input = scaler.transform(full_df)
        prob_cancel = float(model.predict_proba(scaled_input)[0][1])
except Exception as e:
    st.error(f"예측 오류: {e}")
    prob_cancel = 0.5

prob_pct = prob_cancel * 100
AVG_CANCEL_RATE = 32.8

# ─────────────────────────────────────────────
# 7. 실시간 예측 결과 출력
# ─────────────────────────────────────────────
st.subheader("📊 실시간 취소 위험도 예측 결과")

col_metric, col_alert = st.columns([1, 2])

with col_metric:
    delta_val = prob_pct - AVG_CANCEL_RATE
    st.metric(
        label="예측 취소 확률 (Probability)",
        value=f"{prob_pct:.1f}%",
        delta=f"{delta_val:+.1f}% (평균 대비)",
        delta_color="inverse"
    )

with col_alert:
    st.markdown("<br>", unsafe_allow_html=True)
    if prob_pct < 30.0:
        st.success("🟢 **정상 (Safe Zone)**: 예약 취소 위험도가 낮습니다. (취소 확률 < 30%)")
    elif prob_pct <= 70.0:
        st.warning("🟡 **주의 (Warning Zone)**: 예약 취소 변동성이 존재합니다. (취소 확률 30% ~ 70%)")
    else:
        st.error("🔴 **위험 (High-Risk Zone)**: 예약 취소 위험도가 매우 높습니다. (취소 확률 > 70%)")

st.markdown("**취소 확률 게이지**")
st.progress(min(prob_cancel, 1.0))

# ─────────────────────────────────────────────
# 8. 오버부킹 전략 리포트 섹션
# ─────────────────────────────────────────────
st.markdown("---")
st.subheader("📋 비즈니스 권고 보고서 (Strategy Report)")

if prob_pct < 30.0:
    st.markdown("""
    #### 🟢 [정상 단계] 확정 예약 전략

    | 항목 | 내용 |
    |------|------|
    | **핵심 권고** | 확정 예약으로 간주. 추가 예약 받지 않음. 노쇼(No-show) 방지를 위한 리마인드 메일 발송 권장. |
    | **오버부킹 수준** | 적용 불필요 (0%) |
    | **권장 액션** | 체크인 3일 전 / 1일 전 리마인드 이메일·SMS 발송 |
    | **부가 수익 기회** | 조식 패키지, 룸 업그레이드 등 부가 서비스 마케팅 활용 |
    """)
elif prob_pct <= 70.0:
    st.markdown("""
    #### 🟡 [주의 단계] 유연한 오버부킹 전략

    | 항목 | 내용 |
    |------|------|
    | **핵심 권고** | 변동성 있음. 해당 객실 타입에 대해 5~10% 수준의 오버부킹 허용 검토 필요. |
    | **오버부킹 수준** | 5 ~ 10% 허용 |
    | **권장 액션** | 대기 예약자 명단(Waitlist) 확보 및 취소 수수료 정책 안내 |
    | **리스크 관리** | 인근 날짜 객실 가동률(Occupancy) 모니터링 병행 |
    """)
else:
    st.markdown("""
    #### 🔴 [위험 단계] 고위험군 방어 & 적극적 오버부킹 전략

    | 항목 | 내용 |
    |------|------|
    | **핵심 권고** | 취소 고위험군. 15% 이상의 오버부킹 전략 수립 권장 및 선결제 프로모션 제안. |
    | **오버부킹 수준** | 15% 이상 적용 권장 |
    | **권장 액션** | 선결제(Pre-payment) 할인 프로모션 제공으로 예약 확정 유도 |
    | **요금제 전환** | 비환불(Non-refundable) 요금제로의 전환 혜택 제안 |
    """)

# ─────────────────────────────────────────────
# 9. 시각화 피드백 (바 차트 비교)
# ─────────────────────────────────────────────
st.markdown("---")
st.subheader("📈 고객 데이터 vs 학습 데이터 평균 비교")
st.caption("현재 입력된 고객 예약 정보와 전체 학습 데이터의 평균값을 비교합니다.")

AVG_LEAD_TIME      = 85.0
AVG_PRICE          = 103.4
AVG_WEEKEND_NIGHTS = 0.81

comparison_df = pd.DataFrame({
    '지표 (Metric)': ['리드 타임 (일)', '객실 평균 가격 ($)', '주말 숙박 일수 (일)'],
    '현재 고객 입력값':      [float(lead_time), float(avg_price_per_room), float(no_of_weekend_nights)],
    '전체 학습 데이터 평균': [AVG_LEAD_TIME, AVG_PRICE, AVG_WEEKEND_NIGHTS]
}).set_index('지표 (Metric)')

col_chart, col_table = st.columns([2, 1])

with col_chart:
    st.bar_chart(comparison_df, height=350)

with col_table:
    st.markdown("##### 📌 수치 비교표")
    st.dataframe(comparison_df.style.format("{:.1f}"), use_container_width=True)

    st.markdown("##### 💡 인사이트")
    lead_diff  = lead_time - AVG_LEAD_TIME
    price_diff = avg_price_per_room - AVG_PRICE

    if lead_diff > 30:
        st.markdown(f"- 리드타임이 평균보다 **{lead_diff:.0f}일 길어** 취소 위험 ↑")
    elif lead_diff < -30:
        st.markdown(f"- 리드타임이 평균보다 **{abs(lead_diff):.0f}일 짧아** 취소 위험 ↓")
    else:
        st.markdown("- 리드타임이 평균과 **유사한 수준**")

    if price_diff > 50:
        st.markdown(f"- 객실 가격이 평균보다 **${price_diff:.0f} 높아** 가격 민감도 주의")
    elif price_diff < -30:
        st.markdown(f"- 객실 가격이 평균보다 **${abs(price_diff):.0f} 저렴**")
    else:
        st.markdown("- 객실 가격이 **평균 범위 내**")

# ─────────────────────────────────────────────
# 10. 푸터
# ─────────────────────────────────────────────
st.markdown("---")
st.caption("© 2024 Smart Hotel AI Strategy System | Developed for Hotel Revenue Management | Powered by Streamlit & Scikit-learn")
