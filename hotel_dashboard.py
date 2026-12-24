"""
스마트 호텔 대시보드 — hotel_dashboard.py
AI 기반 예약 관리 및 오버부킹 전략 시스템

실행 방법:
    python -m streamlit run hotel_dashboard.py
    또는
    C:\\Users\\dlals\\AppData\\Roaming\\Python\\Python312\\Scripts\\streamlit.exe run hotel_dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
from pathlib import Path

# ─────────────────────────────────────────────
# 페이지 기본 설정
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="스마트 호텔 대시보드 | AI 예약 전략 시스템",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# 커스텀 CSS (다크 럭셔리 테마)
# ─────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@300;400;500;700;900&display=swap');

    html, body, [class*="css"] { font-family: 'Noto Sans KR', sans-serif; }

    .stApp {
        background: linear-gradient(135deg, #060d1a 0%, #0d1b2e 50%, #060d1a 100%);
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1b2e 0%, #111e35 100%);
        border-right: 1px solid rgba(99,102,241,0.25);
    }
    section[data-testid="stSidebar"] * { color: #cbd5e1 !important; }
    section[data-testid="stSidebar"] .stSlider label,
    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] .stNumberInput label { color: #94a3b8 !important; }

    /* 헤더 배너 */
    .hotel-header {
        background: linear-gradient(135deg, #0f2348 0%, #1a1060 50%, #0f2348 100%);
        border: 1px solid rgba(99,102,241,0.35);
        border-radius: 18px;
        padding: 36px 44px;
        margin-bottom: 28px;
        position: relative;
        overflow: hidden;
    }
    .hotel-header::before {
        content: '';
        position: absolute;
        inset: 0;
        background: radial-gradient(ellipse at 30% 50%, rgba(99,102,241,0.1) 0%, transparent 65%);
        pointer-events: none;
    }
    .hotel-header h1 {
        font-size: 2rem; font-weight: 900; color: #f1f5f9;
        margin: 8px 0 6px 0; letter-spacing: -0.5px;
    }
    .hotel-header .subtitle { color: #94a3b8; font-size: 0.9rem; margin: 0; }
    .hotel-header .logo { font-size: 3rem; margin-bottom: 6px; }

    /* 섹션 제목 */
    .section-title {
        font-size: 0.72rem; font-weight: 700; color: #6366f1;
        text-transform: uppercase; letter-spacing: 1.8px;
        margin: 22px 0 8px 0;
        padding-bottom: 5px;
        border-bottom: 1px solid rgba(99,102,241,0.25);
    }

    /* 카드 */
    .card {
        background: rgba(255,255,255,0.035);
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 14px; padding: 22px 24px; margin-bottom: 16px;
    }
    .card-title {
        font-size: 0.72rem; font-weight: 700; color: #6366f1;
        text-transform: uppercase; letter-spacing: 1.5px; margin-bottom: 14px;
    }

    /* 위험도 배지 */
    .badge-safe {
        display:inline-block; background: rgba(16,185,129,0.15);
        border: 1px solid #10b981; color: #6ee7b7;
        padding: 5px 16px; border-radius: 999px;
        font-weight: 700; font-size: 0.82rem;
    }
    .badge-warn {
        display:inline-block; background: rgba(245,158,11,0.15);
        border: 1px solid #f59e0b; color: #fde68a;
        padding: 5px 16px; border-radius: 999px;
        font-weight: 700; font-size: 0.82rem;
    }
    .badge-danger {
        display:inline-block; background: rgba(239,68,68,0.15);
        border: 1px solid #ef4444; color: #fca5a5;
        padding: 5px 16px; border-radius: 999px;
        font-weight: 700; font-size: 0.82rem;
    }

    /* 보고서 박스 */
    .report-box {
        border-radius: 0 12px 12px 0;
        padding: 18px 22px; margin-top: 10px; line-height: 1.7;
    }
    .report-safe  { background: rgba(6,78,59,0.2);   border-left: 4px solid #10b981; color: #d1fae5; }
    .report-warn  { background: rgba(69,26,3,0.3);   border-left: 4px solid #f59e0b; color: #fef3c7; }
    .report-danger{ background: rgba(69,10,10,0.3);  border-left: 4px solid #ef4444; color: #fee2e2; }
    .report-box h3 { margin: 0 0 8px 0; font-size: 1rem; font-weight: 700; }
    .report-box ul { margin: 6px 0 0 0; padding-left: 18px; }

    /* Metric 카드 */
    [data-testid="stMetric"] {
        background: rgba(255,255,255,0.04) !important;
        border: 1px solid rgba(255,255,255,0.07) !important;
        border-radius: 12px !important; padding: 14px 18px !important;
    }
    [data-testid="stMetricLabel"] p { color: #94a3b8 !important; font-size: 0.75rem !important; }
    [data-testid="stMetricValue"]  { color: #f1f5f9 !important; }

    hr { border-color: rgba(255,255,255,0.07); }

    /* 요약 항목 */
    .summary-item { margin-bottom: 10px; }
    .summary-label { color: #64748b; font-size: 0.78rem; margin-bottom: 2px; }
    .summary-value { color: #f1f5f9; font-size: 1.05rem; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# 피처 컬럼 정의 (학습 시와 동일한 순서, 노트북 검증 완료)
# ─────────────────────────────────────────────
FEATURE_COLUMNS = [
    'no_of_adults', 'no_of_children', 'no_of_weekend_nights',
    'no_of_week_nights', 'required_car_parking_space', 'lead_time',
    'arrival_year', 'arrival_month', 'arrival_date', 'repeated_guest',
    'no_of_previous_cancellations', 'no_of_previous_bookings_not_canceled',
    'avg_price_per_room', 'no_of_special_requests',
    'type_of_meal_plan_Meal Plan 2', 'type_of_meal_plan_Meal Plan 3',
    'type_of_meal_plan_Not Selected',
    'room_type_reserved_Room_Type 2', 'room_type_reserved_Room_Type 3',
    'room_type_reserved_Room_Type 4', 'room_type_reserved_Room_Type 5',
    'room_type_reserved_Room_Type 6', 'room_type_reserved_Room_Type 7',
    'market_segment_type_Complementary', 'market_segment_type_Corporate',
    'market_segment_type_Offline', 'market_segment_type_Online',
    'season_Spring', 'season_Summer', 'season_Winter',
]

BASE_DIR = Path(__file__).parent


# ─────────────────────────────────────────────
# 모델 & 스케일러 로딩 (@st.cache_resource)
# ─────────────────────────────────────────────
@st.cache_resource
def load_model_and_scaler():
    """
    hotel_model.pkl & scaler.pkl 로드.
    버전 불일치 시 None 반환 → 앱에서 graceful 처리.
    """
    try:
        with open(BASE_DIR / "hotel_model.pkl", "rb") as f:
            model = pickle.load(f)
        with open(BASE_DIR / "scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
        if 1 not in model.classes_:
            raise ValueError("정답 라벨이 0/1이 아닌 이전 모델입니다. retrain_model.py로 다시 학습해 주세요.")
        return model, scaler
    except Exception as e:
        return None, str(e)


@st.cache_data
def load_data_stats():
    """학습 데이터 평균값 계산 (시각화 비교용)"""
    df = pd.read_csv(BASE_DIR / "hotel_reservation.csv")
    cols = ['lead_time', 'avg_price_per_room', 'no_of_adults', 'no_of_children',
            'no_of_weekend_nights', 'no_of_week_nights',
            'no_of_special_requests', 'no_of_previous_cancellations',
            'no_of_previous_bookings_not_canceled']
    return df[cols].mean().to_dict()


model, scaler_or_err = load_model_and_scaler()
data_stats = load_data_stats()

# 모델 로딩 실패 여부
model_ok = model is not None


# ─────────────────────────────────────────────
# 입력 → DataFrame 변환 & 예측
# ─────────────────────────────────────────────
def build_input_df(inputs: dict) -> pd.DataFrame:
    row = {col: 0 for col in FEATURE_COLUMNS}
    numeric_map = {
        'no_of_adults': 'no_of_adults', 'no_of_children': 'no_of_children',
        'no_of_weekend_nights': 'no_of_weekend_nights', 'no_of_week_nights': 'no_of_week_nights',
        'required_car_parking_space': 'required_car_parking_space',
        'lead_time': 'lead_time', 'arrival_year': 'arrival_year',
        'arrival_month': 'arrival_month', 'arrival_date': 'arrival_date',
        'repeated_guest': 'repeated_guest',
        'no_of_previous_cancellations': 'no_of_previous_cancellations',
        'no_of_previous_bookings_not_canceled': 'no_of_previous_bookings_not_canceled',
        'avg_price_per_room': 'avg_price_per_room',
        'no_of_special_requests': 'no_of_special_requests',
    }
    for k, v in numeric_map.items():
        row[v] = inputs[k]

    # 식사 플랜 (Meal Plan 1 = 기준, drop_first)
    meal = inputs['type_of_meal_plan']
    if meal != 'Meal Plan 1':
        col = f'type_of_meal_plan_{meal}'
        if col in row:
            row[col] = 1

    # 객실 타입 (Room_Type 1 = 기준)
    room = inputs['room_type_reserved']
    if room != 'Room_Type 1':
        col = f'room_type_reserved_{room}'
        if col in row:
            row[col] = 1

    # 마켓 세그먼트 (Aviation = 기준)
    mkt = inputs['market_segment_type']
    if mkt != 'Aviation':
        col = f'market_segment_type_{mkt}'
        if col in row:
            row[col] = 1

    # 시즌 (Fall = 기준, 9~11월)
    month = inputs['arrival_month']
    if month in [3, 4, 5]:
        row['season_Spring'] = 1
    elif month in [6, 7, 8]:
        row['season_Summer'] = 1
    elif month in [12, 1, 2]:
        row['season_Winter'] = 1

    return pd.DataFrame([row])[FEATURE_COLUMNS]


def predict(inputs: dict):
    """취소 확률 반환. 모델 없으면 None."""
    if not model_ok:
        return None
    df_in = build_input_df(inputs)
    X_scaled = scaler_or_err.transform(df_in)
    return float(model.predict_proba(X_scaled)[0][1])


# ─────────────────────────────────────────────
# 사이드바 입력 UI
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🏨 예약 정보 입력")
    st.markdown("---")

    st.markdown('<div class="section-title">📋 기본 예약 정보</div>', unsafe_allow_html=True)
    lead_time      = st.slider("예약 리드 타임 (일)", 0, 500, 90, help="예약일 → 체크인까지 남은 일수")
    avg_price      = st.number_input("객실당 평균 가격 (USD)", 0.0, 600.0, 100.0, step=5.0)
    arrival_year   = st.selectbox("도착 연도", [2017, 2018], index=1)
    arrival_month  = st.slider("도착 월", 1, 12, 7)
    arrival_date   = st.slider("도착 일", 1, 31, 15)

    st.markdown('<div class="section-title">🛏️ 숙박 정보</div>', unsafe_allow_html=True)
    no_of_adults         = st.slider("성인 수", 1, 4, 2)
    no_of_children       = st.slider("어린이 수", 0, 3, 0)
    no_of_weekend_nights = st.slider("주말 숙박 (금·토)", 0, 7, 1)
    no_of_week_nights    = st.slider("평일 숙박", 0, 14, 2)

    st.markdown('<div class="section-title">🍽️ 옵션 & 세그먼트</div>', unsafe_allow_html=True)
    meal_plan = st.selectbox("식사 플랜",
        ["Meal Plan 1", "Meal Plan 2", "Meal Plan 3", "Not Selected"])
    room_type = st.selectbox("객실 타입",
        ["Room_Type 1","Room_Type 2","Room_Type 3",
         "Room_Type 4","Room_Type 5","Room_Type 6","Room_Type 7"])
    market_segment = st.selectbox("마켓 세그먼트",
        ["Online","Offline","Corporate","Complementary","Aviation"])

    st.markdown('<div class="section-title">📊 이력 정보</div>', unsafe_allow_html=True)
    special_requests = st.slider("특별 요청 수", 0, 5, 0)
    parking          = st.checkbox("주차 공간 필요", value=False)
    repeated_guest   = st.checkbox("재방문 고객", value=False)
    prev_cancel      = st.slider("이전 취소 횟수", 0, 10, 0)
    prev_not_cancel  = st.slider("이전 미취소 예약 수", 0, 20, 0)

    st.markdown("---")
    st.caption("🤖 Random Forest Classifier v1.0")

# 입력 딕셔너리
user_inputs = {
    'lead_time': lead_time, 'avg_price_per_room': avg_price,
    'arrival_year': arrival_year, 'arrival_month': arrival_month,
    'arrival_date': arrival_date, 'no_of_adults': no_of_adults,
    'no_of_children': no_of_children,
    'no_of_weekend_nights': no_of_weekend_nights,
    'no_of_week_nights': no_of_week_nights,
    'type_of_meal_plan': meal_plan, 'room_type_reserved': room_type,
    'market_segment_type': market_segment,
    'no_of_special_requests': special_requests,
    'required_car_parking_space': int(parking),
    'repeated_guest': int(repeated_guest),
    'no_of_previous_cancellations': prev_cancel,
    'no_of_previous_bookings_not_canceled': prev_not_cancel,
}

# ─────────────────────────────────────────────
# 예측 실행
# ─────────────────────────────────────────────
cancel_prob = predict(user_inputs)

if cancel_prob is not None:
    cancel_pct = cancel_prob * 100
    if cancel_prob < 0.30:
        level = "safe";   badge = '<span class="badge-safe">✅ 안전 단계</span>';   level_color = "#10b981"
        report_cls = "report-safe report-box"
        report_icon = "✅"; report_title = "확정 예약 — 저위험군"
        overbooking_rate = "0%";   action = "리마인드 메일 발송"
        report_body = """
        <ul>
            <li>확정 예약으로 간주 — <strong>추가 예약 받지 않음</strong></li>
            <li>체크인 72시간·24시간 전 <strong>리마인드 이메일</strong> 발송 권장</li>
            <li>조식 추가·룸 업그레이드 등 <strong>업셀링 프로모션</strong> 기회로 활용</li>
            <li>투숙 후 만족도 설문 사전 준비로 리뷰 확보 전략 실행</li>
        </ul>"""
    elif cancel_prob < 0.70:
        level = "warn";   badge = '<span class="badge-warn">⚠️ 주의 단계</span>';   level_color = "#f59e0b"
        report_cls = "report-warn report-box"
        report_icon = "⚠️"; report_title = "변동성 예약 — 중위험군"
        overbooking_rate = "5 ~ 10%";   action = "오버부킹 5~10% 검토"
        report_body = f"""
        <ul>
            <li>해당 객실 타입({room_type})에 <strong>5~10% 수준의 오버부킹 허용</strong> 검토 필요</li>
            <li>무료 취소 기간 단축 및 <strong>취소 패널티 정책</strong> 명확 고지</li>
            <li><strong>대기자 명단(Waitlist) 관리</strong> 강화 — 대체 고객 즉시 배정 준비</li>
            <li>확정 보증금(Deposit) 유도 프로모션 제안으로 취소율 억제</li>
        </ul>"""
    else:
        level = "danger"; badge = '<span class="badge-danger">🔴 위험 단계</span>'; level_color = "#ef4444"
        report_cls = "report-danger report-box"
        report_icon = "🔴"; report_title = "취소 고위험군 — 즉시 대응 필요"
        overbooking_rate = "15% 이상";   action = "오버부킹 15%+ 즉시 수립"
        report_body = f"""
        <ul>
            <li><strong>15% 이상의 오버부킹 전략</strong> 즉시 수립 권장</li>
            <li><strong>선결제(Prepaid) 프로모션</strong>으로 취소 억제 — 할인율 5~10% 적용 검토</li>
            <li><strong>비환불 요금제(Non-refundable Rate)</strong> 전면 홍보</li>
            <li>OTA(온라인 여행사) 재고 개방으로 대체 고객 선제 확보</li>
            <li>취소 위약금 정책 고객 사전 안내 강화</li>
        </ul>"""
else:
    # 모델 로딩 실패 시 더미값으로 UI 유지
    cancel_pct = 0.0; level = "safe"; badge = ""
    level_color = "#6366f1"
    report_cls = ""; report_icon = ""; report_title = ""
    report_body = ""; overbooking_rate = "—"; action = "—"


# ─────────────────────────────────────────────
# 메인 UI
# ─────────────────────────────────────────────

# ── 헤더 ─────────────────────────────────────
st.markdown(f"""
<div class="hotel-header">
    <div class="logo">🏨</div>
    <h1>AI 기반 예약 관리 및 오버부킹 전략 시스템</h1>
    <p class="subtitle">
        머신러닝(Random Forest) 기반 실시간 예약 취소 예측 &amp; 비즈니스 전략 자동 제안 플랫폼
        &nbsp;|&nbsp; 전체 평균 취소율: <strong style="color:#f59e0b;">32.8%</strong>
    </p>
</div>
""", unsafe_allow_html=True)

# 모델 에러 배너
if not model_ok:
    st.error(f"""
    ⚠️ **모델 파일 로딩 실패** — scikit-learn 버전 불일치가 원인일 수 있습니다.  
    노트북과 동일한 가상환경에서 실행하거나, 모델을 현재 버전으로 재학습/재저장해 주세요.  
    `오류: {scaler_or_err}`
    """)
    st.info("📌 아래 UI는 데모 모드로 동작합니다. 예측값은 표시되지 않습니다.")

# ── 핵심 지표 (Row 1) ─────────────────────────
c1, c2, c3, c4 = st.columns(4)
with c1:
    if cancel_prob is not None:
        delta_v = f"{cancel_pct - 32.8:+.1f}% vs 평균"
        st.metric("🎯 취소 확률", f"{cancel_pct:.1f}%", delta=delta_v, delta_color="inverse")
    else:
        st.metric("🎯 취소 확률", "—")
with c2:
    delta_lt = f"{lead_time - int(data_stats['lead_time']):+.0f}일 vs 평균"
    st.metric("📅 리드 타임", f"{lead_time}일", delta=delta_lt, delta_color="off")
with c3:
    delta_px = f"${avg_price - data_stats['avg_price_per_room']:+.0f} vs 평균"
    st.metric("💵 객실 단가", f"${avg_price:.0f}", delta=delta_px, delta_color="off")
with c4:
    delta_sr = f"{special_requests - data_stats['no_of_special_requests']:+.1f} vs 평균"
    st.metric("🔔 특별 요청", f"{special_requests}건", delta=delta_sr, delta_color="normal")

st.markdown("<br>", unsafe_allow_html=True)

# ── 게이지 + 보고서 (Row 2) ──────────────────
col_g, col_r = st.columns([1, 1.5])

with col_g:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">📊 실시간 취소 확률 게이지</div>', unsafe_allow_html=True)

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=cancel_pct if cancel_prob is not None else 0,
        delta={
            'reference': 32.8, 'suffix': '%', 'relative': False,
            'decreasing': {'color': '#10b981'}, 'increasing': {'color': '#ef4444'},
        },
        title={'text': "취소 확률 (%)", 'font': {'color': '#94a3b8', 'size': 13}},
        number={'suffix': '%', 'font': {'color': '#f1f5f9', 'size': 38}},
        gauge={
            'axis': {'range': [0, 100], 'tickfont': {'color': '#64748b', 'size': 10}},
            'bar': {'color': level_color, 'thickness': 0.28},
            'bgcolor': 'rgba(0,0,0,0)',
            'bordercolor': 'rgba(255,255,255,0.08)',
            'steps': [
                {'range': [0,  30], 'color': 'rgba(16,185,129,0.12)'},
                {'range': [30, 70], 'color': 'rgba(245,158,11,0.12)'},
                {'range': [70,100], 'color': 'rgba(239,68,68,0.12)'},
            ],
            'threshold': {
                'line': {'color': '#e2e8f0', 'width': 2},
                'thickness': 0.7,
                'value': cancel_pct if cancel_prob is not None else 0,
            },
        }
    ))
    fig.update_layout(
        height=270, margin=dict(l=20, r=20, t=40, b=10),
        paper_bgcolor='rgba(0,0,0,0)',
        font={'family': 'Noto Sans KR'},
    )
    st.plotly_chart(fig, use_container_width=True)

    if cancel_prob is not None:
        st.markdown(f"**위험도 판정:** {badge}", unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

with col_r:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">📋 비즈니스 권고 보고서</div>', unsafe_allow_html=True)

    if cancel_prob is not None:
        st.markdown(f"""
        <div class="{report_cls}">
            <h3>{report_icon} {report_title}</h3>
            <p>취소 확률 <strong>{cancel_pct:.1f}%</strong></p>
            {report_body}
        </div>
        """, unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        m1, m2 = st.columns(2)
        with m1:
            st.metric("권장 오버부킹률", overbooking_rate)
        with m2:
            st.metric("즉시 조치 사항", action)
    else:
        st.info("모델을 로드해야 보고서가 생성됩니다.")

    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")

# ── 시각화 (Row 3) ───────────────────────────
col_bar, col_rad = st.columns(2)

# 공통 비교 데이터 준비
compare = {
    '리드타임(일)':    (lead_time,          data_stats['lead_time']),
    '객실가격($)':    (avg_price,           data_stats['avg_price_per_room']),
    '성인 수':        (no_of_adults,        data_stats['no_of_adults']),
    '어린이 수':      (no_of_children,      data_stats['no_of_children']),
    '주말 숙박':      (no_of_weekend_nights,data_stats['no_of_weekend_nights']),
    '평일 숙박':      (no_of_week_nights,   data_stats['no_of_week_nights']),
    '특별 요청':      (special_requests,    data_stats['no_of_special_requests']),
    '이전 취소':      (prev_cancel,         data_stats['no_of_previous_cancellations']),
}
labels  = list(compare.keys())
u_vals  = [v[0] for v in compare.values()]
a_vals  = [v[1] for v in compare.values()]
maxv    = [max(u, a, 1e-9) for u, a in zip(u_vals, a_vals)]
u_norm  = [u / m * 100 for u, m in zip(u_vals, maxv)]
a_norm  = [a / m * 100 for a, m in zip(a_vals, maxv)]

_layout_common = dict(
    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
    font={'color': '#94a3b8', 'family': 'Noto Sans KR'},
    legend=dict(orientation='h', yanchor='top', y=-0.18,
                bgcolor='rgba(0,0,0,0)', font={'color': '#94a3b8', 'size': 11}),
    margin=dict(l=10, r=10, t=10, b=60),
    height=310,
)

with col_bar:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">📈 입력값 vs 학습 데이터 평균 (Bar Chart)</div>', unsafe_allow_html=True)

    fig_bar = go.Figure()
    fig_bar.add_trace(go.Bar(
        name='현재 입력', x=labels, y=u_norm,
        marker_color='rgba(99,102,241,0.85)',
        marker_line=dict(color='rgba(99,102,241,1)', width=1),
    ))
    fig_bar.add_trace(go.Bar(
        name='학습 데이터 평균', x=labels, y=a_norm,
        marker_color='rgba(148,163,184,0.35)',
        marker_line=dict(color='rgba(148,163,184,0.6)', width=1),
    ))
    fig_bar.update_layout(
        barmode='group',
        xaxis=dict(tickfont={'size': 9}, gridcolor='rgba(255,255,255,0.04)'),
        yaxis=dict(title='상대값 (%)', gridcolor='rgba(255,255,255,0.04)', tickfont={'size': 9}),
        **_layout_common,
    )
    st.plotly_chart(fig_bar, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with col_rad:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">🕸️ 리스크 프로파일 (Radar Chart)</div>', unsafe_allow_html=True)

    # 레이더는 6개 축으로 구성
    r_labels = ['리드타임', '객실가격', '주말숙박', '평일숙박', '특별요청', '이전취소']
    r_u_raw  = [lead_time, avg_price, no_of_weekend_nights,
                no_of_week_nights, special_requests, prev_cancel]
    r_a_raw  = [data_stats['lead_time'], data_stats['avg_price_per_room'],
                data_stats['no_of_weekend_nights'], data_stats['no_of_week_nights'],
                data_stats['no_of_special_requests'], data_stats['no_of_previous_cancellations']]
    r_max    = [max(u, a, 1e-9) for u, a in zip(r_u_raw, r_a_raw)]
    r_u = [v / m * 100 for v, m in zip(r_u_raw, r_max)] + [r_u_raw[0] / r_max[0] * 100]
    r_a = [v / m * 100 for v, m in zip(r_a_raw, r_max)] + [r_a_raw[0] / r_max[0] * 100]
    r_theta = r_labels + [r_labels[0]]

    fig_rad = go.Figure()
    fig_rad.add_trace(go.Scatterpolar(
        r=r_u, theta=r_theta, name='현재 입력', fill='toself',
        line=dict(color='rgba(99,102,241,1)', width=2),
        fillcolor='rgba(99,102,241,0.18)',
    ))
    fig_rad.add_trace(go.Scatterpolar(
        r=r_a, theta=r_theta, name='학습 평균', fill='toself',
        line=dict(color='rgba(148,163,184,0.8)', width=2, dash='dot'),
        fillcolor='rgba(148,163,184,0.08)',
    ))
    fig_rad.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100],
                            tickfont={'color': '#475569', 'size': 8},
                            gridcolor='rgba(255,255,255,0.06)'),
            angularaxis=dict(tickfont={'color': '#94a3b8', 'size': 11}),
            bgcolor='rgba(0,0,0,0)',
        ),
        height=310,
        margin=dict(l=50, r=50, t=20, b=55),
        paper_bgcolor='rgba(0,0,0,0)',
        font={'family': 'Noto Sans KR'},
        legend=dict(orientation='h', yanchor='top', y=-0.12,
                    bgcolor='rgba(0,0,0,0)', font={'color': '#94a3b8', 'size': 11}),
    )
    st.plotly_chart(fig_rad, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")

# ── 예약 입력 요약 (Row 4) ───────────────────
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown('<div class="card-title">📑 현재 예약 입력 요약</div>', unsafe_allow_html=True)

s1, s2, s3, s4, s5 = st.columns(5)

def summary_item(label, value):
    return f"""
    <div class="summary-item">
        <div class="summary-label">{label}</div>
        <div class="summary-value">{value}</div>
    </div>"""

with s1:
    st.markdown(summary_item("리드 타임", f"{lead_time}일"), unsafe_allow_html=True)
    st.markdown(summary_item("도착일", f"{arrival_year}-{arrival_month:02d}-{arrival_date:02d}"), unsafe_allow_html=True)

with s2:
    st.markdown(summary_item("객실 단가", f"${avg_price:.0f}"), unsafe_allow_html=True)
    st.markdown(summary_item("객실 타입", room_type), unsafe_allow_html=True)

with s3:
    st.markdown(summary_item("마켓 세그먼트", market_segment), unsafe_allow_html=True)
    st.markdown(summary_item("식사 플랜", meal_plan), unsafe_allow_html=True)

with s4:
    st.markdown(summary_item("성인 / 어린이", f"{no_of_adults}명 / {no_of_children}명"), unsafe_allow_html=True)
    st.markdown(summary_item("주말 / 평일 박", f"{no_of_weekend_nights}박 / {no_of_week_nights}박"), unsafe_allow_html=True)

with s5:
    st.markdown(summary_item("재방문 고객", "예 ✅" if repeated_guest else "아니오"), unsafe_allow_html=True)
    st.markdown(summary_item("이전 취소 / 미취소", f"{prev_cancel}회 / {prev_not_cancel}회"), unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)
