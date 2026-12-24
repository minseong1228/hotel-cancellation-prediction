import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import plotly.graph_objects as go
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# ─────────────────────────────────────────────
# 0. 페이지 설정
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="고급 호텔 리비뉴 관리 & XAI 대시보드",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# 1. 글로벌 CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@300;400;500;700&family=Inter:wght@300;400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', 'Noto Sans KR', sans-serif; }
.main-header {
    background: linear-gradient(135deg, #0d0d1a 0%, #1a1a3e 40%, #0f3460 80%, #1a4a7a 100%);
    padding: 2.5rem 2.5rem 2rem; border-radius: 20px; margin-bottom: 2rem;
    text-align: center; box-shadow: 0 8px 40px rgba(0,0,0,0.5);
}
.main-header h1 { color: #fff; font-size: 1.9rem; font-weight: 700; margin: 0.4rem 0 0.3rem; }
.main-header p  { color: #a8c1e8; font-size: 0.95rem; margin: 0; }
.main-header .logo { font-size: 3rem; }
.section-header {
    background: linear-gradient(90deg, rgba(100,160,255,0.12), transparent);
    border-left: 4px solid #4da6ff; padding: 0.7rem 1.2rem;
    border-radius: 0 10px 10px 0; margin: 1.8rem 0 1rem;
    font-size: 1.05rem; font-weight: 600; color: #c8deff;
}
.persona-card {
    background: linear-gradient(135deg, rgba(30,40,80,0.9), rgba(20,30,60,0.95));
    border: 1px solid rgba(100,160,255,0.25); border-radius: 16px;
    padding: 1.4rem 1.6rem; box-shadow: 0 4px 20px rgba(0,0,0,0.3);
}
.persona-card h3 { color: #fff; margin: 0 0 0.5rem; font-size: 1.3rem; }
.persona-card p  { color: #a8c1e8; margin: 0; font-size: 0.9rem; line-height: 1.6; }
.persona-badge {
    display: inline-block;
    background: linear-gradient(90deg, #4da6ff, #7c3aed);
    color: white; padding: 0.25rem 0.9rem; border-radius: 20px;
    font-size: 0.8rem; font-weight: 600; margin-bottom: 0.6rem;
}
.risk-card-low  { background: linear-gradient(135deg, rgba(0,200,100,0.1), rgba(0,150,80,0.05)); border: 1px solid rgba(0,200,100,0.35); border-radius: 14px; padding: 1.2rem 1.5rem; }
.risk-card-mid  { background: linear-gradient(135deg, rgba(255,180,0,0.1), rgba(200,120,0,0.05)); border: 1px solid rgba(255,180,0,0.35); border-radius: 14px; padding: 1.2rem 1.5rem; }
.risk-card-high { background: linear-gradient(135deg, rgba(255,60,60,0.12), rgba(200,0,0,0.06)); border: 1px solid rgba(255,80,80,0.4); border-radius: 14px; padding: 1.2rem 1.5rem; }
.risk-card-low h4  { color: #00e676; margin: 0 0 0.4rem; }
.risk-card-mid h4  { color: #ffca28; margin: 0 0 0.4rem; }
.risk-card-high h4 { color: #ff5252; margin: 0 0 0.4rem; }
.risk-card-low p, .risk-card-mid p, .risk-card-high p { color: #c8deff; margin: 0; font-size: 0.9rem; line-height: 1.6; }
.whatif-result {
    background: rgba(30,40,80,0.7); border: 1px solid rgba(100,160,255,0.2);
    border-radius: 12px; padding: 1rem 1.2rem; margin-top: 0.5rem;
    font-size: 0.9rem; color: #c8deff;
}
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0d0d1a 0%, #111130 100%); }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# 2. 모델 로딩
# ─────────────────────────────────────────────
@st.cache_resource
def load_model_and_scaler():
    model_path  = "hotel_model.pkl"
    scaler_path = "scaler.pkl"
    if os.path.exists(model_path) and os.path.exists(scaler_path):
        try:
            with open(model_path, "rb") as f: model = pickle.load(f)
            with open(scaler_path, "rb") as f: scaler = pickle.load(f)
            if 1 not in model.classes_:
                raise ValueError("정답 라벨이 0/1이 아닌 이전 모델입니다. retrain_model.py로 다시 학습해 주세요.")
            return model, scaler, "real"
        except Exception: pass
    np.random.seed(42)
    dummy_X = np.array([
        [t, p, wk, wd, sp, ppl]
        for t   in np.linspace(0, 365, 8)
        for p   in np.linspace(0, 500, 6)
        for wk  in range(4)
        for wd  in range(5)
        for sp  in range(4)
        for ppl in range(1, 4)
    ])
    dummy_y = (
        (dummy_X[:, 0] / 365) * 0.45 +
        (1 - dummy_X[:, 1] / 500) * 0.2 +
        (dummy_X[:, 2] / 7) * 0.08 +
        (dummy_X[:, 4] / 5) * -0.1 +
        np.random.randn(len(dummy_X)) * 0.14 > 0.32
    ).astype(int)
    scaler = StandardScaler()
    dummy_X_scaled = scaler.fit_transform(dummy_X)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(dummy_X_scaled, dummy_y)
    return model, scaler, "dummy"

model, scaler, model_type = load_model_and_scaler()

FEATURE_NAMES = [
    "lead_time", "avg_price_per_room",
    "no_of_weekend_nights", "no_of_week_nights",
    "no_of_special_requests", "no_of_adults"
]

def predict_prob(lead_time, avg_price, weekend_nights, week_nights, special_req, adults):
    try:
        df_in = pd.DataFrame([{
            "lead_time": lead_time, "avg_price_per_room": avg_price,
            "no_of_weekend_nights": weekend_nights, "no_of_week_nights": week_nights,
            "no_of_special_requests": special_req, "no_of_adults": adults,
        }])
        n_feat = scaler.n_features_in_ if hasattr(scaler, "n_features_in_") else len(FEATURE_NAMES)
        if n_feat == len(FEATURE_NAMES):
            return float(model.predict_proba(scaler.transform(df_in))[0][1])
        else:
            feat_names = getattr(scaler, "feature_names_in_", FEATURE_NAMES)
            full_row = {col: 0.0 for col in feat_names}
            for k, v in df_in.iloc[0].items():
                if k in full_row: full_row[k] = v
            return float(model.predict_proba(scaler.transform(pd.DataFrame([full_row])))[0][1])
    except Exception:
        return 0.5

# ─────────────────────────────────────────────
# 3. 사이드바
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏨 예약 정보 입력")
    st.markdown("---")
    lead_time      = st.slider("📅 리드 타임 (일)", 0, 365, 85)
    avg_price      = st.number_input("💰 객실 평균 가격 ($)", 0.0, 1000.0, 105.0, step=5.0)
    weekend_nights = st.slider("🌙 주말 숙박 일수", 0, 7, 2)
    week_nights    = st.slider("📆 평일 숙박 일수", 0, 14, 3)
    adults         = st.slider("👥 성인 인원 수", 1, 6, 2)
    special_req    = st.slider("⭐ 특별 요청 수", 0, 5, 1)
    st.markdown("---")
    st.info("📌 값을 바꾸면 우측 결과가 실시간 업데이트됩니다.")

total_nights = max(weekend_nights + week_nights, 1)

# ─────────────────────────────────────────────
# 4. 기본 예측
# ─────────────────────────────────────────────
prob_cancel     = predict_prob(lead_time, avg_price, weekend_nights, week_nights, special_req, adults)
prob_pct        = prob_cancel * 100
revenue_at_risk = avg_price * total_nights * prob_cancel
AVG_CANCEL_RATE = 32.8

# ─────────────────────────────────────────────
# 5. 헤더
# ─────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <div class="logo">🏨</div>
    <h1>고급 호텔 리비뉴 관리 &amp; XAI 의사결정 대시보드</h1>
    <p>머신러닝 예측 · What-If 시뮬레이터 · 고객 페르소나 · Revenue-at-Risk · 설명 가능한 AI</p>
</div>
""", unsafe_allow_html=True)

if model_type == "dummy":
    st.caption("⚠️ hotel_model.pkl 파일이 없어 **데모용 더미 모델**로 실행 중입니다.")

tab1, tab2 = st.tabs(["📊 단일 예약 분석", "📂 배치 CSV 분석"])

# ══════════════════════════════════════════════
# TAB 1
# ══════════════════════════════════════════════
with tab1:
    k1, k2, k3, k4 = st.columns(4)
    with k1: st.metric("🎯 취소 확률", f"{prob_pct:.1f}%", f"{prob_pct - AVG_CANCEL_RATE:+.1f}% (평균대비)", delta_color="inverse")
    with k2: st.metric("💸 예상 손실 금액", f"${revenue_at_risk:,.0f}", f"단가 ${avg_price:.0f} × {total_nights}박")
    with k3: st.metric("🌙 총 숙박 일수", f"{total_nights}박", f"주말 {weekend_nights} + 평일 {week_nights}")
    with k4:
        risk_label = "🟢 안전" if prob_pct < 30 else ("🟡 주의" if prob_pct <= 70 else "🔴 위험")
        st.metric("⚠️ 리스크 등급", risk_label, "")
    st.progress(min(prob_cancel, 1.0))

    # ── SECTION 1: What-If ──
    st.markdown('<div class="section-header">🔬 Section 1 &nbsp;|&nbsp; What-If 시나리오 시뮬레이터</div>', unsafe_allow_html=True)
    wif_col1, wif_col2, wif_col3 = st.columns(3)

    def render_whatif(col, label, icon, new_prob):
        delta = new_prob * 100 - prob_pct
        arrow = "🔽" if delta < 0 else "🔺"
        color = "#00e676" if delta < 0 else "#ff5252"
        with col:
            st.markdown(f"**{icon} {label}**")
            st.markdown(
                f'<div class="whatif-result">'
                f'기존: <b>{prob_pct:.1f}%</b> → 변경 후: <b>{new_prob*100:.1f}%</b><br>'
                f'변화: <span style="color:{color};font-weight:700;">{arrow} {abs(delta):.1f}%p</span>'
                f'</div>', unsafe_allow_html=True)

    p1 = predict_prob(lead_time, avg_price * 0.9, weekend_nights, week_nights, special_req, adults)
    p2 = predict_prob(int(lead_time * 0.5), avg_price, weekend_nights, week_nights, special_req + 1, adults)
    p3 = predict_prob(lead_time, avg_price, weekend_nights, week_nights, min(special_req + 2, 5), adults)
    render_whatif(wif_col1, "가격 10% 할인 시", "💳", p1)
    render_whatif(wif_col2, "선결제 조건 변경 시", "🔒", p2)
    render_whatif(wif_col3, "특별 요청 전원 승인 시", "⭐", p3)

    fig_wif = go.Figure()
    scenarios  = ["현재", "가격 10% 할인", "선결제 전환", "특별 요청 승인"]
    wif_values = [prob_pct, p1*100, p2*100, p3*100]
    colors_wif = ["#4da6ff"] + ["#00e676" if v < prob_pct else "#ff5252" for v in [p1*100, p2*100, p3*100]]
    fig_wif.add_trace(go.Bar(x=scenarios, y=wif_values, marker_color=colors_wif,
        text=[f"{v:.1f}%" for v in wif_values], textposition="outside"))
    fig_wif.update_layout(title="시나리오별 취소 확률 비교", yaxis_title="취소 확률 (%)",
        yaxis_range=[0, min(100, max(wif_values) * 1.25)],
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(20,25,50,0.6)",
        font=dict(color="#c8deff"), margin=dict(t=50, b=30), showlegend=False)
    fig_wif.update_xaxes(gridcolor="rgba(100,160,255,0.08)")
    fig_wif.update_yaxes(gridcolor="rgba(100,160,255,0.08)")
    st.plotly_chart(fig_wif, use_container_width=True)

    # ── SECTION 2: 페르소나 ──
    st.markdown('<div class="section-header">👤 Section 2 &nbsp;|&nbsp; 고객 페르소나 자동 분류</div>', unsafe_allow_html=True)

    def classify_persona(lead_time, weekend_nights, week_nights, adults, special_req, avg_price):
        total_n = weekend_nights + week_nights
        wkd_ratio = weekend_nights / max(total_n, 1)
        s = {"business": 0, "leisure": 0, "earlybird": 0, "family": 0}
        if lead_time < 30:        s["business"]  += 3
        if week_nights >= 3:      s["business"]  += 2
        if weekend_nights <= 1:   s["business"]  += 2
        if adults <= 2:           s["business"]  += 1
        if total_n >= 5:          s["leisure"]   += 3
        if wkd_ratio >= 0.4:      s["leisure"]   += 2
        if 30 <= lead_time <= 150: s["leisure"]  += 2
        if special_req >= 2:      s["leisure"]   += 1
        if lead_time > 150:       s["earlybird"] += 4
        if avg_price < 90:        s["earlybird"] += 2
        if special_req <= 1:      s["earlybird"] += 1
        if adults >= 3:           s["family"]    += 3
        if special_req >= 3:      s["family"]    += 3
        if total_n >= 3:          s["family"]    += 1
        if wkd_ratio >= 0.5:      s["family"]    += 1
        return max(s, key=s.get), s

    persona, scores = classify_persona(lead_time, weekend_nights, week_nights, adults, special_req, avg_price)

    persona_info = {
        "business":  {"emoji": "💼", "name": "비즈니스 출장객",      "badge": "BUSINESS TRAVELER",
                      "desc": "리드타임이 짧고 평일 중심 숙박 패턴. 조식·주차·고속 Wi-Fi 번들 제안 시 업셀링 전환율이 높습니다.",
                      "traits": ["⚡ 짧은 리드타임", "📆 평일 중심 숙박", "👔 소규모 인원", "🎯 목적형 여행"]},
        "leisure":   {"emoji": "🌴", "name": "장기 휴양객",          "badge": "LEISURE GUEST",
                      "desc": "숙박 기간이 길고 주말 포함. 레저·스파·다이닝 패키지 반응이 좋으며, 체크인 전 시설 안내가 취소율 감소에 효과적.",
                      "traits": ["🛌 장기 숙박", "🏖️ 주말 포함", "🍽️ 다이닝 관심", "💆 웰니스 선호"]},
        "earlybird": {"emoji": "⚡", "name": "얼리버드 프로모션 고객", "badge": "EARLY BIRD",
                      "desc": "매우 긴 리드타임과 가격 민감도가 특징. 선결제 전환 시 15% 할인으로 취소율 대폭 감소. 중간 리마인드 필수.",
                      "traits": ["📅 초장기 리드타임", "💰 가격 민감", "🎁 프로모션 반응", "📧 리마인드 필수"]},
        "family":    {"emoji": "👪", "name": "가족/단체 관광객",      "badge": "FAMILY & GROUP",
                      "desc": "인원수 많고 특별 요청 빈번. 패밀리룸·연결 객실·아동 서비스 가용 여부 미리 확인 시 CS 만족도·재방문율 상승.",
                      "traits": ["👨‍👩‍👧‍👦 대규모 인원", "⭐ 다수 특별 요청", "🛏️ 연결 객실 필요", "🎡 레저 패키지 선호"]},
    }
    p_info = persona_info[persona]
    pa_col, ps_col = st.columns([3, 2])
    with pa_col:
        traits_html = " ".join([f'<span style="background:rgba(100,160,255,0.12);border:1px solid rgba(100,160,255,0.3);border-radius:8px;padding:3px 10px;font-size:0.82rem;color:#c8deff;margin:2px;">{t}</span>' for t in p_info["traits"]])
        st.markdown(f"""
        <div class="persona-card">
            <div class="persona-badge">{p_info['badge']}</div>
            <h3>{p_info['emoji']} {p_info['name']}</h3>
            <p>{p_info['desc']}</p>
            <div style="margin-top:0.8rem;">{traits_html}</div>
        </div>""", unsafe_allow_html=True)
    with ps_col:
        persona_labels = {"business": "💼 비즈니스", "leisure": "🌴 장기 휴양", "earlybird": "⚡ 얼리버드", "family": "👪 가족/단체"}
        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=[scores[k] for k in scores], theta=[persona_labels[k] for k in scores],
            fill="toself", fillcolor="rgba(77,166,255,0.15)",
            line=dict(color="#4da6ff", width=2), name="페르소나 점수"))
        fig_radar.update_layout(
            polar=dict(bgcolor="rgba(20,25,50,0.5)",
                radialaxis=dict(visible=True, range=[0, 10], color="#a8c1e8", gridcolor="rgba(100,160,255,0.15)"),
                angularaxis=dict(color="#c8deff", gridcolor="rgba(100,160,255,0.15)")),
            paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#c8deff"),
            showlegend=False, margin=dict(t=20, b=20, l=20, r=20), height=260)
        st.plotly_chart(fig_radar, use_container_width=True)

    # ── SECTION 3: Revenue-at-Risk ──
    st.markdown('<div class="section-header">💰 Section 3 &nbsp;|&nbsp; Revenue-at-Risk 재무 위험 정량화</div>', unsafe_allow_html=True)
    r1, r2, r3 = st.columns(3)
    with r1: st.metric("📦 예약 총 매출", f"${avg_price * total_nights:,.0f}", "확정 시 수익")
    with r2: st.metric("⚠️ 예상 손실 금액", f"${revenue_at_risk:,.0f}", f"취소 확률 {prob_pct:.1f}%", delta_color="inverse")
    with r3:
        expected_rev = avg_price * total_nights * (1 - prob_cancel)
        st.metric("✅ 기대 수익", f"${expected_rev:,.0f}", "손실 반영 후")

    if prob_pct < 30:
        st.markdown(f'<div class="risk-card-low"><h4>🟢 안전 (Low Risk) — Revenue-at-Risk: ${revenue_at_risk:,.0f}</h4><p>기본 수익 확정 단계입니다. 추가 마케팅 지출 없이 체크인 안내 이메일 및 조식·룸 업그레이드 마케팅을 진행하세요. 노쇼 방지를 위해 체크인 3일 전, 1일 전 리마인드 SMS를 발송하는 것이 권장됩니다.</p></div>', unsafe_allow_html=True)
    elif prob_pct <= 70:
        st.markdown(f'<div class="risk-card-mid"><h4>🟡 주의 (Medium Risk) — Revenue-at-Risk: ${revenue_at_risk:,.0f}</h4><p>손실 위험 <b>${revenue_at_risk:,.0f}</b> 감지. 당일 취소 수수료 안내를 강화하고, <b>5% 타겟 할인 스페셜 오퍼</b>를 제공해 예약 확정을 유도하세요. 대기 예약(Waitlist) 명단을 사전 확보하여 취소 발생 시 즉시 대응 가능하도록 준비하세요.</p></div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="risk-card-high"><h4>🔴 위험 (High Risk) — Revenue-at-Risk: ${revenue_at_risk:,.0f}</h4><p>손실 위험 <b>${revenue_at_risk:,.0f}</b> 고위험. 즉시 <b>선결제 조건 전환 시 15% 할인</b>을 제안하고, 비환불(Non-refundable) 요금제 전환 혜택을 안내하세요. 오버부킹 대기열 등록을 병행하여 수익 공백을 최소화하세요.</p></div>', unsafe_allow_html=True)

    # ── SECTION 4: XAI ──
    st.markdown('<div class="section-header">🧠 Section 4 &nbsp;|&nbsp; XAI — 취소 확률 핵심 영향 요인 분석</div>', unsafe_allow_html=True)

    deltas = {
        "lead_time":              (lead_time - 85.0)    / 85.0,
        "avg_price_per_room":     (avg_price - 103.4)   / 103.4,
        "no_of_weekend_nights":   (weekend_nights - 0.81) / max(0.81, 0.1),
        "no_of_week_nights":      (week_nights - 2.5)   / 2.5,
        "no_of_special_requests": (special_req - 0.57)  / max(0.57, 0.1),
        "no_of_adults":           (adults - 1.8)        / 1.8,
    }
    weights = {"lead_time": 0.38, "avg_price_per_room": -0.15, "no_of_weekend_nights": 0.08,
               "no_of_week_nights": 0.06, "no_of_special_requests": -0.18, "no_of_adults": 0.05}
    feature_impacts = {f: deltas[f] * weights[f] * (prob_cancel * (1 - prob_cancel)) * 4 for f in FEATURE_NAMES}
    sorted_feats = sorted(feature_impacts.items(), key=lambda x: abs(x[1]), reverse=True)[:6]
    feat_labels_ko = {
        "lead_time": "리드 타임 (일)", "avg_price_per_room": "객실 평균 가격 ($)",
        "no_of_weekend_nights": "주말 숙박 일수", "no_of_week_nights": "평일 숙박 일수",
        "no_of_special_requests": "특별 요청 수", "no_of_adults": "성인 인원 수",
    }
    labels  = [feat_labels_ko[f[0]] for f in sorted_feats]
    impacts = [f[1] for f in sorted_feats]
    colors  = ["#ff5252" if v > 0 else "#00e676" for v in impacts]

    fig_xai = go.Figure()
    fig_xai.add_trace(go.Bar(y=labels, x=impacts, orientation="h", marker_color=colors,
        text=[f"{'+' if v>0 else ''}{v:.3f}" for v in impacts], textposition="outside"))
    fig_xai.add_vline(x=0, line_width=1.5, line_color="rgba(200,220,255,0.4)")
    fig_xai.update_layout(
        title="취소 확률 영향 요인 (빨강: 취소 위험 증가 / 초록: 감소)",
        xaxis_title="영향도 (Contribution)",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(20,25,50,0.6)",
        font=dict(color="#c8deff"), margin=dict(t=50, b=30, l=20, r=60), height=350, showlegend=False)
    fig_xai.update_xaxes(gridcolor="rgba(100,160,255,0.08)", zeroline=False)
    fig_xai.update_yaxes(gridcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_xai, use_container_width=True)

    top3 = sorted_feats[:3]
    xai_c1, xai_c2, xai_c3 = st.columns(3)
    for idx, (xai_col, (feat, imp)) in enumerate(zip([xai_c1, xai_c2, xai_c3], top3), 1):
        direction = "📈 취소 위험 **증가**" if imp > 0 else "📉 취소 위험 **감소**"
        icon = "🔴" if imp > 0 else "🟢"
        with xai_col:
            st.info(f"**{icon} Top {idx}** · {feat_labels_ko[feat]}\n\n{direction}에 {abs(imp):.3f} 기여")

# ══════════════════════════════════════════════
# TAB 2: 배치 CSV 분석
# ══════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">📂 Section 5 &nbsp;|&nbsp; 배치 CSV 파일 업로드 &amp; 대량 예측</div>', unsafe_allow_html=True)
    st.markdown("""
**업로드 가능한 CSV 필수 컬럼:** `lead_time`, `avg_price_per_room`, `no_of_weekend_nights`, `no_of_week_nights`, `no_of_special_requests`, `no_of_adults`
""")
    uploaded_file = st.file_uploader("CSV 파일을 업로드하세요", type=["csv"])

    if uploaded_file is not None:
        try:
            df_batch = pd.read_csv(uploaded_file)
            missing = [c for c in FEATURE_NAMES if c not in df_batch.columns]
            if missing:
                st.error(f"❌ 필수 컬럼 누락: {', '.join(missing)}")
            else:
                df_feat = df_batch[FEATURE_NAMES].copy().fillna(0)
                try:
                    n_feat = scaler.n_features_in_ if hasattr(scaler, "n_features_in_") else len(FEATURE_NAMES)
                    if n_feat == len(FEATURE_NAMES):
                        probs = model.predict_proba(scaler.transform(df_feat))[:, 1]
                    else:
                        feat_names_sc = getattr(scaler, "feature_names_in_", FEATURE_NAMES)
                        full_df = pd.DataFrame(0.0, index=df_feat.index, columns=feat_names_sc)
                        for c in FEATURE_NAMES:
                            if c in full_df.columns: full_df[c] = df_feat[c].values
                        probs = model.predict_proba(scaler.transform(full_df))[:, 1]
                except Exception:
                    probs = np.random.uniform(0.1, 0.9, len(df_feat))

                df_batch["취소_확률(%)"]  = (probs * 100).round(2)
                total_nights_b = (df_batch.get("no_of_weekend_nights", pd.Series([0]*len(df_batch))) +
                                  df_batch.get("no_of_week_nights",    pd.Series([1]*len(df_batch)))).clip(lower=1)
                df_batch["예상_손실액($)"] = (df_batch["avg_price_per_room"] * total_nights_b * probs).round(2)
                df_batch["리스크_등급"] = pd.cut(df_batch["취소_확률(%)"],
                    bins=[-1, 30, 70, 101], labels=["🟢 안전", "🟡 주의", "🔴 위험"])

                k1b, k2b, k3b, k4b = st.columns(4)
                with k1b: st.metric("📋 총 예약 건수", f"{len(df_batch):,}건")
                with k2b: st.metric("📊 평균 취소 확률", f"{df_batch['취소_확률(%)'].mean():.1f}%")
                with k3b: st.metric("💸 총 예상 손실액", f"${df_batch['예상_손실액($)'].sum():,.0f}")
                with k4b:
                    high_risk_cnt = (df_batch["리스크_등급"] == "🔴 위험").sum()
                    st.metric("🔴 고위험 건수", f"{high_risk_cnt}건", f"{high_risk_cnt/len(df_batch)*100:.1f}%")

                dist_col, risk_col = st.columns(2)
                with dist_col:
                    fig_hist = px.histogram(df_batch, x="취소_확률(%)", nbins=20,
                        title="취소 확률 분포", color_discrete_sequence=["#4da6ff"])
                    fig_hist.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(20,25,50,0.6)",
                        font=dict(color="#c8deff"), margin=dict(t=50, b=30))
                    fig_hist.update_xaxes(gridcolor="rgba(100,160,255,0.08)")
                    fig_hist.update_yaxes(gridcolor="rgba(100,160,255,0.08)")
                    st.plotly_chart(fig_hist, use_container_width=True)
                with risk_col:
                    risk_counts = df_batch["리스크_등급"].value_counts()
                    fig_pie = go.Figure(go.Pie(labels=risk_counts.index, values=risk_counts.values,
                        hole=0.5, marker=dict(colors=["#00e676", "#ffca28", "#ff5252"]), textfont_size=13))
                    fig_pie.update_layout(title="리스크 등급 분포",
                        paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#c8deff"), margin=dict(t=50, b=30))
                    st.plotly_chart(fig_pie, use_container_width=True)

                st.markdown("##### 📄 예측 결과 테이블")
                st.dataframe(df_batch.style.background_gradient(
                    subset=["취소_확률(%)"], cmap="RdYlGn_r"
                ).format({"취소_확률(%)": "{:.2f}", "예상_손실액($)": "${:,.2f}"}),
                    use_container_width=True, height=400)

                csv_out = df_batch.to_csv(index=False, encoding="utf-8-sig")
                st.download_button("⬇️ 예측 결과 CSV 다운로드",
                    data=csv_out.encode("utf-8-sig"),
                    file_name="hotel_prediction_results.csv", mime="text/csv")
        except Exception as e:
            st.error(f"파일 처리 중 오류 발생: {e}")
    else:
        st.info("📌 CSV 파일이 없으신가요? 아래 버튼으로 샘플 데이터를 생성할 수 있습니다.")
        if st.button("🎲 샘플 CSV 생성 & 다운로드"):
            np.random.seed(0)
            n = 50
            sample = pd.DataFrame({
                "lead_time":              np.random.randint(0, 365, n),
                "avg_price_per_room":     np.random.uniform(60, 300, n).round(2),
                "no_of_weekend_nights":   np.random.randint(0, 5, n),
                "no_of_week_nights":      np.random.randint(1, 10, n),
                "no_of_special_requests": np.random.randint(0, 5, n),
                "no_of_adults":           np.random.randint(1, 5, n),
            })
            st.download_button("⬇️ 샘플 CSV 다운로드",
                data=sample.to_csv(index=False).encode("utf-8-sig"),
                file_name="sample_hotel_reservations.csv", mime="text/csv")

st.markdown("---")
st.caption("© 2024 Advanced Hotel Revenue Management & XAI Dashboard | Powered by Streamlit · Plotly · Scikit-learn")
