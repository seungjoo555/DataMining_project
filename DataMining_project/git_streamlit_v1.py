import streamlit as st
import pandas as pd
import plotly.express as px
import openai  # pip install openai

# ----------------------------------------------------
# [0] 로컬 LLM (LM Studio) 클라이언트 설정 및 함수 정의
# ----------------------------------------------------
client = openai.OpenAI(base_url="http://localhost:1234/v1", api_key="lm-studio")

def generate_ai_report(dev_name, dev_data, commit_messages):
    # Gemma 4 12B QAT 모델에 전달할 가이드라인(System Prompt) 작성
    system_prompt = (
        "당신은 GitHub 로그 분석에 특화된 시니어 HR 에이전트입니다. "
        "개발자의 통계 지표(Z-Score)와 커밋 메시지 문맥을 심층 추론(Thinking)하여 "
        "번아웃의 구체적인 원인을 분석하고, 관리자를 위한 맞춤형 처방을 제공하세요."
    )
    
    user_prompt = f"""
    [개발자 이름]: {dev_name}
    [머신러닝 탐지 데이터]: {dev_data}
    [최근 작성한 커밋 메시지 목록]: {commit_messages}
    
    위 데이터를 바탕으로 번아웃 원인을 분석하고 PM 행동 가이드를 한글로 작성해줘.
    """
    
    # 로컬 서버에 로드된 gemma-4-12b-qat 호출
    response = client.chat.completions.create(
        model="google/gemma-4-12b-qat", 
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.7
    )
    return response.choices[0].message.content


# 페이지 기본 설정
st.set_page_config(page_title="개발 팀 건강도 및 번아웃 예측 대시보드", layout="wide")


# ----------------------------------------------------
# [1] 데이터 로드 함수
# ----------------------------------------------------
@st.cache_data
def load_data():
    try:
        return pd.read_csv("./data/burnout_processed_data.csv")
    except:
        st.error("5단계의 burnout_df를 './data/burnout_processed_data.csv'로 먼저 저장해주세요!")
        return None

df = load_data()


# 데이터가 정상적으로 로드된 경우에만 대시보드 화면을 그립니다.
if df is not None:
    # 정렬 (주차 순서대로 정렬해야 시계열 그래프가 이쁘게 나옵니다)
    df = df.sort_values(by="year_week")

    # ----------------------------------------------------
    # [2] 대시보드 타이틀 및 사이드바 (필터링)
    # ----------------------------------------------------
    st.title("📊 개발 팀 협업 건강도 및 번아웃 예측 대시보드")
    st.markdown("개발자의 커밋 패턴(심야/주말 비율 및 커밋 양)을 분석하여 팀의 위험 신호를 감지합니다.")
    st.write("---")

    # 사이드바 필터 설정
    st.sidebar.header("🔍 필터 설정")
    
    # 1. 프로젝트(Repository) 선택
    repo_list = ["전체보기"] + list(df["repo_name"].unique())
    selected_repo = st.sidebar.selectbox("📂 프로젝트 선택", repo_list)

    # 필터링 적용된 데이터셋 정의
    if selected_repo == "전체보기":
        filtered_df = df
    else:
        filtered_df = df[df["repo_name"] == selected_repo]

    # ----------------------------------------------------
    # [3] 메인 화면 - 1층: 전체 요약 지표 (KPI Metrics)
    # ----------------------------------------------------
    st.subheader("📌 팀 건강도 요약 리포트")
    col1, col2, col3, col4 = st.columns(4)

    total_devs = filtered_df["author_name"].nunique()
    # 가장 최근 주차 기준 위험군 산출
    latest_week = filtered_df["year_week"].max()
    latest_df = filtered_df[filtered_df["year_week"] == latest_week]
    
    danger_count = len(latest_df[latest_df["risk_level"] == "위험 (Danger)"])
    warning_count = len(latest_df[latest_df["risk_level"] == "주의 (Warning)"])

    with col1:
        st.metric(label="총 참여 개발자 수", value=f"{total_devs}명")
    with col2:
        st.metric(label="🔥 위험 (Danger) 개발자 수", value=f"{danger_count}명 (이번 주)")
    with col3:
        st.metric(label="⚠️ 주의 (Warning) 개발자 수", value=f"{warning_count}명 (이번 주)")
    with col4:
        st.metric(label="🗓️ 분석된 최신 주차", value=latest_week)

    st.write("---")

    # ----------------------------------------------------
    # [4] 메인 화면 - 2층: 위험군 리스트 및 프로젝트 현황
    # ----------------------------------------------------
    left_col, right_col = st.columns(2)

    with left_col:
        st.subheader("🚨 실시간 관리가 필요한 위험군 목록 (최신 주차)")
        danger_list = latest_df[latest_df["risk_level"].isin(["위험 (Danger)", "주의 (Warning)"])][
            ["author_name", "burnout_score", "risk_level"]
        ].sort_values(by="burnout_score", ascending=False)
        
        if not danger_list.empty:
            st.dataframe(danger_list, use_container_width=True, hide_index=True)
        else:
            st.success("✅ 현재 위험군으로 감지된 개발자가 없습니다. 팀이 건강합니다!")

    with right_col:
        st.subheader("📈 주차별 번아웃 지수 변화 추이")
        trend_df = filtered_df.groupby("year_week")["burnout_score"].mean().reset_index()
        fig_trend = px.line(trend_df, x="year_week", y="burnout_score", title="팀 평균 번아웃 점수 추이")
        st.plotly_chart(fig_trend, use_container_width=True)

    st.write("---")

    # ----------------------------------------------------
    # [5] 메인 화면 - 3층: 개별 개발자 심층 분석 (Deep Dive)
    # ----------------------------------------------------
    st.subheader("👤 개발자 개별 심층 모니터링")
    
    # 개발자 목록 추출 및 선택
    dev_list = filtered_df["author_name"].unique()
    selected_dev = st.selectbox("분석할 개발자를 선택하세요:", dev_list)

    dev_df = filtered_df[filtered_df["author_name"] == selected_dev]

    # 개별 개발자 차트 그리기 (2분할)
    dev_col1, dev_col2 = st.columns(2)

    with dev_col1:
        fig_dev_score = px.bar(dev_df, x="year_week", y="burnout_score", 
                               title=f"👤 {selected_dev} 개발자의 주차별 번아웃 점수 변화",
                               color="risk_level",
                               color_discrete_map={"정상 (Stable)": "green", "주의 (Warning)": "orange", "위험 (Danger)": "red"})
        st.plotly_chart(fig_dev_score, use_container_width=True)

    with dev_col2:
        fig_pattern = px.line(dev_df, x="year_week", y=["late_night_ratio", "weekend_ratio"],
                              title=f"📊 {selected_dev} 개발자의 특근/야근 비율 추이",
                              labels={"value": "비율", "variable": "지표"})
        st.plotly_chart(fig_pattern, use_container_width=True)

    # ----------------------------------------------------
    # 🔥 [중요 수정] 4층: 로컬 LLM 연동 AI 정밀 진단 섹션 배치
    # ----------------------------------------------------
    st.write("---")
    st.subheader(f"🔮 Gemma 4 AI 기반 번아웃 정밀 소견서")
    st.markdown(f"**{selected_dev}** 개발자의 머신러닝 이상 탐지 지표와 활동 이력을 바탕으로 로컬 AI가 심층 추론을 시작합니다.")

    if st.button(f"🤖 {selected_dev} 개발자 정밀 진단 리포트 생성하기"):
        with st.spinner("LM Studio에서 Gemma 4 12B 모델이 심층 추론(Thinking) 중입니다..."):
            # 가장 최근 주차의 Z-Score 지표 추출
            dev_stats = dev_df[['z_commits', 'z_late_night', 'z_weekend']].tail(1).to_string()
            
            # AI 분석 함수 호출 (커밋 메시지는 예시 텍스트로 대체, 데이터셋 구조에 따라 확장 가능)
            ai_report = generate_ai_report(
                dev_name=selected_dev, 
                dev_data=dev_stats, 
                commit_messages="Fix critical memory leak; Emergency bug fix; Refactor VM runtime engine;"
            )
            
            # 결과 출력
            st.info(ai_report)