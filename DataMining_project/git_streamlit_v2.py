import streamlit as st
import pandas as pd
import plotly.express as px
import openai  # pip install openai
from github import Github  # pip install PyGithub

# ----------------------------------------------------
# [0] 로컬 LLM (LM Studio) 클라이언트 설정 및 함수 정의
# ----------------------------------------------------
client = openai.OpenAI(base_url="http://localhost:1234/v1", api_key="lm-studio")

def generate_ai_report(dev_name, dev_data, commit_messages, is_live=False):
    # 실시간 데이터 여부에 따라 프롬프트를 살짝 최적화합니다.
    context_type = "실시간 GitHub 라이브" if is_live else "과거 누적 통계"
    
    system_prompt = (
        f"당신은 GitHub 로그 분석에 특화된 시니어 HR 에이전트입니다. "
        f"개발자의 {context_type} 데이터와 커밋 메시지 문맥을 심층 추론(Thinking)하여 "
        f"번아웃의 구체적인 원인을 분석하고, 관리자를 위한 맞춤형 처방을 제공하세요."
    )
    
    user_prompt = f"""
    [분석 대상 개발자]: {dev_name} ({context_type} 분석)
    [탐지된 정량 지표]: {dev_data}
    [최근 작성한 커밋 메시지 목록]: {commit_messages}
    
    위 데이터를 바탕으로 이 개발자가 현재 겪고 있는 스트레스/번아웃 원인을 커밋 메시지 문맥(예: 다급함, 잦은 에러 수정, 주말 근무 뉘앙스 등)에서 찾아 분석하고, PM이 취해야 할 행동 가이드를 한글로 작성해줘.
    """
    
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
# 📦 Streamlit 세션 상태(Session State) 초기화
# ----------------------------------------------------
if 'fetched_commits_df' not in st.session_state:
    st.session_state['fetched_commits_df'] = None  
if 'commit_messages_text' not in st.session_state:
    st.session_state['commit_messages_text'] = ""


# ----------------------------------------------------
# [1] 기존 데이터 로드 함수 (가상 과거 데이터)
# ----------------------------------------------------
@st.cache_data
def load_data():
    try:
        return pd.read_csv("./data/burnout_processed_data.csv")
    except:
        st.error("5단계의 burnout_df를 './data/burnout_processed_data.csv'로 먼저 저장해주세요!")
        return None

df = load_data()


if df is not None:
    df = df.sort_values(by="year_week")

    # ----------------------------------------------------
    # [2] 대시보드 타이틀 및 사이드바 (🔍 검색형 필터)
    # ----------------------------------------------------
    st.title("📊 개발 팀 협업 건강도 및 번아웃 예측 대시보드")
    st.markdown("개발자의 커밋 패턴(심야/주말 비율 및 커밋 양)을 분석하여 팀의 위험 신호를 감지합니다.")
    st.write("---")

    st.sidebar.header("🔍 프로젝트 검색 및 필터")
    repo_list = ["전체보기"] + list(df["repo_name"].unique())
    selected_repo = st.sidebar.selectbox("📂 프로젝트 선택 (이름 검색 가능)", repo_list)

    if selected_repo == "전체보기":
        filtered_df = df
    else:
        filtered_df = df[df["repo_name"] == selected_repo]

    # 🌐 사이드바 실시간 GitHub 연동 (Public)
    st.sidebar.write("---")
    st.sidebar.header("🌐 실시간 GitHub 연동 (Public)")
    github_repo_path = st.sidebar.text_input("📁 오픈소스 저장소 경로 (owner/repo)", placeholder="예: python/cpython")

    if st.sidebar.button("🚀 실시간 커밋 메시지 가져오기"):
        if not github_repo_path:
            st.sidebar.error("저장소 경로를 입력해야 합니다!")
        else:
            with st.sidebar.spinner("GitHub API로부터 실시간 데이터를 가져오는 중..."):
                try:
                    g = Github()
                    repo = g.get_repo(github_repo_path)
                    commits = repo.get_commits()

                    commit_list = []
                    # 라이브 분석을 위해 최근 50개의 커밋을 긁어옵니다.
                    for c in commits[:50]:
                        if c.commit.author is None or c.commit.author.date is None:
                            continue
                        date_obj = c.commit.author.date
                        hour = date_obj.hour
                        weekday = date_obj.weekday()
                        
                        is_late_night = 1 if (hour >= 22 or hour < 6) else 0
                        is_weekend = 1 if weekday >= 5 else 0

                        commit_list.append({
                            "날짜": date_obj.strftime('%Y-%m-%d %H:%M'),
                            "작성자": c.commit.author.name,
                            "메시지": c.commit.message.strip(),
                            "is_late_night": is_late_night,
                            "is_weekend": is_weekend
                        })

                    if commit_list:
                        st.session_state['fetched_commits_df'] = pd.DataFrame(commit_list)
                        st.sidebar.success("✅ 실시간 커밋 동기화 성공!")
                    else:
                        st.sidebar.warning("저장소에 커밋 내역이 존재하지 않습니다.")
                        
                except Exception as e:
                    st.sidebar.error(f"연동 실패: {e}\n경로를 다시 확인해주세요.")


    # ----------------------------------------------------
    # [3] 메인 화면 - 1층: 전체 요약 지표 (KPI Metrics)
    # ----------------------------------------------------
    st.subheader("📌 팀 건강도 요약 리포트 (과거 분석 데이터)")
    col1, col2, col3, col4 = st.columns(4)

    total_devs = filtered_df["author_name"].nunique()
    latest_week = filtered_df["year_week"].max()
    latest_df = filtered_df[filtered_df["year_week"] == latest_week]
    
    danger_count = len(latest_df[latest_df["risk_level"] == "위험 (Danger)"])
    warning_count = len(latest_df[latest_df["risk_level"] == "주의 (Warning)"])

    with col1: st.metric(label="총 참여 개발자 수", value=f"{total_devs}명")
    with col2: st.metric(label="🔥 위험 (Danger) 개발자 수", value=f"{danger_count}명")
    with col3: st.metric(label="⚠️ 주의 (Warning) 개발자 수", value=f"{warning_count}명")
    with col4: st.metric(label="🗓️ 분석된 최신 주차", value=latest_week)
    st.write("---")


    # ----------------------------------------------------
    # [4] 메인 화면 - 2층: 위험군 리스트 및 프로젝트 현황
    # ----------------------------------------------------
    left_col, right_col = st.columns(2)
    with left_col:
        st.subheader("🚨 실시간 관리가 필요한 위험군 목록")
        danger_list = latest_df[latest_df["risk_level"].isin(["위험 (Danger)", "주의 (Warning)"])][
            ["author_name", "burnout_score", "risk_level"]
        ].sort_values(by="burnout_score", ascending=False)
        if not danger_list.empty: st.dataframe(danger_list, use_container_width=True, hide_index=True)
        else: st.success("✅ 현재 위험군으로 감지된 개발자가 없습니다.")
    with right_col:
        st.subheader("📈 주차별 번아웃 지수 변화 추이")
        trend_df = filtered_df.groupby("year_week")["burnout_score"].mean().reset_index()
        fig_trend = px.line(trend_df, x="year_week", y="burnout_score")
        st.plotly_chart(fig_trend, use_container_width=True)
    st.write("---")


    # ----------------------------------------------------
    # [5] 메인 화면 - 3층: 과거 데이터 기반 개별 개발자 분석 & AI 진단
    # ----------------------------------------------------
    st.subheader("👤 과거 데이터 기반 개별 심층 모니터링")
    dev_list = filtered_df["author_name"].unique()
    selected_dev = st.selectbox("분석할 개발자를 선택하세요 (이름 검색 가능):", dev_list)

    dev_df = filtered_df[filtered_df["author_name"] == selected_dev]
    dev_col1, dev_col2 = st.columns(2)
    with dev_col1:
        fig_dev_score = px.bar(dev_df, x="year_week", y="burnout_score", color="risk_level",
                               color_discrete_map={"정상 (Stable)": "green", "주의 (Warning)": "orange", "위험 (Danger)": "red"})
        st.plotly_chart(fig_dev_score, use_container_width=True)
    with dev_col2:
        fig_pattern = px.line(dev_df, x="year_week", y=["late_night_ratio", "weekend_ratio"])
        st.plotly_chart(fig_pattern, use_container_width=True)

    # 과거 데이터 기반 AI 진단 버튼
    if st.button(f"🤖 {selected_dev} 개발자 과거 통계 기반 리포트 생성"):
        with st.spinner("LM Studio에서 분석 중..."):
            dev_stats = dev_df[['z_commits', 'z_late_night', 'z_weekend']].tail(1).to_string()
            ai_report = generate_ai_report(dev_name=selected_dev, dev_data=dev_stats, commit_messages="과거 지표 데이터 분석입니다.", is_live=False)
            st.info(ai_report)


    # ----------------------------------------------------
    # 🔥 [중요 업데이트] 메인 화면 - 5층: 실시간 깃허브 대시보드 + "실시간 AI 정밀 진단"
    # ----------------------------------------------------
    if st.session_state['fetched_commits_df'] is not None:
        st.write("---")
        st.subheader("🌐 [LIVE] 실시간 GitHub 데이터 기반 번아웃 예측 및 AI 소견")
        st.markdown(f"방금 **'{github_repo_path}'**에서 연동한 실시간 로그 기반 분석 데이터입니다.")
        
        live_df = st.session_state['fetched_commits_df']
        
        # 실시간 통계 계산
        live_summary = live_df.groupby("작성자").agg(
            총커밋수=("메시지", "count"),
            야근커밋수=("is_late_night", "sum"),
            주말커밋수=("is_weekend", "sum")
        ).reset_index()
        
        live_summary["야근비율(%)"] = ((live_summary["야근커밋수"] / live_summary["총커밋수"]) * 100).round(1)
        live_summary["주말비율(%)"] = ((live_summary["주말커밋수"] / live_summary["총커밋수"]) * 100).round(1)
        live_summary["실시간_번아웃_지수"] = ((live_summary["야근비율(%)"] + live_summary["주말비율(%)"]) / 2).round(1)
        
        def classify_live_risk(score):
            if score >= 40: return "위험 (Danger)"
            elif score >= 15: return "주의 (Warning)"
            return "정상 (Stable)"
        live_summary["위험도"] = live_summary["실시간_번아웃_지수"].apply(classify_live_risk)
        live_summary = live_summary.sort_values(by="실시간_번아웃_지수", ascending=False)

        # 실시간 차트 시각화
        live_chart_col, live_table_col = st.columns([3, 2])
        with live_chart_col:
            fig_live = px.bar(live_summary, x="작성자", y="실시간_번아웃_지수", color="위험도",
                               color_discrete_map={"정상 (Stable)": "green", "주의 (Warning)": "orange", "위험 (Danger)": "red"},
                               title="📊 실시간 수집 데이터 기준 개발자별 번아웃 점수")
            st.plotly_chart(fig_live, use_container_width=True)
        with live_table_col:
            st.markdown("##### 📝 실시간 데이터 명세")
            st.dataframe(live_summary[["작성자", "총커밋수", "야근비율(%)", "주말비율(%)", "위험도"]], use_container_width=True, hide_index=True)

        # ✨ [핵심 추가] 실시간 가져온 데이터 전용 AI 정밀 소견 기능
        st.markdown("#### 🔮 [LIVE] 실시간 커밋 메시지 기반 AI 심층 분석")
        st.markdown("깃허브 라이브 로그에서 탐지된 개발자를 선택하면, 해당 개발자가 작성한 **실제 커밋 메시지들의 텍스트 문맥**을 분석합니다.")
        
        # 실시간 데이터에 존재하는 개발자 목록만 따로 추출 (검색 가능 selectbox)
        live_dev_list = live_summary["작성자"].unique()
        selected_live_dev = st.selectbox("실시간 분석할 깃허브 개발자 선택 (이름 검색 가능):", live_dev_list, key="live_dev_select")
        
        if st.button(f"🤖 [LIVE] {selected_live_dev} 개발자 실시간 커밋 문맥 소견서 생성"):
            with st.spinner(f"Gemma 4 모델이 {selected_live_dev} 개발자의 실시간 커밋 메시지를 해독 중..."):
                
                # 1. 선택한 개발자의 실시간 정량 지표 추출
                dev_live_row = live_summary[live_summary["작성자"] == selected_live_dev].iloc[0]
                live_stats_text = (
                    f"총 커밋 수: {dev_live_row['총커밋수']}개, "
                    f"야근 비율: {dev_live_row['야근비율(%)']}%, "
                    f"주말 근무 비율: {dev_live_row['주말비율(%)']}%, "
                    f"예측 위험 등급: {dev_live_row['위험도']}"
                )
                
                # 2. ★선택한 개발자가 작성한 진짜 실시간 커밋 메시지만 필터링하여 결합★
                dev_specific_commits = live_df[live_df["작성자"] == selected_live_dev]["메시지"].tolist()
                live_commit_messages = " | ".join(dev_specific_commits)
                
                # 3. AI 모델 호출 (실시간 플래그 True)
                ai_live_report = generate_ai_report(
                    dev_name=selected_live_dev,
                    dev_data=live_stats_text,
                    commit_messages=live_commit_messages,
                    is_live=True
                )
                
                # 4. 결과 출력
                st.success(f"📋 [실시간 진단 결과] {selected_live_dev} 개발자 소견서")
                st.info(ai_live_report)

        with st.expander("🔍 실시간으로 가져온 원본 라이브 커밋 로그 전체 보기"):
            st.dataframe(live_df[["날짜", "작성자", "메시지"]], use_container_width=True, hide_index=True)