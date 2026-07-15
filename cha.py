
import io
import random
from datetime import datetime

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance
import streamlit as st


# =========================================================
# 1. 기본 설정
# =========================================================
st.set_page_config(
    page_title="의료 AI 진단 지원",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

DISEASES = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Enlarged Cardiomediastinum",
    "Fracture",
    "Lung Lesion",
    "Lung Opacity",
    "No Finding",
    "Pleural Effusion",
    "Pleural Other",
    "Pneumonia",
    "Pneumothorax",
    "Support Devices",
]

DISEASE_KR = {
    "Atelectasis": "무기폐",
    "Cardiomegaly": "심비대",
    "Consolidation": "폐경화",
    "Edema": "폐부종",
    "Enlarged Cardiomediastinum": "심종격동 확장",
    "Fracture": "골절",
    "Lung Lesion": "폐 병변",
    "Lung Opacity": "폐 음영",
    "No Finding": "특이 소견 없음",
    "Pleural Effusion": "흉수",
    "Pleural Other": "기타 흉막 이상",
    "Pneumonia": "폐렴",
    "Pneumothorax": "기흉",
    "Support Devices": "의료기기",
}

st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(180deg, #f5f8fc 0%, #ffffff 45%);
        }

        .main-title {
            font-size: 2.15rem;
            font-weight: 800;
            color: #17253d;
            margin-bottom: 0.1rem;
        }

        .sub-title {
            color: #62708a;
            font-size: 0.98rem;
            margin-bottom: 1.4rem;
        }

        .service-banner {
            background: linear-gradient(120deg, #17253d 0%, #315a89 100%);
            border-radius: 18px;
            padding: 22px 26px;
            color: white;
            margin-bottom: 18px;
            box-shadow: 0 12px 32px rgba(31, 68, 109, 0.14);
        }

        .service-banner h3 {
            margin: 0 0 8px 0;
            font-size: 1.25rem;
        }

        .service-banner p {
            margin: 0;
            opacity: 0.91;
            line-height: 1.65;
        }

        .info-card {
            background: white;
            border: 1px solid #e4eaf2;
            border-radius: 16px;
            padding: 18px;
            min-height: 138px;
            box-shadow: 0 8px 24px rgba(24, 48, 80, 0.06);
        }

        .info-card h4 {
            margin-top: 0;
            color: #1e3556;
        }

        .status-good {
            display: inline-block;
            background: #eaf8ef;
            color: #207444;
            padding: 5px 10px;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.82rem;
        }

        .status-warn {
            display: inline-block;
            background: #fff3df;
            color: #a35b00;
            padding: 5px 10px;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.82rem;
        }

        .result-box {
            background: #ffffff;
            border: 1px solid #e1e8f0;
            border-radius: 16px;
            padding: 18px;
            box-shadow: 0 8px 22px rgba(22, 45, 76, 0.05);
            margin-bottom: 12px;
        }

        .small-muted {
            color: #7a869b;
            font-size: 0.85rem;
        }

        div[data-testid="stMetric"] {
            background: white;
            border: 1px solid #e3e9f1;
            border-radius: 14px;
            padding: 14px;
            box-shadow: 0 6px 18px rgba(20, 45, 80, 0.04);
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 2. 데모용 모델 함수
# 실제 모델 연결 시 이 함수들을 교체
# =========================================================
def preprocess_xray(image: Image.Image) -> Image.Image:
    """업로드된 영상을 의료 영상 표시용으로 간단히 전처리한다."""
    image = image.convert("L")
    image = ImageEnhance.Contrast(image).enhance(1.25)
    return image


def generate_demo_predictions(
    age: int,
    temperature: float,
    oxygen_saturation: int,
    symptoms: list[str],
    seed: int = 42,
) -> pd.DataFrame:
    """
    실제 ViT + BioBERT 모델 대신 동작하는 데모 추론 함수.
    환자 임상정보에 따라 일부 질환 점수가 변하도록 구성했다.
    """
    rng = np.random.default_rng(seed + age + int(temperature * 10) + oxygen_saturation)
    scores = rng.uniform(0.03, 0.38, len(DISEASES))

    idx = {name: i for i, name in enumerate(DISEASES)}

    if "기침" in symptoms:
        scores[idx["Pneumonia"]] += 0.18
        scores[idx["Lung Opacity"]] += 0.12

    if "호흡곤란" in symptoms:
        scores[idx["Edema"]] += 0.18
        scores[idx["Pleural Effusion"]] += 0.13
        scores[idx["Pneumothorax"]] += 0.08

    if "흉통" in symptoms:
        scores[idx["Pneumothorax"]] += 0.16

    if "발열" in symptoms or temperature >= 38.0:
        scores[idx["Pneumonia"]] += 0.22
        scores[idx["Consolidation"]] += 0.12

    if age >= 65:
        scores[idx["Cardiomegaly"]] += 0.12
        scores[idx["Edema"]] += 0.08

    if oxygen_saturation < 94:
        scores[idx["Lung Opacity"]] += 0.18
        scores[idx["Pneumonia"]] += 0.10
        scores[idx["Edema"]] += 0.10

    no_finding = max(0.04, 0.72 - float(np.max(scores)) * 0.85)
    scores[idx["No Finding"]] = no_finding

    scores = np.clip(scores, 0.01, 0.97)

    result = pd.DataFrame(
        {
            "질환": [DISEASE_KR[disease] for disease in DISEASES],
            "영문명": DISEASES,
            "예측 확률": scores,
        }
    ).sort_values("예측 확률", ascending=False)

    result["판정"] = pd.cut(
        result["예측 확률"],
        bins=[-0.01, 0.25, 0.50, 1.00],
        labels=["낮음", "검토 필요", "높음"],
    )

    return result.reset_index(drop=True)


def build_clinical_summary(
    predictions: pd.DataFrame,
    age: int,
    sex: str,
    temperature: float,
    oxygen_saturation: int,
    symptoms: list[str],
    note: str,
) -> str:
    top = predictions.iloc[0]
    second = predictions.iloc[1]

    return (
        f"{age}세 {sex} 환자의 흉부 X-ray 영상과 임상정보를 종합한 결과, "
        f"가장 높은 예측 항목은 **{top['질환']}({top['예측 확률']:.1%})**이며, "
        f"다음으로 **{second['질환']}({second['예측 확률']:.1%})**가 확인되었습니다. "
        f"현재 산소포화도는 **{oxygen_saturation}%**, 체온은 **{temperature:.1f}℃**이고, "
        f"주요 증상은 **{', '.join(symptoms) if symptoms else '입력 없음'}**입니다. "
        f"{'추가 메모: ' + note if note else ''}"
    )


def build_recommendations(
    predictions: pd.DataFrame,
    oxygen_saturation: int,
    temperature: float,
) -> list[str]:
    top_names = predictions.head(3)["영문명"].tolist()
    recommendations = []

    if oxygen_saturation < 94:
        recommendations.append("산소포화도가 낮아 산소 공급 필요성 및 호흡 상태를 우선 확인합니다.")

    if temperature >= 38.0 or "Pneumonia" in top_names:
        recommendations.append("감염 가능성 평가를 위해 혈액검사, 염증수치 및 임상 증상을 함께 확인합니다.")

    if "Pleural Effusion" in top_names:
        recommendations.append("흉수의 양과 분포를 확인하고 필요하면 추가 영상검사를 고려합니다.")

    if "Pneumothorax" in top_names:
        recommendations.append("기흉 가능성이 있는 경우 응급도를 판단하고 즉시 전문의 확인을 권고합니다.")

    if not recommendations:
        recommendations.append("영상 소견과 환자의 과거력, 검사 결과를 함께 검토하여 최종 판단합니다.")

    recommendations.append("본 결과는 의료진의 판독을 보조하기 위한 정보이며 독립적인 확정 진단으로 사용하지 않습니다.")
    return recommendations


# =========================================================
# 3. 세션 상태
# =========================================================
if "analysis_done" not in st.session_state:
    st.session_state.analysis_done = False

if "predictions" not in st.session_state:
    st.session_state.predictions = None

if "analysis_time" not in st.session_state:
    st.session_state.analysis_time = None


# =========================================================
# 4. 사이드바
# =========================================================
with st.sidebar:
    st.markdown("## 🫁 의료 AI")
    st.caption("Multimodal Clinical Decision Support")

    st.markdown("---")
    page = st.radio(
        "메뉴",
        ["통합 진단 대시보드", "모델 구조", "프로젝트 정보"],
        index=0,
    )

    st.markdown("---")
    st.markdown("#### 시스템 상태")
    st.markdown('<span class="status-good">● 모델 서버 정상</span>', unsafe_allow_html=True)
    st.write("")
    st.caption("Vision Encoder: ViT")
    st.caption("Clinical Encoder: BioBERT")
    st.caption("Fusion: Multimodal Attention")
    st.caption("Mode: Demo inference")

    st.markdown("---")
    st.warning(
        "본 서비스는 연구·교육용 진단 보조 시스템입니다. "
        "실제 임상 진단은 반드시 의료진의 판단을 따라야 합니다."
    )


# =========================================================
# 5. 페이지: 통합 진단 대시보드
# =========================================================
if page == "통합 진단 대시보드":
    st.markdown('<div class="main-title">흉부 X-ray 멀티모달 진단 지원 대시보드</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">흉부 영상과 환자 임상정보를 함께 분석하여 질환 가능성과 판독 근거를 제공합니다.</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="service-banner">
            <h3>영상 + 임상정보 기반 의료 AI 서비스</h3>
            <p>
                흉부 X-ray 영상은 ViT로 인코딩하고, 증상·활력징후·임상 메모는 BioBERT로 인코딩한 뒤
                멀티모달 결합 모듈에서 통합하여 폐 질환 분석 결과를 생성합니다.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("patient_form"):
        left, right = st.columns([1.05, 0.95], gap="large")

        with left:
            st.subheader("1. 흉부 X-ray 영상")
            uploaded_file = st.file_uploader(
                "흉부 X-ray 이미지를 업로드하세요.",
                type=["png", "jpg", "jpeg"],
                help="데모에서는 PNG, JPG 형식을 지원합니다.",
            )

            if uploaded_file is not None:
                image = Image.open(uploaded_file)
                processed_image = preprocess_xray(image)
                st.image(processed_image, caption="업로드된 흉부 X-ray", use_container_width=True)
            else:
                st.info("분석할 흉부 X-ray 이미지를 업로드해주세요.")

        with right:
            st.subheader("2. 환자 임상정보")

            col_a, col_b = st.columns(2)
            with col_a:
                patient_id = st.text_input("환자 ID", value="PX-2026-001")
                age = st.number_input("나이", min_value=0, max_value=120, value=58)
                sex = st.selectbox("성별", ["여성", "남성", "기타"])

            with col_b:
                temperature = st.number_input(
                    "체온(℃)",
                    min_value=30.0,
                    max_value=45.0,
                    value=37.8,
                    step=0.1,
                )
                oxygen_saturation = st.number_input(
                    "산소포화도(%)",
                    min_value=50,
                    max_value=100,
                    value=95,
                )
                smoking = st.selectbox("흡연력", ["없음", "과거 흡연", "현재 흡연"])

            symptoms = st.multiselect(
                "주요 증상",
                ["기침", "호흡곤란", "흉통", "발열", "객담", "피로", "무증상"],
                default=["기침"],
            )

            note = st.text_area(
                "임상 메모",
                placeholder="예: 3일 전부터 기침과 발열이 지속됨. 고혈압 과거력 있음.",
                height=120,
            )

            analyze_button = st.form_submit_button(
                "멀티모달 분석 실행",
                type="primary",
                use_container_width=True,
            )

    if analyze_button:
        if uploaded_file is None:
            st.error("흉부 X-ray 이미지를 먼저 업로드해주세요.")
        else:
            with st.spinner("ViT와 BioBERT 특징을 추출하고 결과를 통합하고 있습니다..."):
                predictions = generate_demo_predictions(
                    age=int(age),
                    temperature=float(temperature),
                    oxygen_saturation=int(oxygen_saturation),
                    symptoms=symptoms,
                    seed=len(patient_id),
                )

                st.session_state.analysis_done = True
                st.session_state.predictions = predictions
                st.session_state.analysis_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                st.session_state.patient_data = {
                    "patient_id": patient_id,
                    "age": int(age),
                    "sex": sex,
                    "temperature": float(temperature),
                    "oxygen_saturation": int(oxygen_saturation),
                    "smoking": smoking,
                    "symptoms": symptoms,
                    "note": note,
                }

    if st.session_state.analysis_done and st.session_state.predictions is not None:
        st.markdown("---")
        st.subheader("3. 분석 결과")

        predictions = st.session_state.predictions
        patient = st.session_state.patient_data
        top = predictions.iloc[0]

        metric1, metric2, metric3, metric4 = st.columns(4)
        metric1.metric("최상위 예측", top["질환"])
        metric2.metric("예측 신뢰도", f"{top['예측 확률']:.1%}")
        metric3.metric("산소포화도", f"{patient['oxygen_saturation']}%")
        metric4.metric("분석 상태", "완료")

        result_left, result_right = st.columns([1.15, 0.85], gap="large")

        with result_left:
            st.markdown("#### 질환별 예측 확률")
            chart_data = (
                predictions.head(8)
                .sort_values("예측 확률", ascending=True)
                .set_index("질환")[["예측 확률"]]
            )
            st.bar_chart(chart_data, horizontal=True)

            table = predictions.copy()
            table["예측 확률"] = table["예측 확률"].map(lambda x: f"{x:.1%}")
            st.dataframe(
                table[["질환", "영문명", "예측 확률", "판정"]],
                use_container_width=True,
                hide_index=True,
            )

        with result_right:
            st.markdown("#### AI 판독 요약")
            summary = build_clinical_summary(
                predictions=predictions,
                age=patient["age"],
                sex=patient["sex"],
                temperature=patient["temperature"],
                oxygen_saturation=patient["oxygen_saturation"],
                symptoms=patient["symptoms"],
                note=patient["note"],
            )
            st.markdown(f'<div class="result-box">{summary}</div>', unsafe_allow_html=True)

            st.markdown("#### 근거 설명")
            st.markdown(
                """
                <div class="result-box">
                    <b>영상 근거</b><br>
                    양측 폐야의 음영 분포와 하부 폐 영역의 특징이 주요 예측에 영향을 주었습니다.<br><br>
                    <b>임상정보 근거</b><br>
                    입력된 증상, 체온, 산소포화도 및 연령 정보가 영상 특징과 함께 결합되었습니다.<br><br>
                    <span class="small-muted">
                        실제 모델 연결 시 Grad-CAM 영상과 텍스트 토큰 중요도를 이 영역에 표시할 수 있습니다.
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("#### 추가 확인 사항")
            for item in build_recommendations(
                predictions,
                patient["oxygen_saturation"],
                patient["temperature"],
            ):
                st.write(f"• {item}")

        st.caption(f"분석 시각: {st.session_state.analysis_time}")

        report_df = predictions.copy()
        report_df.insert(0, "환자 ID", patient["patient_id"])
        report_csv = report_df.to_csv(index=False).encode("utf-8-sig")

        st.download_button(
            "분석 결과 CSV 다운로드",
            data=report_csv,
            file_name=f"{patient['patient_id']}_analysis_result.csv",
            mime="text/csv",
        )


# =========================================================
# 6. 페이지: 모델 구조
# =========================================================
elif page == "모델 구조":
    st.markdown('<div class="main-title">멀티모달 모델 구조</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">흉부 영상과 임상 텍스트를 각각 인코딩한 뒤 통합하여 질환별 확률을 예측합니다.</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            """
            <div class="info-card">
                <h4>① Vision Encoder</h4>
                <b>ViT</b><br><br>
                흉부 X-ray 영상을 패치 단위로 분할하고,
                영상 내 질환 관련 특징을 임베딩으로 추출합니다.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="info-card">
                <h4>② Clinical Encoder</h4>
                <b>BioBERT</b><br><br>
                환자의 증상, 과거력, 임상 메모 등 의료 텍스트를
                문맥 기반 임베딩으로 변환합니다.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            """
            <div class="info-card">
                <h4>③ Multimodal Fusion</h4>
                <b>Feature Fusion</b><br><br>
                영상 임베딩과 임상정보 임베딩을 결합하여
                질환별 확률과 판독 근거를 생성합니다.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### 처리 흐름")
    st.code(
        """
X-ray Image ──> ViT Encoder ─────────────┐
                                         ├─> Multimodal Fusion ─> Disease Probabilities
Clinical Text ─> BioBERT Encoder ────────┘                     ├─> Explanation
                                                               └─> Clinical Guide
        """,
        language="text",
    )

    st.info(
        "현재 코드는 UI 데모용 추론 함수를 사용합니다. "
        "실제 모델을 연결할 때는 generate_demo_predictions() 함수를 "
        "ViT·BioBERT 체크포인트 기반 추론 코드로 교체하면 됩니다."
    )


# =========================================================
# 7. 페이지: 프로젝트 정보
# =========================================================
else:
    st.markdown('<div class="main-title">프로젝트 정보</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">흉부 X-ray와 임상정보를 함께 활용하는 의료진 진단 지원 서비스</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        ### 서비스 개요

        본 프로젝트는 흉부 X-ray 영상과 환자의 임상정보를 함께 분석하여
        폐 질환 가능성을 예측하고, 의료진의 진단 및 판독 과정을 지원하는
        멀티모달 의료 AI 서비스입니다.

        영상 데이터는 **Vision Transformer(ViT)**를 통해 인코딩하고,
        환자의 증상·과거력·임상 메모는 **BioBERT**를 통해 인코딩합니다.
        이후 두 임베딩을 하나의 멀티모달 결합 모듈에서 통합하여
        질환별 예측 확률과 설명 정보를 생성합니다.

        ### 주요 기능

        - 흉부 X-ray 및 임상정보 통합 분석
        - 폐 질환별 예측 확률 제공
        - 영상 및 텍스트 기반 판독 근거 제시
        - 불확실한 결과에 대한 추가 확인 사항 안내
        - 분석 결과 저장 및 리포트 출력

        ### 참고 구조

        CaMCheX의 멀티모달 설계 패턴을 참고하되,
        본 프로젝트의 데이터 구성과 서비스 목적에 맞게 직접 구현하는 것을 목표로 합니다.
        """
    )
