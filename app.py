from pathlib import Path
from io import BytesIO

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from prepare_dataset import extract_features

st.set_page_config(page_title="EEG Alcohol Classification", page_icon="🧠", layout="wide")

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Train"
LABELS = {0: "Non-alcohol group", 1: "Alcohol group"}
PAGES = ["Home", "Dataset Explorer", "Machine Learning Analysis", "EEG Classifier", "Research Findings"]
COLORS = {LABELS[0]: "#0891B2", LABELS[1]: "#8B5CF6"}

with st.sidebar:
    st.caption("NEUROTECH DEVLAB / RESEARCH")
    st.title("EEG Research Lab")
    page = st.radio("Navigation", PAGES)
    appearance = st.radio("Dashboard appearance", ["Dark", "Light"], horizontal=True)
    st.divider()
    st.caption("Educational research prototype · Not a medical device")

DARK = appearance == "Dark"
BG, PANEL, TEXT, MUTED, BORDER = (
    ("#0B1120", "#182338", "#F1F5F9", "#A8B8CC", "#334155") if DARK else
    ("#F5F8FC", "#FFFFFF", "#17243A", "#475569", "#D7E0EB")
)
ACCENT = "#67E8F9" if DARK else "#0E7490"
TEMPLATE = "plotly_dark" if DARK else "plotly_white"

st.markdown(f"""
<style>
.stApp, [data-testid="stHeader"] {{background: {BG}; color: {TEXT};}}
[data-testid="stSidebar"] {{background: {PANEL}; color: {TEXT};}}
[data-testid="stMetric"] {{background: {PANEL}; border: 1px solid {BORDER};
 border-radius: 14px; padding: 18px;}}
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li,
[data-testid="stMetricLabel"], [data-testid="stMetricValue"], h1, h2, h3,
[data-testid="stRadio"] label, [data-testid="stWidgetLabel"] p {{color: {TEXT} !important;}}
.eyebrow {{color: {ACCENT}; font-size: .78rem; letter-spacing: .17em; font-weight: 700;}}
.hero {{background: {PANEL}; border: 1px solid {BORDER}; border-radius: 18px;
 padding: 24px 28px; margin-bottom: 20px;}}
.hero h1 {{margin: 8px 0; font-size: 2.1rem;}}
.hero p {{color: {MUTED}; margin-bottom: 0;}}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_csv(path, modified):
    return pd.read_csv(path)


def read_csv(filename):
    path = DATA / filename
    if not path.is_file():
        return None
    return load_csv(str(path), path.stat().st_mtime_ns)


def training_data():
    df = read_csv("ml_features.csv")
    if df is None:
        st.error("Missing Train/ml_features.csv. Add the original feature CSV to GitHub.")
        st.stop()
    if "status" not in df or set(df["status"].unique()) != {0, 1}:
        st.error("The feature file must contain status labels 0 and 1.")
        st.stop()
    return df


@st.cache_resource
def fit_model(df):
    X = df.drop(columns="status")
    y = df["status"]
    model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=1)
    model.fit(X, y)
    return model


def chart(fig):
    fig.update_layout(template=TEMPLATE, paper_bgcolor=BG, plot_bgcolor=PANEL,
                      font_color=TEXT, margin=dict(l=15, r=15, t=45, b=15))
    st.plotly_chart(fig, use_container_width=True)


def hero(title, subtitle):
    st.markdown(f'<div class="hero"><div class="eyebrow">NEUROTECH DEVLAB · EEG & MACHINE LEARNING</div>'
                f'<h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def metrics():
    a, b, c, d = st.columns(4)
    a.metric("Spectrogram images", "5,750")
    b.metric("Input features", "27")
    c.metric("RF mean CV accuracy", "87.46%")
    d.metric("Reported ROC-AUC", "0.9441")


if page == "Home":
    hero("EEG Alcohol Classification", "Exploring alcohol-related EEG spectrogram patterns through machine learning.")
    metrics()
    st.subheader("Research question")
    st.write("Can numerical image features distinguish the two labelled groups in the EEG spectrogram dataset?")
    left, right = st.columns(2)
    with left:
        st.subheader("Scientific background")
        st.write("Electroencephalography (EEG) measures electrical activity at the scalp. Spectrograms represent how signal frequency content changes over time. This project analyses image-derived properties rather than raw EEG recordings.")
    with right:
        st.subheader("Methodology")
        st.markdown("1. Convert spectrograms to greyscale.\n2. Normalise pixel intensity and extract image features.\n3. Compare seven classifiers with five-fold stratified cross-validation.\n4. Explore Random Forest predictions in a research demonstration.")
    st.info("This study concerns dataset group labels. It does not detect current intoxication or diagnose alcohol use disorder.")

elif page == "Dataset Explorer":
    hero("Dataset Explorer", "Investigate image-derived features and class distributions.")
    df = training_data()
    features = df.drop(columns="status").columns.tolist()
    display = df.assign(Group=df["status"].map(LABELS))
    a, b, c = st.columns(3)
    a.metric("Images", f"{len(df):,}")
    b.metric("Features", len(features))
    c.metric("Groups", df["status"].nunique())
    counts = display["Group"].value_counts().rename_axis("Group").reset_index(name="Images")
    chart(px.bar(counts, x="Group", y="Images", color="Group", color_discrete_map=COLORS, title="Class distribution"))
    feature = st.selectbox("Choose an image feature", features)
    chart(px.histogram(display, x=feature, color="Group", color_discrete_map=COLORS,
                       barmode="overlay", opacity=0.65, nbins=40, title="Feature distributions by group"))
    chart(px.box(display, x="Group", y=feature, color="Group", color_discrete_map=COLORS,
                 points=False, title="Group comparison"))
    st.subheader("Example spectrograms")
    for col, folder, label in zip(st.columns(2), ["non_alcoholic", "alcoholic"], LABELS.values()):
        with col:
            st.markdown(f"**{label}**")
            directory = DATA / folder
            examples = sorted(p for p in directory.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}) if directory.exists() else []
            if examples:
                selected = st.selectbox("Example image", examples[:50], format_func=lambda p: p.name, key=folder)
                st.image(str(selected), use_container_width=True)
            else:
                st.caption("No source images available in this repository folder.")
    with st.expander("Explore numerical data"):
        st.dataframe(display.head(100), use_container_width=True)
        st.dataframe(df[features].describe().T, use_container_width=True)

elif page == "Machine Learning Analysis":
    hero("Machine Learning Analysis", "Explore the recorded five-fold cross-validation results.")
    metrics()
    results = read_csv("model_comparison.csv")
    if results is not None:
        metric = st.selectbox("Performance metric", ["Accuracy", "Precision", "Recall", "F1"])
        plotted = results.sort_values(metric).copy()
        plotted["Score (%)"] = plotted[metric] * 100
        if metric == "Accuracy":
            plotted["SD (%)"] = plotted["Accuracy_SD"] * 100
        chart(px.bar(plotted, x="Score (%)", y="Model", orientation="h", range_x=[0, 105],
                     error_x="SD (%)" if metric == "Accuracy" else None,
                     color="Score (%)", color_continuous_scale="Teal", title=f"{metric} by classifier"))
        st.dataframe(results.round(4), use_container_width=True, hide_index=True)
    else:
        st.warning("Train/model_comparison.csv is missing.")
    st.caption("Accuracy SD describes variation across the five folds; it is not a confidence interval.")
    a, b = st.columns(2)
    with a:
        st.subheader("Confusion matrix")
        if (DATA / "confusion_matrix.png").is_file():
            st.image(str(DATA / "confusion_matrix.png"), use_container_width=True)
        else:
            cm = np.array([[2582, 293], [428, 2447]])
            chart(px.imshow(cm, x=list(LABELS.values()), y=list(LABELS.values()),
                            text_auto=True, color_continuous_scale="Blues", labels={"x": "Predicted", "y": "Actual", "color": "Images"}))
            st.caption("Previously reported out-of-fold counts; source figure unavailable.")
    with b:
        st.subheader("ROC curve")
        if (DATA / "roc_curve.png").is_file():
            st.image(str(DATA / "roc_curve.png"), use_container_width=True)
        else:
            st.metric("Reported ROC-AUC", "0.9441")
            st.caption("Original ROC figure unavailable; no curve has been simulated.")
    st.warning("The original evaluation uses stratified image-level folds. Participant-level independence has not been established, so scores may overestimate generalisation.")

elif page == "EEG Classifier":
    hero("Interactive EEG Classifier", "Demonstrate the Random Forest on compatible research spectrogram images.")
    st.warning("Research demonstration only. Use non-identifiable dataset images with the same format as the training images. Do not upload patient data or use predictions for health decisions.")
    df = training_data()
    uploaded = st.file_uploader("Upload a research spectrogram", type=["png", "jpg", "jpeg"])
    if uploaded is not None:
        raw = uploaded.getvalue()
        try:
            with Image.open(BytesIO(raw)) as im:
                if min(im.size) < 2 or im.width * im.height > 10_000_000:
                    raise ValueError("Unsupported image dimensions.")
                preview = im.convert("RGB")
            st.image(preview, caption="Uploaded spectrogram", width=420)
            extracted = extract_features(BytesIO(raw))
            names = df.drop(columns="status").columns.tolist()
            if not set(names).issubset(extracted):
                raise ValueError("Extracted features do not match training columns.")
            X = pd.DataFrame([extracted])[names]
            if not np.isfinite(X.to_numpy(dtype=float)).all():
                raise ValueError("Invalid numerical features.")
        except Exception as error:
            st.error(f"Could not process the image: {error}")
            st.stop()
        with st.expander("View the 27 model input features"):
            st.dataframe(X.T.rename(columns={0: "Value"}), use_container_width=True)
        confirmed = st.checkbox("This is a compatible, non-identifiable research spectrogram.")
        if st.button("Run research classification", disabled=not confirmed, type="primary"):
            try:
                with st.spinner("Preparing Random Forest and generating prediction…"):
                    model = fit_model(df)
                    prediction = int(model.predict(X)[0])
                    scores = model.predict_proba(X)[0]
                st.subheader(f"Predicted dataset group: {LABELS[prediction]}")
                probabilities = pd.DataFrame({"Group": [LABELS[int(k)] for k in model.classes_], "Model score (%)": scores * 100})
                chart(px.bar(probabilities, x="Group", y="Model score (%)", color="Group", color_discrete_map=COLORS, range_y=[0, 100]))
                st.caption("Scores are uncalibrated model outputs, not clinical probabilities. The demonstration model is fitted on the full CSV; training images are not an independent test.")
            except Exception as error:
                st.error(f"Model could not run: {error}")
    else:
        st.info("Upload a compatible PNG or JPEG spectrogram to begin.")

else:
    hero("Research Findings", "Interpret the results responsibly and identify the next research steps.")
    st.subheader("Key findings")
    st.write("Random Forest achieved the highest mean cross-validation accuracy among the seven evaluated classifiers (87.46%, SD 1.26 percentage points). SVM (RBF) followed closely at 87.11%. The results suggest that image features distinguish the dataset labels within this evaluation design.")
    st.subheader("Limitations")
    st.markdown("- Multiple images from the same participant may occur in different folds.\n- Image formatting, colour maps or acquisition artefacts may influence predictions.\n- Image intensity statistics are not direct measurements of EEG band power.\n- External validation and clinical utility have not been established.\n- The model cannot determine current alcohol consumption or diagnose alcohol dependence.")
    st.subheader("Future research")
    st.markdown("- Recover participant IDs and use participant-grouped cross-validation.\n- Evaluate on a genuinely independent dataset.\n- Compare image features with raw EEG spectral features.\n- Investigate calibration, confounding and model robustness.")
    st.markdown("[Project repository and methodology](https://github.com/caglahuner/alcohol)")

st.divider()
st.caption("NeuroTech DevLab · EEG Alcohol Classification · Educational research only")
