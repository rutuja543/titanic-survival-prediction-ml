"""
Streamlit entry point for the Titanic Survival Prediction project.

Sections (sidebar):
    1. Overview            -- Problem description and business framing
    2. EDA                 -- Visual exploration of the dataset
    3. Model Training      -- Train / re-train and compare classifiers
    4. Prediction          -- Score a single passenger interactively

Includes a Light/Dark theme toggle, model comparison chart, feature
importance graph, sample predictions table, CSV download of results
and a loading spinner during training.
"""

from __future__ import annotations

import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

# Make the local ``src`` package importable when running ``streamlit run app.py``
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.preprocessing import load_data
from src.model import (
    train_and_evaluate,
    load_bundle,
    predict_single,
    predict_all_models,
    feature_contributions,
    MODEL_PATH,
)
from src.utils import to_csv_download, light_css, dark_css


DATA_PATH = os.path.join(ROOT, "data", "Titanic-Dataset.csv")


# ---------------------------------------------------------------------------
# Page setup & theme
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True

with st.sidebar:
    st.markdown("### Titanic ML")
    st.caption("End-to-end survival prediction")
    st.session_state.dark_mode = st.toggle(
        "Dark mode", value=st.session_state.dark_mode
    )
    page = st.radio(
        "Navigate",
        [
            "Overview",
            "Data Explorer",
            "EDA",
            "Model Training",
            "Prediction",
            "Model Comparison",
            "What-If Analysis",
            "Batch Prediction",
            "Prediction History",
            "Business Insights",
            "About",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("Built with Streamlit · scikit-learn · XGBoost")

st.markdown(dark_css() if st.session_state.dark_mode else light_css(), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------
@st.cache_data
def get_data() -> pd.DataFrame:
    return load_data(DATA_PATH)


def _safe_get_data() -> pd.DataFrame | None:
    """Try to load the dataset; surface a friendly error otherwise."""
    try:
        return get_data()
    except FileNotFoundError:
        st.error(f"Dataset not found at `{DATA_PATH}`. Please add the Titanic CSV.")
        return None
    except Exception as exc:
        st.error(f"Failed to load dataset: {exc}")
        return None


# ---------------------------------------------------------------------------
# Page: Overview
# ---------------------------------------------------------------------------
def page_overview():
    st.title("🚢 Titanic Survival Prediction")
    st.markdown(
        """
        ### Problem
        On April 15, 1912 the RMS Titanic sank after colliding with an iceberg,
        killing 1,502 of its 2,224 passengers and crew. Survival was not random —
        women, children and first-class passengers were significantly more likely
        to make it onto a lifeboat.

        ### Goal
        Build a classifier that, given a passenger's profile (class, age, sex,
        family on board, fare, port of embarkation), estimates the probability
        that they survived.

        ### Why it matters
        The same modelling pattern — engineered demographic features feeding a
        binary classifier — is used today for **risk scoring**, **insurance
        underwriting**, **customer churn** and **medical triage**. Titanic is
        small enough to iterate on quickly, but rich enough to demonstrate the
        full ML lifecycle: cleaning, feature engineering, model selection,
        hyperparameter tuning, evaluation and deployment.
        """
    )

    df = _safe_get_data()
    if df is None:
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Passengers", f"{len(df):,}")
    c2.metric("Survival rate", f"{df['Survived'].mean() * 100:.1f}%")
    c3.metric("Features", f"{df.shape[1] - 1}")
    c4.metric("Missing Age values", f"{df['Age'].isna().sum()}")

    st.subheader("Sample of the raw data")
    st.dataframe(df.head(10), use_container_width=True)

    with st.expander("Quick insights"):
        st.markdown(
            f"""
            - **{(df[df['Sex'] == 'female']['Survived'].mean() * 100):.0f}%** of
              women survived versus only
              **{(df[df['Sex'] == 'male']['Survived'].mean() * 100):.0f}%** of men.
            - **First-class** survival rate is
              **{(df[df['Pclass'] == 1]['Survived'].mean() * 100):.0f}%**, while
              **third-class** is only
              **{(df[df['Pclass'] == 3]['Survived'].mean() * 100):.0f}%**.
            - The median fare paid by survivors was
              **${df[df['Survived'] == 1]['Fare'].median():.2f}**, vs.
              **${df[df['Survived'] == 0]['Fare'].median():.2f}** for non-survivors.
            """
        )


# ---------------------------------------------------------------------------
# Page: EDA
# ---------------------------------------------------------------------------
def page_eda():
    st.title("Exploratory Data Analysis")
    df = _safe_get_data()
    if df is None:
        return

    palette = "magma" if st.session_state.dark_mode else "viridis"
    plt.style.use("dark_background" if st.session_state.dark_mode else "default")

    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Survival Count")
        fig, ax = plt.subplots(figsize=(5, 3.5))
        sns.countplot(x="Survived", data=df, palette=palette, ax=ax)
        ax.set_xticklabels(["Did not survive", "Survived"])
        ax.set_xlabel("")
        st.pyplot(fig)

    with c2:
        st.subheader("Gender vs Survival")
        fig, ax = plt.subplots(figsize=(5, 3.5))
        sns.countplot(x="Sex", hue="Survived", data=df, palette=palette, ax=ax)
        ax.legend(title="Survived", labels=["No", "Yes"])
        st.pyplot(fig)

    c3, c4 = st.columns(2)

    with c3:
        st.subheader("Passenger Class vs Survival")
        fig, ax = plt.subplots(figsize=(5, 3.5))
        sns.countplot(x="Pclass", hue="Survived", data=df, palette=palette, ax=ax)
        ax.legend(title="Survived", labels=["No", "Yes"])
        st.pyplot(fig)

    with c4:
        st.subheader("Age Distribution")
        fig, ax = plt.subplots(figsize=(5, 3.5))
        sns.histplot(
            data=df.dropna(subset=["Age"]),
            x="Age",
            hue="Survived",
            kde=True,
            bins=30,
            palette=palette,
            ax=ax,
        )
        st.pyplot(fig)

    st.subheader("Fare vs Survival (by class)")
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.boxplot(x="Pclass", y="Fare", hue="Survived", data=df, palette=palette, ax=ax)
    ax.set_ylim(0, df["Fare"].quantile(0.95))
    st.pyplot(fig)


# ---------------------------------------------------------------------------
# Page: Model Training
# ---------------------------------------------------------------------------
def page_training():
    st.title("Model Training & Evaluation")
    df = _safe_get_data()
    if df is None:
        return

    bundle = load_bundle()
    col_a, col_b = st.columns([1, 3])
    with col_a:
        retrain = st.button(
            "Train models" if bundle is None else "Retrain models",
            use_container_width=True,
        )
    with col_b:
        if bundle is None:
            st.info("No saved model yet — click **Train models** to get started.")
        else:
            st.success(f"Loaded saved model: **{bundle['best_name']}**")

    if retrain:
        with st.spinner("Training Logistic Regression, Random Forest and XGBoost..."):
            try:
                bundle = train_and_evaluate(DATA_PATH, save=True)
            except Exception as exc:
                st.error(f"Training failed: {exc}")
                return
        st.success("Training complete!")

    if bundle is None:
        return

    results = bundle["results"]
    best = bundle["best_name"]

    # ----- Comparison chart -----
    st.subheader("Model Comparison")
    comp = pd.DataFrame(
        {
            "Model": list(results.keys()),
            "Accuracy": [results[m]["accuracy"] for m in results],
            "Precision": [results[m]["precision"] for m in results],
            "Recall": [results[m]["recall"] for m in results],
            "F1": [results[m]["f1"] for m in results],
        }
    )
    st.dataframe(comp.style.format({"Accuracy": "{:.3f}", "Precision": "{:.3f}",
                                     "Recall": "{:.3f}", "F1": "{:.3f}"}),
                 use_container_width=True)

    comp_long = comp.melt(id_vars="Model", var_name="Metric", value_name="Score")
    fig = px.bar(
        comp_long, x="Model", y="Score", color="Metric", barmode="group",
        text=comp_long["Score"].apply(lambda v: f"{v:.2f}"),
        color_discrete_sequence=["#4f46e5", "#06b6d4", "#10b981", "#f59e0b"],
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        yaxis_range=[0, 1.05], height=420, margin=dict(l=20, r=20, t=30, b=20),
        template="plotly_dark" if st.session_state.dark_mode else "plotly_white",
    )
    st.plotly_chart(fig, use_container_width=True)

    # ----- Final Result Summary Box -----
    metrics = results.get(best + " (Tuned)", results[best])
    st.markdown(
        f"""
        <div style="background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
                    padding: 24px; border-radius: 16px; color: white;
                    box-shadow: 0 4px 14px rgba(79,70,229,0.3); margin: 12px 0;">
            <div style="font-size: 13px; opacity: 0.8; letter-spacing: 1px;">
                FINAL RESULT — BEST MODEL
            </div>
            <div style="font-size: 28px; font-weight: 700; margin: 6px 0 16px;">
                🏆 {best}
            </div>
            <div style="display: flex; gap: 32px; flex-wrap: wrap;">
                <div><div style="opacity:0.75;font-size:12px;">ACCURACY</div>
                     <div style="font-size:22px;font-weight:700;">{metrics['accuracy'] * 100:.2f}%</div></div>
                <div><div style="opacity:0.75;font-size:12px;">PRECISION</div>
                     <div style="font-size:22px;font-weight:700;">{metrics['precision'] * 100:.2f}%</div></div>
                <div><div style="opacity:0.75;font-size:12px;">RECALL</div>
                     <div style="font-size:22px;font-weight:700;">{metrics['recall'] * 100:.2f}%</div></div>
                <div><div style="opacity:0.75;font-size:12px;">F1 SCORE</div>
                     <div style="font-size:22px;font-weight:700;">{metrics['f1'] * 100:.2f}%</div></div>
                <div><div style="opacity:0.75;font-size:12px;">ROC AUC</div>
                     <div style="font-size:22px;font-weight:700;">{metrics['roc']['auc'] * 100:.2f}%</div></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader(f"Detailed view: {best}")
    if bundle.get("best_params"):
        st.caption(f"Tuned parameters: `{bundle['best_params']}`")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("**Confusion Matrix**")
        cm = np.array(metrics["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["No", "Yes"], yticklabels=["No", "Yes"], ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)

    with c2:
        st.markdown("**ROC Curve**")
        roc = metrics["roc"]
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        ax.plot(roc["fpr"], roc["tpr"], label=f"AUC = {roc['auc']:.3f}",
                color="#7c3aed", linewidth=2)
        ax.plot([0, 1], [0, 1], "--", color="grey")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(loc="lower right")
        st.pyplot(fig)

    # ----- Feature importance -----
    if bundle.get("importances"):
        st.subheader("Feature Importance — which features influence survival most")
        imp = pd.Series(bundle["importances"]).sort_values(ascending=True)
        fig = go.Figure(go.Bar(
            x=imp.values, y=imp.index, orientation="h",
            marker=dict(color=imp.values, colorscale="Viridis"),
            text=[f"{v:.3f}" for v in imp.values], textposition="outside",
        ))
        fig.update_layout(
            xaxis_title="Importance", height=460,
            margin=dict(l=20, r=20, t=30, b=20),
            template="plotly_dark" if st.session_state.dark_mode else "plotly_white",
        )
        st.plotly_chart(fig, use_container_width=True)

    # ----- Sample predictions -----
    st.subheader("Sample Predictions on Test Set")
    test_idx = bundle.get("test_index", [])
    if test_idx:
        sample = df.loc[test_idx].head(15).copy()
        preds = metrics["predictions"][:15]
        probs = metrics["probabilities"][:15]
        sample["Predicted"] = ["Survived" if p == 1 else "Did not survive" for p in preds]
        sample["Probability"] = [f"{p * 100:.1f}%" for p in probs]
        cols = ["Name", "Sex", "Age", "Pclass", "Fare", "Survived",
                "Predicted", "Probability"]
        st.dataframe(sample[cols], use_container_width=True)

        st.download_button(
            "Download sample predictions (CSV)",
            data=to_csv_download(sample[cols]),
            file_name="titanic_sample_predictions.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------------------------
# Page: Prediction
# ---------------------------------------------------------------------------
def page_prediction():
    st.title("Live Prediction")
    bundle = load_bundle()
    if bundle is None:
        st.warning("Please train a model first from the **Model Training** page.")
        return

    st.caption(f"Using model: **{bundle['best_name']}**")

    with st.form("predict-form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            pclass = st.selectbox("Passenger class", [1, 2, 3], index=2)
            sex = st.selectbox("Gender", ["male", "female"])
            embarked = st.selectbox("Port of embarkation",
                                    ["S", "C", "Q"],
                                    help="S=Southampton, C=Cherbourg, Q=Queenstown")
        with c2:
            age = st.number_input("Age", min_value=0.0, max_value=100.0, value=30.0, step=1.0)
            sibsp = st.number_input("Siblings / spouses on board", min_value=0, max_value=10, value=0)
            parch = st.number_input("Parents / children on board", min_value=0, max_value=10, value=0)
        with c3:
            fare = st.number_input("Fare paid", min_value=0.0, max_value=600.0, value=32.0, step=0.5)
            name = st.text_input("Name (used to extract title)",
                                 value="Doe, Mr. John")

        submitted = st.form_submit_button("Predict survival")

    if not submitted:
        return

    # Basic input validation
    if age < 0 or fare < 0:
        st.error("Age and fare must be non-negative.")
        return

    payload = {
        "Pclass": int(pclass),
        "Name": name or "Doe, Mr. John",
        "Sex": sex,
        "Age": float(age),
        "SibSp": int(sibsp),
        "Parch": int(parch),
        "Fare": float(fare),
        "Embarked": embarked,
    }

    with st.spinner("Running model..."):
        try:
            result = predict_single(bundle, payload)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            return

    survived = result["prediction"] == 1
    prob = result["probability"]
    confidence = prob if survived else (1 - prob)

    if survived:
        title = "✅ SURVIVED"
        subtitle = f"{prob * 100:.1f}% probability of survival"
        gradient = "linear-gradient(135deg, #059669 0%, #10b981 50%, #34d399 100%)"
        icon = "🟢"
    else:
        title = "❌ DID NOT SURVIVE"
        subtitle = f"{(1 - prob) * 100:.1f}% probability of perishing"
        gradient = "linear-gradient(135deg, #991b1b 0%, #dc2626 50%, #f87171 100%)"
        icon = "🔴"

    st.markdown(
        f"""
        <div style="background:{gradient};
                    padding:28px 32px;border-radius:18px;color:white;
                    box-shadow:0 12px 30px rgba(0,0,0,0.35);
                    margin:18px 0;">
            <div style="font-size:14px;opacity:0.9;letter-spacing:2px;">PREDICTION</div>
            <div style="font-size:34px;font-weight:800;margin:6px 0;">
                {icon} {title}
            </div>
            <div style="font-size:18px;opacity:0.95;">{subtitle}</div>
            <div style="margin-top:18px;background:rgba(255,255,255,0.18);
                        height:14px;border-radius:8px;overflow:hidden;">
                <div style="width:{confidence*100:.1f}%;height:100%;
                            background:rgba(255,255,255,0.95);"></div>
            </div>
            <div style="margin-top:8px;font-size:13px;opacity:0.85;">
                Model confidence: {confidence*100:.1f}% · Using {bundle['best_name']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Quick metrics row
    mc1, mc2, mc3 = st.columns(3)
    mc1.metric("Survival probability", f"{prob*100:.1f}%")
    mc2.metric("Predicted class", "Survived" if survived else "Did not survive")
    mc3.metric("Model used", bundle["best_name"])

    # Save into session history
    record = {**payload,
              "Prediction": "Survived" if survived else "Did not survive",
              "Probability": round(prob, 4)}
    st.session_state.setdefault("history", []).append(record)

    # Allow the user to download their prediction
    out = pd.DataFrame([record])
    st.download_button(
        "Download this prediction (CSV)",
        data=to_csv_download(out),
        file_name="titanic_prediction.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
def page_batch_prediction():
    st.title("Batch Prediction")
    st.caption("Upload a CSV of passengers and get survival predictions for all of them.")

    bundle = load_bundle()
    if bundle is None:
        st.warning("Please train a model first from the **Model Training** page.")
        return

    st.markdown(
        """
        **Required columns:** `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked`.
        Optional: `Name` (used to extract title), `PassengerId`.
        """
    )

    uploaded = st.file_uploader("Upload passengers CSV", type=["csv"])
    if uploaded is None:
        with st.expander("Don't have a file? Use the bundled dataset"):
            if st.button("Run on Titanic-Dataset.csv"):
                df_in = load_data(DATA_PATH).drop(columns=["Survived"], errors="ignore")
                _run_batch(bundle, df_in)
        return

    try:
        df_in = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}")
        return

    required = {"Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"}
    missing = required - set(df_in.columns)
    if missing:
        st.error(f"CSV is missing required columns: {', '.join(sorted(missing))}")
        return

    _run_batch(bundle, df_in)


def _run_batch(bundle: dict, df_in: pd.DataFrame):
    """Score every row of ``df_in`` and render the results table."""
    from src.preprocessing import preprocess

    with st.spinner(f"Scoring {len(df_in):,} passengers..."):
        try:
            X, _, _, _ = preprocess(df_in, scaler=bundle["scaler"],
                                    encoders=bundle["encoders"], fit=False)
            model = bundle["model"]
            preds = model.predict(X)
            probs = (
                model.predict_proba(X)[:, 1]
                if hasattr(model, "predict_proba")
                else preds.astype(float)
            )
        except Exception as exc:
            st.error(f"Batch prediction failed: {exc}")
            return

    out = df_in.copy()
    out["Prediction"] = ["Survived" if p == 1 else "Did not survive" for p in preds]
    out["Probability"] = [round(float(p), 4) for p in probs]

    survived = int((preds == 1).sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Total passengers", f"{len(out):,}")
    c2.metric("Predicted survivors", f"{survived:,}")
    c3.metric("Survival rate", f"{(survived / len(out)) * 100:.1f}%")

    st.dataframe(out, use_container_width=True)

    st.download_button(
        "Download predictions (CSV)",
        data=to_csv_download(out),
        file_name="titanic_batch_predictions.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Page: Data Explorer
# ---------------------------------------------------------------------------
def page_data_explorer():
    st.title("Data Explorer")
    df = _safe_get_data()
    if df is None:
        return

    st.caption("Filter and inspect the raw passenger dataset.")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        sex_f = st.multiselect("Sex", df["Sex"].dropna().unique().tolist(),
                               default=df["Sex"].dropna().unique().tolist())
    with c2:
        class_f = st.multiselect("Class", sorted(df["Pclass"].dropna().unique().tolist()),
                                 default=sorted(df["Pclass"].dropna().unique().tolist()))
    with c3:
        embark_f = st.multiselect("Embarked", df["Embarked"].dropna().unique().tolist(),
                                  default=df["Embarked"].dropna().unique().tolist())
    with c4:
        surv_f = st.multiselect("Survived", [0, 1], default=[0, 1])

    age_min, age_max = float(df["Age"].min(skipna=True) or 0), float(df["Age"].max(skipna=True) or 80)
    age_range = st.slider("Age range", min_value=0.0, max_value=100.0,
                          value=(age_min, age_max))

    mask = (
        df["Sex"].isin(sex_f)
        & df["Pclass"].isin(class_f)
        & df["Embarked"].fillna("S").isin(embark_f)
        & df["Survived"].isin(surv_f)
        & df["Age"].fillna(age_min).between(age_range[0], age_range[1])
    )
    filtered = df[mask]

    m1, m2, m3 = st.columns(3)
    m1.metric("Rows shown", f"{len(filtered):,}")
    m2.metric("Survival rate", f"{filtered['Survived'].mean() * 100:.1f}%" if len(filtered) else "—")
    m3.metric("Avg fare", f"${filtered['Fare'].mean():.2f}" if len(filtered) else "—")

    st.dataframe(filtered, use_container_width=True)

    st.download_button(
        "Download filtered data (CSV)",
        data=to_csv_download(filtered),
        file_name="titanic_filtered.csv",
        mime="text/csv",
    )

    st.subheader("Summary statistics")
    st.dataframe(filtered.describe(include="all").transpose(), use_container_width=True)


# ---------------------------------------------------------------------------
# Page: Model Comparison (score one passenger across all 3 models)
# ---------------------------------------------------------------------------
def _passenger_form(prefix: str = ""):
    """Reusable passenger input form."""
    c1, c2, c3 = st.columns(3)
    with c1:
        pclass = st.selectbox("Class", [1, 2, 3], index=2, key=f"{prefix}_pclass")
        sex = st.selectbox("Gender", ["male", "female"], key=f"{prefix}_sex")
        embarked = st.selectbox("Embarked", ["S", "C", "Q"], key=f"{prefix}_emb")
    with c2:
        age = st.number_input("Age", 0.0, 100.0, 30.0, 1.0, key=f"{prefix}_age")
        sibsp = st.number_input("Siblings/Spouses", 0, 10, 0, key=f"{prefix}_sib")
        parch = st.number_input("Parents/Children", 0, 10, 0, key=f"{prefix}_par")
    with c3:
        fare = st.number_input("Fare", 0.0, 600.0, 32.0, 0.5, key=f"{prefix}_fare")
        name = st.text_input("Name", value="Doe, Mr. John", key=f"{prefix}_name")

    return {
        "Pclass": int(pclass), "Name": name or "Doe, Mr. John",
        "Sex": sex, "Age": float(age), "SibSp": int(sibsp), "Parch": int(parch),
        "Fare": float(fare), "Embarked": embarked,
    }


def page_model_comparison():
    st.title("Model Comparison")
    bundle = load_bundle()
    if bundle is None:
        st.warning("Please train models first from the **Model Training** page.")
        return

    st.caption("Score the same passenger across every trained model.")
    payload = _passenger_form("cmp")

    if st.button("Compare models"):
        with st.spinner("Scoring..."):
            results = predict_all_models(bundle, payload)

        rows = []
        for name, r in results.items():
            cv = bundle.get("cv_scores", {}).get(name, {})
            rows.append({
                "Model": name,
                "Prediction": "Survived" if r["prediction"] == 1 else "Did not survive",
                "Probability": f"{r['probability'] * 100:.1f}%",
                "Test Accuracy": f"{bundle['results'][name]['accuracy']:.3f}",
                "CV Accuracy": f"{cv.get('mean', 0):.3f} ± {cv.get('std', 0):.3f}" if cv else "—",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

        # Bar chart of probabilities
        fig, ax = plt.subplots(figsize=(7, 3.5))
        names = list(results.keys())
        probs = [results[n]["probability"] for n in names]
        bars = ax.bar(names, probs, color=["#4f46e5", "#06b6d4", "#f59e0b"][: len(names)])
        ax.set_ylim(0, 1)
        ax.set_ylabel("Survival probability")
        ax.axhline(0.5, color="grey", linestyle="--", alpha=0.5)
        for bar, p in zip(bars, probs):
            ax.text(bar.get_x() + bar.get_width() / 2, p + 0.02,
                    f"{p * 100:.1f}%", ha="center", fontweight="bold")
        st.pyplot(fig)


# ---------------------------------------------------------------------------
# Page: What-If Analysis (feature contribution + sensitivity sweep)
# ---------------------------------------------------------------------------
def page_what_if():
    st.title("What-If Analysis")
    bundle = load_bundle()
    if bundle is None:
        st.warning("Please train a model first from the **Model Training** page.")
        return

    st.caption(
        "See which features push this passenger toward (or away from) survival,"
        " and sweep one variable to see how the probability moves."
    )

    payload = _passenger_form("wif")

    col_a, col_b = st.columns(2)
    with col_a:
        sweep_feature = st.selectbox("Sensitivity sweep on", ["Age", "Fare", "Pclass"])
    with col_b:
        run = st.button("Analyze")

    if not run:
        return

    # Feature contributions for THIS passenger
    contribs = feature_contributions(bundle, payload)
    if contribs:
        st.subheader("Feature Contributions")
        contrib_df = (
            pd.DataFrame({"Feature": list(contribs.keys()), "Contribution": list(contribs.values())})
            .sort_values("Contribution", key=lambda s: s.abs(), ascending=True)
        )
        fig, ax = plt.subplots(figsize=(7, 4))
        colors = ["#10b981" if v >= 0 else "#ef4444" for v in contrib_df["Contribution"]]
        ax.barh(contrib_df["Feature"], contrib_df["Contribution"], color=colors)
        ax.axvline(0, color="grey", linewidth=0.8)
        ax.set_xlabel("Δ probability vs. average passenger")
        st.pyplot(fig)
        st.caption("Green pushes toward survival, red pushes away.")

    # Sensitivity sweep
    st.subheader(f"Sensitivity to {sweep_feature}")
    if sweep_feature == "Age":
        sweep_values = list(range(1, 81, 2))
    elif sweep_feature == "Fare":
        sweep_values = [round(v, 2) for v in np.linspace(0, 300, 40)]
    else:
        sweep_values = [1, 2, 3]

    probs = []
    for v in sweep_values:
        p = payload.copy()
        p[sweep_feature] = v
        r = predict_single(bundle, p)
        probs.append(r["probability"])

    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(sweep_values, probs, marker="o", color="#7c3aed", linewidth=2)
    ax.axhline(0.5, color="grey", linestyle="--", alpha=0.5)
    ax.set_xlabel(sweep_feature)
    ax.set_ylabel("Survival probability")
    ax.set_ylim(0, 1)
    st.pyplot(fig)


# ---------------------------------------------------------------------------
# Page: Prediction History
# ---------------------------------------------------------------------------
def page_history():
    st.title("Prediction History")
    history = st.session_state.get("history", [])
    if not history:
        st.info("No predictions yet. Make some from the **Prediction** page.")
        return

    df_h = pd.DataFrame(history)
    st.dataframe(df_h, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "Download history (CSV)",
            data=to_csv_download(df_h),
            file_name="prediction_history.csv",
            mime="text/csv",
        )
    with c2:
        if st.button("Clear history"):
            st.session_state.history = []
            st.rerun()


# ---------------------------------------------------------------------------
# Page: About
# ---------------------------------------------------------------------------
def page_about():
    st.title("About this project")
    st.markdown(
        """
        **Titanic Survival Prediction** — an end-to-end ML project demonstrating
        the full lifecycle: data cleaning, feature engineering, multi-model
        training, hyperparameter tuning, evaluation, persistence and an
        interactive Streamlit UI.

        ### Pipeline
        1. **Preprocessing** — fill missing Age/Fare/Embarked, drop noisy columns
        2. **Feature engineering** — FamilySize, IsAlone, Title, AgeGroup
        3. **Encoding & scaling** — label encoding + StandardScaler
        4. **Training** — Logistic Regression, Random Forest, XGBoost
        5. **Tuning** — GridSearchCV on the best-performing family
        6. **Persistence** — joblib bundle (model + scaler + encoders)
        7. **Serving** — Streamlit app with single & batch prediction

        ### Tech stack
        Python · Streamlit · scikit-learn · XGBoost · pandas · NumPy · Matplotlib · Seaborn · joblib

        ### Files
        - `app.py` — Streamlit UI
        - `src/preprocessing.py` — feature pipeline
        - `src/model.py` — training, tuning, evaluation
        - `src/utils.py` — helpers (CSS, CSV download)
        - `data/Titanic-Dataset.csv` — raw data
        - `models/best_model.joblib` — saved bundle (after training)
        """
    )


def page_business_insights():
    st.title("Business Insights")
    df = _safe_get_data()
    if df is None:
        return

    st.caption("What the data tells us about who survived the Titanic — "
               "and how these patterns generalize to real-world risk modeling.")

    # ----- Headline insights -----
    fem = df[df["Sex"] == "female"]["Survived"].mean() * 100
    male = df[df["Sex"] == "male"]["Survived"].mean() * 100
    c1_surv = df[df["Pclass"] == 1]["Survived"].mean() * 100
    c3_surv = df[df["Pclass"] == 3]["Survived"].mean() * 100
    child_surv = df[df["Age"] < 12]["Survived"].mean() * 100
    adult_surv = df[(df["Age"] >= 18) & (df["Age"] < 60)]["Survived"].mean() * 100

    insights = [
        ("👩 Gender effect",
         f"Women survived at **{fem:.0f}%** vs only **{male:.0f}%** for men — a "
         f"**{fem - male:.0f} pt** gap. The 'women and children first' protocol "
         "was real and measurable in the data."),
        ("💰 Class effect",
         f"First-class survival was **{c1_surv:.0f}%**, third-class only "
         f"**{c3_surv:.0f}%**. Cabin location near upper decks gave a head start "
         "to the lifeboats."),
        ("👶 Age effect",
         f"Children under 12 survived at **{child_surv:.0f}%**, working-age "
         f"adults at **{adult_surv:.0f}%**. Age was a strong predictor for the "
         "youngest passengers."),
        ("👨‍👩‍👧 Family size",
         "Passengers with **1–3 family members** on board survived more often "
         "than solo travellers OR very large families — the sweet spot for "
         "mutual help without coordination overhead."),
        ("🚢 Port of embarkation",
         "Cherbourg passengers had the highest survival rate, partly because "
         "they were richer (more first-class tickets)."),
    ]

    for title, body in insights:
        st.markdown(
            f"""
            <div style="background: rgba(124,58,237,0.08); border-left: 4px solid #7c3aed;
                        padding: 14px 18px; border-radius: 8px; margin: 10px 0;">
                <div style="font-weight: 700; font-size: 16px; margin-bottom: 4px;">{title}</div>
                <div style="opacity: 0.9;">{body}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Why this matters beyond the Titanic")
    st.markdown(
        """
        The same modeling pattern — engineered demographic features driving a
        binary classifier — powers many real-world systems:

        - **Insurance underwriting** — predicting claim likelihood from policyholder profile
        - **Customer churn** — flagging at-risk subscribers before they leave
        - **Credit risk** — estimating default probability from borrower attributes
        - **Medical triage** — prioritizing patients by survival probability
        - **HR attrition** — identifying employees most likely to leave

        Titanic is the classic teaching dataset because it's small, intuitive, and
        every feature engineering decision (Title extraction, FamilySize, AgeGroup)
        has a real human story behind it.
        """
    )

    # Visual recap
    st.subheader("Visual summary")
    palette = "magma" if st.session_state.dark_mode else "viridis"
    plt.style.use("dark_background" if st.session_state.dark_mode else "default")

    c1, c2 = st.columns(2)
    with c1:
        rate_by_class = df.groupby("Pclass")["Survived"].mean() * 100
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.bar(rate_by_class.index.astype(str), rate_by_class.values,
               color=["#10b981", "#f59e0b", "#ef4444"])
        ax.set_xlabel("Passenger class")
        ax.set_ylabel("Survival rate (%)")
        ax.set_title("Survival rate by class")
        st.pyplot(fig)

    with c2:
        rate_by_sex = df.groupby("Sex")["Survived"].mean() * 100
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.bar(rate_by_sex.index, rate_by_sex.values, color=["#ec4899", "#3b82f6"])
        ax.set_xlabel("Gender")
        ax.set_ylabel("Survival rate (%)")
        ax.set_title("Survival rate by gender")
        st.pyplot(fig)


PAGES = {
    "Overview": page_overview,
    "Data Explorer": page_data_explorer,
    "EDA": page_eda,
    "Model Training": page_training,
    "Prediction": page_prediction,
    "Model Comparison": page_model_comparison,
    "What-If Analysis": page_what_if,
    "Batch Prediction": page_batch_prediction,
    "Prediction History": page_history,
    "Business Insights": page_business_insights,
    "About": page_about,
}

PAGES[page]()
