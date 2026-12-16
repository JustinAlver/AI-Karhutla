"""MVP Prediksi Risiko Karhutla - Streamlit + Random Forest.

This app is an educational prototype. The bundled CSV is synthetic demo data,
not observed hotspot or weather data. For a real assessment, replace it with
validated weekly regional data and document its sources.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline

APP_DIR = Path(__file__).resolve().parent
DEMO_FILE = APP_DIR / "data" / "demo_karhutla.csv"
FEATURES = [
    "hotspot_count",
    "rainfall_mm",
    "temperature_c",
    "humidity_pct",
    "peat_fraction",
    "enso_index",
    "iod_index",
    "drought_index",
]
BASE_COLUMNS = ["region", "week_start", *FEATURES]
RISK_ORDER = ["Rendah", "Sedang", "Tinggi"]

st.set_page_config(
    page_title="Prediksi Risiko Karhutla",
    page_icon="🌿",
    layout="wide",
)


# Visual theme: Forest & Peatland Intelligence
st.markdown(
    """
    <style>
    :root {
        --forest: #174B35;
        --forest-2: #236747;
        --mint: #EAF3EC;
        --ink: #1D3025;
        --muted: #64756A;
        --line: #E1E9E2;
    }
    [data-testid="stAppViewContainer"] { background: #F6F8F6; }
    [data-testid="stHeader"] { background: rgba(246,248,246,0.88); }
    .block-container { max-width: 1460px; padding-top: 1.8rem; padding-bottom: 3rem; }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #153D2D 0%, #20583D 100%);
        border-right: 1px solid #214D38;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"],
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] span { color: #F1F7F2 !important; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong { color: #FFFFFF !important; }
    [data-testid="stMetric"] {
        background: #FFFFFF; border: 1px solid var(--line); border-radius: 15px;
        padding: 15px 18px; box-shadow: 0 3px 12px rgba(25,65,42,0.045);
    }
    [data-testid="stMetricLabel"] p { color: var(--muted) !important; font-weight: 600; font-size: 0.82rem; }
    [data-testid="stMetricValue"] { color: var(--forest) !important; font-weight: 750; }
    [data-testid="stAlert"] { border-radius: 12px; border-width: 1px; }
    [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 12px; overflow: hidden; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; border-bottom: 1px solid var(--line); }
    .stTabs [data-baseweb="tab"] { padding: 11px 15px; font-weight: 650; }
    .stTabs [aria-selected="true"] { color: var(--forest-2) !important; }
    h2, h3 { color: var(--ink); letter-spacing: -0.02em; }
    div.stButton > button, div.stDownloadButton > button {
        border-radius: 10px; font-weight: 650; border: 1px solid #C8D9CC;
    }
    .hero-card {
        background: linear-gradient(120deg, #153D2D 0%, #236747 58%, #2D7950 100%);
        padding: 27px 30px; border-radius: 20px; margin: 0 0 18px 0;
        box-shadow: 0 10px 26px rgba(22,73,48,0.13);
    }
    .hero-kicker { color: #B9DCC5; font-size: 0.74rem; font-weight: 750;
        letter-spacing: 0.13em; text-transform: uppercase; margin-bottom: 8px; }
    .hero-title { color: #FFFFFF !important; font-size: 2.1rem; line-height: 1.15;
        font-weight: 780; letter-spacing: -0.035em; margin: 0 0 9px 0; }
    .hero-subtitle { color: #E1F0E5 !important; font-size: 0.98rem;
        margin: 0; line-height: 1.55; }
    .section-note { color: #6C7C71; font-size: 0.82rem; }
    @media (max-width: 800px) { .hero-title { font-size: 1.55rem; } .hero-card { padding: 22px; } }
    </style>
    """,
    unsafe_allow_html=True,
)


def normalize_risk(value: Any) -> Any:
    """Convert common Indonesian/English risk labels to canonical labels."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower()
    aliases = {
        "rendah": "Rendah", "low": "Rendah", "low risk": "Rendah", "0": "Rendah",
        "sedang": "Sedang", "medium": "Sedang", "moderate": "Sedang", "1": "Sedang",
        "tinggi": "Tinggi", "high": "Tinggi", "high risk": "Tinggi", "2": "Tinggi",
    }
    return aliases.get(text, str(value).strip())


def create_target_from_next_week(frame: pd.DataFrame) -> pd.Series:
    """Label current row from next week's hotspot count within the same region.

    Default prototype thresholds: 0 = Rendah, 1-4 = Sedang, >=5 = Tinggi.
    The thresholds are provisional and must be validated with domain experts.
    Rows without a subsequent weekly observation are left unlabeled.
    """
    ordered = frame.sort_values(["region", "week_start"]).copy()
    next_hotspots = ordered.groupby("region")["hotspot_count"].shift(-1)
    next_date = ordered.groupby("region")["week_start"].shift(-1)
    gap_days = (next_date - ordered["week_start"]).dt.days
    valid_next_week = gap_days.between(5, 9)
    labels = pd.Series(np.nan, index=ordered.index, dtype="object")
    labels.loc[valid_next_week & (next_hotspots == 0)] = "Rendah"
    labels.loc[valid_next_week & next_hotspots.between(1, 4)] = "Sedang"
    labels.loc[valid_next_week & (next_hotspots >= 5)] = "Tinggi"
    return labels.reindex(frame.index)


def prepare_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """Validate and prepare source data. Returns (frame, target_was_provided)."""
    frame = raw.copy()
    frame.columns = [str(c).strip().lower() for c in frame.columns]
    missing = [column for column in BASE_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError("Kolom wajib belum tersedia: " + ", ".join(missing))

    frame["region"] = frame["region"].astype("string").str.strip()
    frame["week_start"] = pd.to_datetime(frame["week_start"], errors="coerce")
    for column in FEATURES:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if "latitude" in frame.columns:
        frame["latitude"] = pd.to_numeric(frame["latitude"], errors="coerce")
    if "longitude" in frame.columns:
        frame["longitude"] = pd.to_numeric(frame["longitude"], errors="coerce")

    frame = frame.dropna(subset=["region", "week_start"])
    frame = frame[frame["region"].astype(str).str.len() > 0]
    frame = frame.drop_duplicates(subset=["region", "week_start"], keep="last")
    if frame.empty:
        raise ValueError("Tidak ada baris valid setelah pemeriksaan region dan week_start.")
    all_missing_features = [column for column in FEATURES if frame[column].notna().sum() == 0]
    if all_missing_features:
        raise ValueError("Fitur berikut kosong seluruhnya: " + ", ".join(all_missing_features))

    target_was_provided = "risk_next_week" in frame.columns
    if target_was_provided:
        frame["_target"] = frame["risk_next_week"].map(normalize_risk)
    else:
        frame["_target"] = create_target_from_next_week(frame)
    return frame.sort_values(["week_start", "region"]).reset_index(drop=True), target_was_provided


def train_and_predict(frame: pd.DataFrame) -> dict[str, Any]:
    """Train with a chronological holdout and predict the latest row per region."""
    labelled = frame.dropna(subset=["_target"]).copy()
    date_values = sorted(labelled["week_start"].dropna().unique())
    if len(date_values) < 5:
        raise ValueError("Diperlukan minimal 5 minggu unik berlabel; lebih banyak data historis lebih baik.")

    split_index = int(len(date_values) * 0.8)
    split_index = min(max(split_index, 1), len(date_values) - 1)
    cutoff = pd.Timestamp(date_values[split_index])
    train_df = labelled[labelled["week_start"] < cutoff]
    test_df = labelled[labelled["week_start"] >= cutoff]
    if train_df.empty or test_df.empty:
        raise ValueError("Data tidak cukup untuk pemisahan waktu 80:20.")
    if train_df["_target"].nunique() < 2:
        raise ValueError("Data latih hanya memiliki satu kelas risiko. Tambahkan data historis yang lebih beragam.")

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=10,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(train_df[FEATURES], train_df["_target"])
    test_prediction = model.predict(test_df[FEATURES])
    labels = list(model.named_steps["classifier"].classes_)

    report = classification_report(
        test_df["_target"],
        test_prediction,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(test_df["_target"], test_prediction, labels=labels)

    latest = (
        frame.sort_values(["region", "week_start"])
        .groupby("region", as_index=False, sort=False)
        .tail(1)
        .copy()
    )
    latest["predicted_risk"] = model.predict(latest[FEATURES])
    probabilities = model.predict_proba(latest[FEATURES])
    for position, class_name in enumerate(labels):
        latest[f"prob_{class_name}"] = probabilities[:, position]
    latest["confidence_pct"] = probabilities.max(axis=1) * 100
    latest = latest.sort_values("confidence_pct", ascending=False)

    importances = pd.DataFrame(
        {
            "Fitur": FEATURES,
            "Importance": model.named_steps["classifier"].feature_importances_,
        }
    ).sort_values("Importance", ascending=False)

    return {
        "model": model,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "cutoff": cutoff,
        "accuracy": accuracy_score(test_df["_target"], test_prediction),
        "balanced_accuracy": balanced_accuracy_score(test_df["_target"], test_prediction),
        "report": pd.DataFrame(report).T,
        "labels": labels,
        "confusion": pd.DataFrame(matrix, index=labels, columns=labels),
        "forecast": latest,
        "importance": importances,
    }


def show_app() -> None:
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-kicker">SDG 13 · Climate Action · AI Prototype</div>
            <div class="hero-title">Karhutla Risk Intelligence</div>
            <p class="hero-subtitle">Dashboard prediksi risiko kebakaran hutan dan lahan gambut
            berbasis machine learning untuk membantu analisis risiko mingguan per wilayah.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info(
        "Aplikasi ini hanya alat bantu analisis. "
        "Prediksi tidak boleh menjadi satu-satunya acuan dalam bertindak"
    )

    with st.sidebar:
        st.header("🌿 Pengaturan data")
        source_mode = st.radio("Pilih data", ["Demo sintetis", "Unggah CSV sendiri"])
        uploaded = None
        if source_mode == "Unggah CSV sendiri":
            uploaded = st.file_uploader("Pilih file CSV", type=["csv"])
        st.divider()
        st.markdown("**Model AI**  \nRandom Forest Classifier")
        st.markdown("**Validasi**  \nKronologis 80:20")
        st.markdown("**Fitur utama**  \nHotspot · Cuaca · Gambut · ENSO · IOD")

    if source_mode == "Demo sintetis":
        if not DEMO_FILE.exists():
            st.error("File demo tidak ditemukan: data/demo_karhutla.csv")
            st.stop()
        raw = pd.read_csv(DEMO_FILE)
        st.warning(
            "Mode demo menggunakan data buatan yang dibuat untuk memeriksa alur aplikasi saja. "
            "Angka dan hasilnya bukan pengamatan nyata dan tidak boleh dikutip sebagai temuan penelitian."
        )
    else:
        if uploaded is None:
            st.warning("Unggah CSV untuk memulai, atau pilih mode demo untuk melihat alur aplikasi.")
            st.stop()
        try:
            raw = pd.read_csv(uploaded)
        except Exception as exc:  # noqa: BLE001 - user-facing CSV parsing error
            st.error(f"CSV tidak dapat dibaca: {exc}")
            st.stop()

    try:
        data, target_was_provided = prepare_data(raw)
        result = train_and_predict(data)
    except Exception as exc:  # noqa: BLE001 - convert validation/model errors to UI messages
        st.error(f"Data belum dapat diproses: {exc}")
        st.markdown("Periksa struktur CSV pada panduan penggunaan yang disertakan dalam paket.")
        st.stop()

    if not target_was_provided:
        st.caption(
            "Label pelatihan dibentuk dari jumlah hotspot pada minggu berikutnya: "
            "0 = Rendah, 1-4 = Sedang, dan 5 atau lebih = Tinggi. Ambang ini masih prototipe."
        )

    metric_1, metric_2, metric_3, metric_4 = st.columns(4)
    metric_1.metric("Wilayah", f"{data['region'].nunique():,}")
    metric_2.metric("Baris data", f"{len(data):,}")
    metric_3.metric("Akurasi holdout", f"{result['accuracy']:.1%}")
    metric_4.metric("Macro/balanced accuracy", f"{result['balanced_accuracy']:.1%}")
    st.caption(
        f"Model dilatih pada {result['train_rows']:,} baris dan dievaluasi pada "
        f"{result['test_rows']:,} baris. Awal periode uji: {result['cutoff'].date()}. "
        "Metrik hanya menggambarkan CSV yang sedang dimuat."
    )

    tab_forecast, tab_evaluation, tab_data = st.tabs(["🗺️ Prediksi wilayah", "📊 Evaluasi model", "🧾 Data & skema"])

    with tab_forecast:
        forecast = result["forecast"].copy()
        display_columns = ["region", "week_start", "predicted_risk", "confidence_pct"]
        st.subheader("Prediksi risiko minggu berikutnya")
        forecast_view = forecast[display_columns].rename(
            columns={
                "region": "Wilayah",
                "week_start": "Data terakhir",
                "predicted_risk": "Kategori risiko",
                "confidence_pct": "Keyakinan model (%)",
            }
        ).copy()
        forecast_view["Data terakhir"] = pd.to_datetime(forecast_view["Data terakhir"]).dt.strftime("%d %b %Y")
        forecast_view["Keyakinan model (%)"] = forecast_view["Keyakinan model (%)"].round(1)

        def risk_cell_style(value: str) -> str:
            palette = {
                "Rendah": "background-color: #E5F3E9; color: #21633B; font-weight: 700;",
                "Sedang": "background-color: #FFF3D6; color: #8A5A08; font-weight: 700;",
                "Tinggi": "background-color: #FCE8E6; color: #A4312B; font-weight: 700;",
            }
            return palette.get(value, "")

        styled_forecast = (
            forecast_view.style
            .map(risk_cell_style, subset=["Kategori risiko"])
            .format({"Keyakinan model (%)": "{:.1f}%"})
        )
        st.dataframe(styled_forecast, use_container_width=True, hide_index=True)
        csv_bytes = forecast[display_columns].to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Unduh hasil prediksi (CSV)",
            data=csv_bytes,
            file_name="prediksi_risiko_karhutla.csv",
            mime="text/csv",
        )

        map_col, probability_col = st.columns([1.12, 1], gap="large")
        with map_col:
            st.subheader("Peta titik wilayah")
            if {"latitude", "longitude"}.issubset(forecast.columns):
                map_data = forecast.dropna(subset=["latitude", "longitude"])[["latitude", "longitude"]]
                if not map_data.empty:
                    st.map(map_data.rename(columns={"latitude": "lat", "longitude": "lon"}), use_container_width=True)
                else:
                    st.caption("Koordinat belum tersedia pada CSV.")
            else:
                st.caption("Kolom latitude dan longitude bersifat opsional untuk tampilan peta.")

        with probability_col:
            st.subheader("Probabilitas per wilayah")
            probability_columns = [f"prob_{label}" for label in result["labels"]]
            prob_long = forecast[["region", *probability_columns]].copy()
            prob_long = prob_long.melt(id_vars="region", var_name="risk", value_name="probability")
            prob_long["risk"] = prob_long["risk"].str.replace("prob_", "", regex=False)
            prob_long["probability_pct"] = prob_long["probability"] * 100
            risk_colors = {"Rendah": "#3D9661", "Sedang": "#E0A52B", "Tinggi": "#C94C45"}
            fig_prob = px.bar(
                prob_long, x="probability_pct", y="region", color="risk",
                orientation="h", barmode="stack",
                category_orders={"risk": ["Rendah", "Sedang", "Tinggi"]},
                color_discrete_map=risk_colors,
                labels={"probability_pct": "Probabilitas (%)", "region": "Wilayah", "risk": "Risiko"},
            )
            fig_prob.update_layout(
                height=390, margin=dict(l=4, r=8, t=12, b=8),
                legend_title_text="Kategori",
                xaxis=dict(range=[0, 100], ticksuffix="%", gridcolor="#E8EEE9"),
                yaxis=dict(autorange="reversed"),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_prob, use_container_width=True, config={"displayModeBar": False})

    with tab_evaluation:
        st.subheader("Ringkasan classification report")
        st.dataframe(result["report"].round(3), use_container_width=True)
        eval_left, eval_right = st.columns(2, gap="large")
        with eval_left:
            st.subheader("Confusion matrix")
            fig_cm = px.imshow(
                result["confusion"], text_auto=True, aspect="auto",
                color_continuous_scale=["#F2F7F3", "#2D7950"],
                labels={"x": "Prediksi model", "y": "Label aktual", "color": "Jumlah"},
            )
            fig_cm.update_layout(height=380, margin=dict(l=5, r=5, t=15, b=5))
            st.plotly_chart(fig_cm, use_container_width=True, config={"displayModeBar": False})
        with eval_right:
            st.subheader("Feature importance")
            fig_imp = px.bar(
                result["importance"].sort_values("Importance"),
                x="Importance", y="Fitur", orientation="h",
                color_discrete_sequence=["#2D7950"],
            )
            fig_imp.update_layout(height=380, margin=dict(l=5, r=5, t=15, b=5))
            st.plotly_chart(fig_imp, use_container_width=True, config={"displayModeBar": False})
        st.caption(
            "Feature importance bukan bukti sebab-akibat. Evaluasi yang lebih kuat perlu "
            "data independen, pemeriksaan distribusi kelas, dan validasi bersama ahli."
        )

    with tab_data:
        st.subheader("Pratinjau dataset")
        st.dataframe(data.drop(columns=["_target"], errors="ignore").head(30), use_container_width=True)
        st.markdown("**Kolom wajib:** `region`, `week_start`, dan delapan fitur numerik.")
        st.code(", ".join(BASE_COLUMNS), language="text")
        st.markdown(
            "Kolom opsional: `risk_next_week` (label historis yang sudah disiapkan), "
            "`latitude`, dan `longitude`. Jika `risk_next_week` tidak tersedia, aplikasi "
            "membentuk label dari jumlah hotspot pada minggu berikutnya dalam wilayah yang sama."
        )

    st.divider()
    st.caption(
        "Catatan akademik: data demo bersifat sintetis. Ganti dengan data yang memiliki "
        "sumber, periode, satuan, dan metode agregasi yang terdokumentasi sebelum menarik kesimpulan."
    )


if __name__ == "__main__":
    show_app()
