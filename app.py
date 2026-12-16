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
    st.title("Prediksi Risiko Kebakaran Hutan dan Lahan Gambut")
    st.caption("MVP Artificial Intelligence | SDG 13: Climate Action | Random Forest")
    st.info(
        "Aplikasi ini merupakan alat bantu analisis awal, bukan sistem peringatan resmi. "
        "Prediksi perlu diverifikasi oleh pihak berwenang dan tidak boleh menjadi satu-satunya dasar keputusan."
    )

    with st.sidebar:
        st.header("Sumber data")
        source_mode = st.radio("Pilih data", ["Demo sintetis", "Unggah CSV sendiri"])
        uploaded = None
        if source_mode == "Unggah CSV sendiri":
            uploaded = st.file_uploader("Pilih file CSV", type=["csv"])
        st.divider()
        st.markdown("**Model:** Random Forest Classifier")
        st.markdown("**Pemisahan data:** kronologis 80:20")
        st.markdown("**Fitur:** hotspot, cuaca, gambut, ENSO, IOD")

    if source_mode == "Demo sintetis":
        if not DEMO_FILE.exists():
            st.error("File demo tidak ditemukan: data/demo_karhutla.csv")
            st.stop()
        raw = pd.read_csv(DEMO_FILE)
        st.warning(
            "Mode demo menggunakan data sintetis yang dibuat untuk memeriksa alur aplikasi. "
            "Angka dan hasil evaluasinya bukan pengamatan nyata dan tidak boleh dikutip sebagai temuan penelitian."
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

    tab_forecast, tab_evaluation, tab_data = st.tabs(["Prediksi wilayah", "Evaluasi model", "Data dan skema"])

    with tab_forecast:
        forecast = result["forecast"].copy()
        display_columns = ["region", "week_start", "predicted_risk", "confidence_pct"]
        st.subheader("Prediksi untuk minggu berikutnya")
        st.dataframe(
            forecast[display_columns].rename(
                columns={
                    "region": "Wilayah",
                    "week_start": "Data terakhir",
                    "predicted_risk": "Kategori risiko",
                    "confidence_pct": "Keyakinan model (%)",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
        csv_bytes = forecast[display_columns].to_csv(index=False).encode("utf-8")
        st.download_button(
            "Unduh hasil prediksi (CSV)",
            data=csv_bytes,
            file_name="prediksi_risiko_karhutla.csv",
            mime="text/csv",
        )

        st.subheader("Peta titik wilayah")
        if {"latitude", "longitude"}.issubset(forecast.columns):
            map_data = forecast.dropna(subset=["latitude", "longitude"])[["latitude", "longitude"]]
            if not map_data.empty:
                st.map(map_data.rename(columns={"latitude": "lat", "longitude": "lon"}), use_container_width=True)
            else:
                st.caption("Koordinat belum tersedia pada CSV.")
        else:
            st.caption("Kolom latitude dan longitude bersifat opsional untuk tampilan peta.")

        st.subheader("Probabilitas prediksi")
        probability_columns = [f"prob_{label}" for label in result["labels"]]
        prob_view = forecast[["region", *probability_columns]].set_index("region")
        prob_view.columns = [column.replace("prob_", "") for column in prob_view.columns]
        st.dataframe((prob_view * 100).round(1).astype(str) + "%", use_container_width=True)

    with tab_evaluation:
        st.subheader("Classification report")
        st.dataframe(result["report"].round(3), use_container_width=True)
        st.subheader("Confusion matrix")
        fig_cm = px.imshow(
            result["confusion"],
            text_auto=True,
            aspect="auto",
            labels={"x": "Prediksi model", "y": "Label aktual", "color": "Jumlah"},
        )
        st.plotly_chart(fig_cm, use_container_width=True)
        st.subheader("Feature importance")
        fig_imp = px.bar(
            result["importance"].sort_values("Importance"),
            x="Importance",
            y="Fitur",
            orientation="h",
            title="Kontribusi relatif fitur pada model",
        )
        st.plotly_chart(fig_imp, use_container_width=True)
        st.caption(
            "Feature importance bukan bukti sebab-akibat. Evaluasi yang lebih kuat perlu "
            "data independen, pemeriksaan distribusi kelas, dan validasi bersama ahli."
        )

    with tab_data:
        st.subheader("Cuplikan data yang dibaca")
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
        "Penggunaan akademik: data demo bersifat sintetis. Ganti dengan data yang memiliki "
        "sumber, periode, satuan, dan metode agregasi yang terdokumentasi sebelum menarik kesimpulan."
    )


if __name__ == "__main__":
    show_app()
