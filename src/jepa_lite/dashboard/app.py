"""Optional lightweight Streamlit research dashboard reading real experiment outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        data: dict[str, Any] = json.load(f)
        return data


def main() -> None:
    try:
        import pandas as pd
        import streamlit as st
    except ImportError as exc:
        raise RuntimeError(
            "Dashboard dependencies missing. Install with: pip install -e '.[dashboard]'"
        ) from exc

    st.set_page_config(page_title="JEPA-Lite Research Dashboard", layout="wide")
    st.title("JEPA-Lite — Learning to Predict the World")
    st.caption("Independent research dashboard powered strictly by recorded experiment artifacts.")

    default_run = sys.argv[1] if len(sys.argv) > 1 else "runs"
    run_dir_str = st.sidebar.text_input("Experiment run directory", value=default_run)
    run_dir = Path(run_dir_str)

    if not run_dir.exists():
        st.info(
            f"No experiment directory found at `{run_dir}`. Run `jepa-lite train` or `jepa-lite smoke` first."
        )
        return

    summary = _load_json(run_dir / "summary.json")
    metrics_csv = run_dir / "metrics.csv"
    eval_json = _load_json(run_dir / "evaluation" / "results.json")

    tabs = st.tabs(
        ["Overview", "Training Analytics", "Masks & Predictions", "Representations", "Evaluation"]
    )

    with tabs[0]:
        if summary is None:
            st.info("No `summary.json` found in this directory.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            stats = summary.get("model_stats", {})
            c1.metric("Total Params", f"{stats.get('total_parameters', 0):,}")
            c2.metric("Trainable Params", f"{stats.get('trainable_parameters', 0):,}")
            c3.metric("Optimizer Steps", str(summary.get("global_step", 0)))
            c4.metric("Device", str(summary.get("device", "unknown")))
            st.json(summary)

    with tabs[1]:
        if not metrics_csv.exists():
            st.info("No `metrics.csv` found.")
        else:
            df = pd.read_csv(metrics_csv)
            st.dataframe(df.tail(25), use_container_width=True)
            for col in (
                "train_loss",
                "val_loss",
                "learning_rate",
                "ema_momentum",
                "grad_norm",
                "samples_per_sec",
            ):
                if col in df.columns:
                    sub = df[["step", col]].dropna()
                    if not sub.empty:
                        st.subheader(col)
                        st.line_chart(sub.set_index("step"))

    with tabs[2]:
        mask_imgs = (
            sorted((run_dir / "masks").glob("*.png")) if (run_dir / "masks").exists() else []
        )
        if not mask_imgs:
            st.info("No mask visualizations found.")
        else:
            for p in mask_imgs:
                st.image(str(p), caption=p.name, use_container_width=True)

    with tabs[3]:
        emb_imgs = (
            sorted((run_dir / "embeddings").glob("*.png"))
            if (run_dir / "embeddings").exists()
            else []
        )
        if not emb_imgs:
            st.info("No embedding visualizations found. Run `jepa-lite visualize-embeddings`.")
        else:
            for p in emb_imgs:
                st.image(str(p), caption=p.name, use_container_width=True)
        plot_dir = run_dir / "plots"
        for name in (
            "feature_variance.png",
            "effective_rank.png",
            "prediction_cosine_similarity.png",
        ):
            p = plot_dir / name
            if p.exists():
                st.image(str(p), caption=name)

    with tabs[4]:
        if eval_json is None:
            st.info("No `evaluation/results.json` found. Run `jepa-lite evaluate`.")
        else:
            st.json(eval_json)
            cm_path = run_dir / "evaluation" / "confusion_matrix.png"
            if cm_path.exists():
                st.image(str(cm_path), caption="Linear Probe Confusion Matrix")


if __name__ == "__main__":
    main()
