"""Evaluation module exports."""

from jepa_lite.evaluation.baselines import evaluate_random_baseline
from jepa_lite.evaluation.feature_extraction import ExtractedFeatures, extract_features
from jepa_lite.evaluation.knn import KNNResult, evaluate_knn, knn_classify
from jepa_lite.evaluation.linear_probe import LinearProbeResult, evaluate_linear_probe
from jepa_lite.evaluation.representation import (
    CollapseThresholds,
    analyze_model_representations,
    compute_effective_rank,
    compute_embedding_stats,
    detect_collapse_warnings,
)
from jepa_lite.evaluation.retrieval import retrieve_nearest_neighbors

__all__ = [
    "CollapseThresholds",
    "ExtractedFeatures",
    "KNNResult",
    "LinearProbeResult",
    "analyze_model_representations",
    "compute_effective_rank",
    "compute_embedding_stats",
    "detect_collapse_warnings",
    "evaluate_knn",
    "evaluate_linear_probe",
    "evaluate_random_baseline",
    "extract_features",
    "knn_classify",
    "retrieve_nearest_neighbors",
]
