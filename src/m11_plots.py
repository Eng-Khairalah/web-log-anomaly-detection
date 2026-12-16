"""Turkish publication figures for the M11 optimization experiments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve

__all__ = [
    "plot_baseline_vs_candidate",
    "plot_confusion_matrices",
    "plot_false_negative_reduction",
    "plot_feature_ablation",
    "plot_hyperparameter_search",
    "plot_latency_and_model_size",
    "plot_method_detection",
    "plot_precision_recall_curves",
    "plot_threshold_sensitivity",
]

MODEL_ORDER = ("baseline_m10", "baseline_m11_refit", "core_v2", "extended")
CANDIDATE_MODELS = ("baseline_m10", "core_v2", "extended")
SENSITIVITY_MODELS = ("baseline_m11_refit", "core_v2", "extended")
MODEL_LABELS = {
    "baseline_m10": "M10 temel modeli (core-http-v1)",
    "baseline_m11_refit": "M11 yeniden eğitim (core-http-v1)",
    "core_v2": "Aday core-http-v2",
    "extended": "Aday extended-http-v1",
}
SHORT_LABELS = {
    "baseline_m10": "M10 temel",
    "baseline_m11_refit": "M11 temel (yeniden)",
    "core_v2": "core-http-v2",
    "extended": "extended-http-v1",
}
MODEL_COLORS = {
    "baseline_m10": "#4c72b0",
    "baseline_m11_refit": "#8fb3d9",
    "core_v2": "#dd8452",
    "extended": "#c44e52",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "axes.unicode_minus": False,
        }
    )


def _save_figure(
    fig: plt.Figure,
    output_path: Path,
    *,
    tight_rect: tuple[float, float, float, float] | None = None,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if tight_rect is None:
        fig.tight_layout()
    else:
        fig.tight_layout(rect=tight_rect)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_baseline_vs_candidate(
    internal_results: Mapping[str, Any],
    official_results: Mapping[str, Any],
    output_path: Path,
) -> Path:
    """Grouped bars comparing key metrics on internal eval and official benchmark."""
    _configure_style()
    metric_keys = ("precision", "recall", "f1_score", "fpr")
    metric_labels = ("Kesinlik", "Duyarlılık", "F1", "FPR")
    panels = (
        ("M11 iç değerlendirme (gruplanmış)", internal_results),
        ("Resmi test (betimleyici, dondurma sonrası)", official_results),
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), sharey=True)
    x = np.arange(len(metric_keys))
    width = 0.8 / len(MODEL_ORDER)
    for ax, (title, results) in zip(axes, panels, strict=True):
        models = results["models"]
        for index, model_id in enumerate(MODEL_ORDER):
            payload = models[model_id]
            metrics = payload["effective_metrics"]
            values = [float(metrics[key]) for key in metric_keys]
            offset = (index - (len(MODEL_ORDER) - 1) / 2.0) * width
            ax.bar(
                x + offset,
                values,
                width=width,
                label=MODEL_LABELS[model_id],
                color=MODEL_COLORS[model_id],
                edgecolor="white",
                linewidth=0.5,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(metric_labels)
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("Değer")
        ax.set_title(title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=4,
        frameon=False,
    )
    fig.suptitle("Temel model ve M11 adaylarının temel metrik karşılaştırması", y=0.99)
    return _save_figure(fig, output_path, tight_rect=(0.0, 0.0, 1.0, 0.86))


def plot_precision_recall_curves(
    internal_arrays: Mapping[str, Mapping[str, Any]],
    official_arrays: Mapping[str, Mapping[str, Any]],
    internal_results: Mapping[str, Any],
    official_results: Mapping[str, Any],
    output_path: Path,
) -> Path:
    """Precision-recall trade-off curves on internal eval and descriptive test."""
    _configure_style()
    panels = (
        ("M11 iç değerlendirme", internal_arrays, internal_results),
        ("Resmi test (betimleyici, dondurma sonrası)", official_arrays, official_results),
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.4), sharey=True)
    for ax, (title, arrays, results) in zip(axes, panels, strict=True):
        for model_id in MODEL_ORDER:
            y = np.asarray(arrays[model_id]["y"], dtype=np.int64)
            scores = np.asarray(arrays[model_id]["scores"], dtype=np.float64)
            precision, recall, _ = precision_recall_curve(y, scores)
            ap = results["models"][model_id]["effective_metrics"]["pr_auc"]
            ax.plot(
                recall,
                precision,
                linewidth=1.8,
                color=MODEL_COLORS[model_id],
                label=f"{SHORT_LABELS[model_id]} (AP={float(ap):.3f})",
            )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("Duyarlılık (Recall)")
        ax.set_ylabel("Kesinlik (Precision)")
        ax.set_title(title)
        ax.legend(loc="upper right", frameon=True, framealpha=0.9)
    fig.suptitle("Kesinlik-duyarlılık (PR) ödünleşim eğrileri")
    return _save_figure(fig, output_path)


def plot_threshold_sensitivity(rows: Sequence[Mapping[str, Any]], output_path: Path) -> Path:
    """Validation F1/recall/FPR across validation-calibrated FPR budgets."""
    _configure_style()
    panels = (
        ("validation_f1_score", "Doğrulama F1 (bütçeye göre)", (0, 0)),
        ("internal_eval_f1_score", "İç değerlendirme F1", (0, 1)),
        ("internal_eval_recall", "İç değerlendirme duyarlılık", (1, 0)),
        ("internal_eval_fpr", "İç değerlendirme FPR", (1, 1)),
    )
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.0))
    for metric_key, title, (row_index, column_index) in panels:
        ax = axes[row_index, column_index]
        for model_id in SENSITIVITY_MODELS:
            model_rows = sorted(
                (row for row in rows if row["model_id"] == model_id),
                key=lambda item: float(item["target_fpr_budget"]),
            )
            budgets = [float(row["target_fpr_budget"]) * 100.0 for row in model_rows]
            values = [float(row[metric_key]) for row in model_rows]
            ax.plot(
                budgets,
                values,
                marker="o",
                linewidth=1.8,
                markersize=5,
                color=MODEL_COLORS[model_id],
                label=SHORT_LABELS[model_id],
            )
        ax.axvline(5.0, color="#555555", linestyle=":", linewidth=1.2)
        ax.set_xticks([1.0, 3.0, 5.0, 10.0, 20.0])
        ax.set_xticklabels(["%1", "%3", "%5", "%10", "%20"])
        ax.set_xlabel("Hedef FPR bütçesi (doğrulama kalibrasyonu)")
        ax.set_title(title)
        if metric_key == "internal_eval_fpr":
            observed_max = max(
                (float(row[metric_key]) for row in rows if row.get(metric_key) is not None),
                default=0.0,
            )
            ax.set_ylim(0.0, max(0.22, observed_max * 1.12))
        else:
            ax.set_ylim(0.0, 1.0)
        ax.legend(loc="best", frameon=True, framealpha=0.85)
    fig.suptitle("Eşik duyarlılığı: FPR bütçesi ile metrik değişimi (kesikli çizgi = %5)")
    return _save_figure(fig, output_path)


def plot_method_detection(internal_results: Mapping[str, Any], output_path: Path) -> Path:
    """Per-method recall and FPR bars on the M11 internal evaluation."""
    _configure_style()
    methods_recall = ("GET", "POST", "PUT")
    methods_fpr = ("GET", "POST")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.9), sharey=True)
    for ax, methods, metric_key, title in (
        (axes[0], methods_recall, "anomaly_recall", "Metot bazlı duyarlılık (Recall)"),
        (axes[1], methods_fpr, "normal_fpr", "Metot bazlı yanlış pozitif oranı (FPR)"),
    ):
        x = np.arange(len(methods))
        width = 0.8 / len(CANDIDATE_MODELS)
        for index, model_id in enumerate(CANDIDATE_MODELS):
            payload = internal_results["models"][model_id]
            by_method = {row["method"]: row for row in payload["by_method_effective"]}
            values = [
                0.0
                if by_method[method][metric_key] is None
                else float(by_method[method][metric_key])
                for method in methods
            ]
            offset = (index - (len(CANDIDATE_MODELS) - 1) / 2.0) * width
            bars = ax.bar(
                x + offset,
                values,
                width=width,
                label=MODEL_LABELS[model_id],
                color=MODEL_COLORS[model_id],
                edgecolor="white",
                linewidth=0.5,
            )
            for bar, method, value in zip(bars, methods, values, strict=True):
                if by_method[method][metric_key] is None:
                    text = "N/A"
                else:
                    text = f"{value:.2f}" if metric_key == "anomaly_recall" else f"{value:.3f}"
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + 0.015,
                    text,
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(methods)
        ax.set_ylim(0.0, 1.12)
        ax.set_title(title)
        ax.set_ylabel("Oran")
    axes[0].legend(loc="upper left", frameon=True, framealpha=0.9)
    axes[0].set_xlabel("HTTP metodu")
    axes[1].set_xlabel("HTTP metodu")
    fig.suptitle("HTTP metoduna göre tespit oranları — M11 iç değerlendirme")
    return _save_figure(fig, output_path)


def plot_confusion_matrices(
    internal_results: Mapping[str, Any],
    official_results: Mapping[str, Any],
    output_path: Path,
) -> Path:
    """Confusion matrices for M10 baseline and M11 candidates (effective thresholds)."""
    _configure_style()
    datasets = (
        ("M11 iç değerlendirme", internal_results),
        ("Resmi test (betimleyici, dondurma sonrası)", official_results),
    )
    models = CANDIDATE_MODELS
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2))
    for row_index, (dataset_label, results) in enumerate(datasets):
        matrices = [
            np.asarray(results["models"][model_id]["effective_metrics"]["confusion_matrix"])
            for model_id in models
        ]
        vmax = max(float(matrix.max()) for matrix in matrices)
        for column_index, (model_id, matrix) in enumerate(zip(models, matrices, strict=True)):
            ax = axes[row_index, column_index]
            ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax)
            for i in range(2):
                for j in range(2):
                    value = int(matrix[i, j])
                    color = "white" if value > 0.6 * vmax else "black"
                    ax.text(j, i, f"{value:,}", ha="center", va="center", color=color, fontsize=11)
            f1 = float(results["models"][model_id]["effective_metrics"]["f1_score"])
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Normal", "Anomali"])
            ax.set_yticklabels(["Normal", "Anomali"])
            ax.set_xlabel("Tahmin")
            ax.set_ylabel("Gerçek")
            ax.set_title(f"{dataset_label}\n{MODEL_LABELS[model_id]} | F1={f1:.3f}")
            ax.grid(False)
    fig.suptitle("Karışıklık matrisleri (etkin eşiklerle)")
    return _save_figure(fig, output_path)


def plot_feature_ablation(rows: Sequence[Mapping[str, Any]], output_path: Path) -> Path:
    """Validation-only feature ablation sorted by validation PR-AUC."""
    _configure_style()
    ordered = sorted(rows, key=lambda row: float(row["validation_pr_auc"]), reverse=True)
    labels = [str(row["description"]) for row in ordered]
    colors = []
    for row in ordered:
        group = row["group"]
        if group == "baseline_core_v1":
            colors.append(MODEL_COLORS["baseline_m10"])
        elif group == "core_v2":
            colors.append(MODEL_COLORS["core_v2"])
        elif group == "extended_http_v1":
            colors.append(MODEL_COLORS["extended"])
        else:
            colors.append("#9aa5b1")
    metrics = (
        ("validation_pr_auc", "Doğrulama PR-AUC"),
        ("validation_roc_auc", "Doğrulama ROC-AUC"),
        ("validation_f1_score", "Doğrulama F1"),
    )
    positions = np.arange(len(ordered))
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 7.4), sharey=True)
    for ax, (metric_key, title) in zip(axes, metrics, strict=True):
        values = [float(row[metric_key]) for row in ordered]
        bars = ax.barh(positions, values, color=colors, edgecolor="white", linewidth=0.6)
        for bar, value in zip(bars, values, strict=True):
            ax.text(
                value + 0.004,
                bar.get_y() + bar.get_height() / 2.0,
                f"{value:.4f}",
                va="center",
                fontsize=7.5,
            )
        ax.set_title(title)
        ax.set_xlabel("Doğrulama değeri")
        ax.set_xlim(max(0.0, min(values) - 0.08), min(1.0, max(values) + 0.07))
    axes[0].set_yticks(positions)
    axes[0].set_yticklabels(labels)
    axes[0].invert_yaxis()
    fig.suptitle("Özellik grubu ablasyonu (doğrulama yalnızca; ortak referans hiperparametreler)")
    return _save_figure(fig, output_path)


def plot_hyperparameter_search(rows: Sequence[Mapping[str, Any]], output_path: Path) -> Path:
    """Validation PR-AUC ranking for every grid candidate per profile."""
    _configure_style()
    profiles = ("core-http-v1", "core-http-v2", "extended-http-v1")
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.0), sharey=True)
    for ax, profile in zip(axes, profiles, strict=True):
        profile_rows = sorted(
            (row for row in rows if row["profile"] == profile),
            key=lambda row: float(row["validation_pr_auc"]),
            reverse=True,
        )
        ranks = np.arange(1, len(profile_rows) + 1)
        values = [float(row["validation_pr_auc"]) for row in profile_rows]
        color = (
            "#4c72b0"
            if profile == "core-http-v1"
            else "#dd8452"
            if profile == "core-http-v2"
            else "#c44e52"
        )
        ax.plot(ranks, values, marker="o", markersize=3.5, linewidth=1.2, color=color)
        selected = next(row for row in profile_rows if row["selected"])
        ax.scatter(
            [1],
            [float(selected["validation_pr_auc"])],
            marker="*",
            s=160,
            color="#111111",
            zorder=5,
            label="Seçilen aday",
        )
        annotation = (
            f"n={int(selected['n_estimators'])}, "
            f"ms={selected['max_samples']}, mf={selected['max_features']}"
        )
        ax.annotate(
            annotation,
            xy=(1, float(selected["validation_pr_auc"])),
            xytext=(8, -14),
            textcoords="offset points",
            fontsize=8,
            color="#111111",
        )
        ax.set_title(profile)
        ax.set_xlabel("Aday sırası (PR-AUC'ye göre azalan)")
        ax.set_ylabel("Doğrulama PR-AUC")
        ax.legend(loc="lower left", frameon=True, framealpha=0.9)
    fig.suptitle("Hiperparametre ızgarası — doğrulama PR-AUC sıralaması (48 aday / profil)")
    return _save_figure(fig, output_path)


def plot_latency_and_model_size(latency: Mapping[str, Any], output_path: Path) -> Path:
    """Single-record latency, batch latency per record and artifact size."""
    _configure_style()
    models = CANDIDATE_MODELS
    latency_models = latency["models"]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.9))
    x = np.arange(len(models))
    width = 0.36
    get_values = [float(latency_models[model]["single_get"]["median_ms"]) for model in models]
    post_values = [float(latency_models[model]["single_post"]["median_ms"]) for model in models]
    bars_get = axes[0].bar(
        x - width / 2, get_values, width=width, label="GET", color="#4c72b0", edgecolor="white"
    )
    bars_post = axes[0].bar(
        x + width / 2, post_values, width=width, label="POST", color="#dd8452", edgecolor="white"
    )
    for bars in (bars_get, bars_post):
        for bar in bars:
            axes[0].text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() * 1.02,
                f"{bar.get_height():.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([SHORT_LABELS[model] for model in models], rotation=12)
    axes[0].set_ylabel("Medyan gecikme (ms)")
    axes[0].set_title("Tek kayıt tahmin gecikmesi")
    axes[0].legend(loc="upper left", frameon=True)

    batch_values = [
        float(latency_models[model]["batch"]["median_ms_per_record"]) for model in models
    ]
    bars_batch = axes[1].bar(
        x,
        batch_values,
        color=[MODEL_COLORS[model] for model in models],
        edgecolor="white",
        width=0.6,
    )
    for bar, value in zip(bars_batch, batch_values, strict=True):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() * 1.02,
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([SHORT_LABELS[model] for model in models], rotation=12)
    axes[1].set_ylabel("Toplu tahminde kayıt başına medyan (ms)")
    axes[1].set_title("Toplu çıkarım gecikmesi")

    size_values = [
        float(latency_models[model]["artifact_size_bytes"]) / (1024 * 1024) for model in models
    ]
    bars_size = axes[2].bar(
        x,
        size_values,
        color=[MODEL_COLORS[model] for model in models],
        edgecolor="white",
        width=0.6,
    )
    for bar, value in zip(bars_size, size_values, strict=True):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() * 1.01,
            f"{value:.2f} MB",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([SHORT_LABELS[model] for model in models], rotation=12)
    axes[2].set_ylabel("Artefakt boyutu (MB)")
    axes[2].set_title("Joblib artefakt boyutu")
    fig.suptitle("Gecikme ve model boyutu karşılaştırması (dondurulmuş artefaktlar)")
    return _save_figure(fig, output_path)


def plot_false_negative_reduction(
    internal_results: Mapping[str, Any],
    official_results: Mapping[str, Any],
    output_path: Path,
) -> Path:
    """False-negative counts by HTTP method for baseline and M11 candidates."""
    _configure_style()
    datasets = (
        ("M11 iç değerlendirme", internal_results),
        ("Resmi test (betimleyici, dondurma sonrası)", official_results),
    )
    methods = ("GET", "POST", "PUT")
    models = CANDIDATE_MODELS
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.1), sharey=False)
    for ax, (dataset_label, results) in zip(axes, datasets, strict=True):
        base_fn = float(results["models"]["baseline_m10"]["effective_metrics"]["fn"])
        reductions: list[str] = []
        for model_id in ("core_v2", "extended"):
            model_fn = float(results["models"][model_id]["effective_metrics"]["fn"])
            reduction = (base_fn - model_fn) / base_fn * 100.0 if base_fn > 0 else 0.0
            reductions.append(f"{SHORT_LABELS[model_id]} %{reduction:.1f}")
        x = np.arange(len(methods))
        width = 0.8 / len(models)
        for index, model_id in enumerate(models):
            by_method = {
                row["method"]: row for row in results["models"][model_id]["by_method_effective"]
            }
            values = [int(by_method[method]["fn"]) for method in methods]
            offset = (index - (len(models) - 1) / 2.0) * width
            bars = ax.bar(
                x + offset,
                values,
                width=width,
                label=MODEL_LABELS[model_id],
                color=MODEL_COLORS[model_id],
                edgecolor="white",
                linewidth=0.5,
            )
            for bar, value in zip(bars, values, strict=True):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + max(values) * 0.01,
                    f"{value:,}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(methods)
        ax.set_xlabel("HTTP metodu")
        ax.set_ylabel("Yanlış negatif (FN) sayısı")
        ax.set_title(f"{dataset_label}\nToplam FN azalması: " + " | ".join(reductions))
    axes[0].legend(loc="upper right", frameon=True, framealpha=0.9)
    fig.suptitle("Yanlış negatif azalması (etkin eşiklerle)")
    return _save_figure(fig, output_path)
