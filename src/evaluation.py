"""Evaluation Module for 24-Hour-Ahead Soil Moisture Forecasting.

Calculates:
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- R² (Coefficient of Determination)
- MAPE (Mean Absolute Percentage Error)

Generates:
- Actual vs. Predicted Time-Series Curves (outputs/plots/04_actual_vs_predicted.png)
- Residual Distribution & Error Diagnostics (outputs/plots/05_residuals_analysis.png)
- Metric JSON Report (outputs/reports/evaluation_summary.json)
"""

import json
from pathlib import Path
from typing import Dict, Optional
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from src.plot_utils import (
        add_subplot_label,
        create_two_panel_figure,
        create_single_panel_figure,
        format_axis,
        format_legend,
        save_publication_figure,
        setup_publication_theme,
        MAIN_TITLE_SIZE
    )
except ImportError:
    from plot_utils import (
        add_subplot_label,
        create_two_panel_figure,
        create_single_panel_figure,
        format_axis,
        format_legend,
        save_publication_figure,
        setup_publication_theme,
        MAIN_TITLE_SIZE
    )


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    split_name: str = "Test"
) -> Dict[str, float]:
    """Compute standard regression metrics."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    
    # Safe MAPE calculation avoiding division by zero
    nonzero_mask = np.abs(y_true) > 1e-4
    if np.any(nonzero_mask):
        mape = float(np.mean(np.abs((y_true[nonzero_mask] - y_pred[nonzero_mask]) / y_true[nonzero_mask])) * 100.0)
    else:
        mape = 0.0
        
    metrics = {
        "Split": split_name,
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2_Score": round(r2, 4),
        "MAPE(%)": round(mape, 2),
    }
    return metrics


def run_evaluation_pipeline(
    model,
    splits: Dict,
    output_dir: Optional[Path] = None,
    plot_dir: Optional[Path] = None
) -> Dict:
    """Execute complete model evaluation, reporting, and visualization.
    
    Args:
        model: Fitted model object.
        splits: Dictionary containing train, val, and test splits.
        output_dir: Path for saving JSON metrics report.
        plot_dir: Path for saving plots.
        
    Returns:
        Dictionary containing metric summaries across all splits.
    """
    if output_dir is None:
        output_dir = Path(__file__).resolve().parent.parent / "outputs" / "reports"
    if plot_dir is None:
        plot_dir = Path(__file__).resolve().parent.parent / "outputs" / "plots"
        
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n========================================================")
    print(f"[*] Evaluating LightGBM Model Performance")
    print(f"========================================================")
    
    all_metrics = {}
    
    # Evaluate each partition
    for split_key in ["train", "val", "test"]:
        X, y, df_split = splits[split_key]
        preds = model.predict(X)
        metrics = evaluate_predictions(y.to_numpy(), preds, split_name=split_key.capitalize())
        all_metrics[split_key] = metrics
        
        print(f"  [{split_key.upper():5s} SET] MAE: {metrics['MAE']:.4f} | RMSE: {metrics['RMSE']:.4f} | R^2: {metrics['R2_Score']:.4f} | MAPE: {metrics['MAPE(%)']:.2f}%")
        if split_key == "test":
            print(f"  -> Plain English Meaning: AI predicts soil moisture 24h ahead with {metrics['R2_Score']*100:.1f}% pattern correlation (Avg error: +/- {metrics['MAE']:.1f}%).")
        
    # Generate Plots on the holdout Test Set
    X_test, y_test, df_test = splits["test"]
    test_preds = model.predict(X_test)
    test_timestamps = df_test["timestamp"]
    
    # 1. Actual vs Predicted Curve
    plot_path_pred = plot_dir / "04_actual_vs_predicted.png"
    generate_actual_vs_pred_plot(test_timestamps, y_test.to_numpy(), test_preds, all_metrics["test"], plot_path_pred)
    
    # 2. Residuals and Error Diagnostics
    plot_path_resid = plot_dir / "05_residuals_analysis.png"
    generate_residuals_plot(y_test.to_numpy(), test_preds, plot_path_resid)
    
    # Save JSON report
    json_path = output_dir / "evaluation_summary.json"
    with open(json_path, "w") as f:
        json.dump(all_metrics, f, indent=4)
    print(f"\n[+] Saved evaluation metrics report to: {json_path}")
    
    return all_metrics


def generate_actual_vs_pred_plot(
    timestamps: pd.Series,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metrics: Dict,
    save_path: Path
) -> None:
    """Generate high-resolution Actual vs Predicted comparison plot."""
    plot_dir = save_path.parent
    fig, ax = create_single_panel_figure(figsize=(14.0, 5.6))
    
    ax.plot(timestamps, y_true, label="Actual Ground Truth (24h Ahead)", color="#0f172a", linewidth=1.2, alpha=0.9)
    ax.plot(timestamps, y_pred, label="LightGBM Predicted (24h Ahead)", color="#0284c7", linewidth=1.2, linestyle="--")
    
    format_axis(
        ax,
        xlabel="Date / Time (Chronological Test Partition)",
        ylabel="Soil/Earth Moisture (%)"
    )
    format_legend(ax, loc="upper right")
    
    alt_path = plot_dir / "Prediction_Figure_01.png"
    save_publication_figure(fig, [save_path, alt_path])


def generate_residuals_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: Path
) -> None:
    """Generate residual error diagnostics plot with 2 vertically stacked subplots."""
    plot_dir = save_path.parent
    residuals = y_true - y_pred
    
    fig, (ax1, ax2) = create_two_panel_figure(
        figsize=(14.0, 7.4),
        sharex=False,
        gridspec_kw={"height_ratios": [1, 1], "hspace": 0.35}
    )
    
    # Subplot 1 (Top): Residuals vs Predicted
    ax1.scatter(y_pred, residuals, color="#0284c7", alpha=0.5, edgecolors="#0369a1", s=24, linewidth=0.5)
    ax1.axhline(0, color="#ef4444", linestyle="--", linewidth=1.2)
    format_axis(
        ax1,
        xlabel="Predicted Moisture (%)",
        ylabel="Residual (Actual - Predicted)"
    )
    add_subplot_label(ax1, "(a)", x=0.988, y=0.94)
    
    # Subplot 2 (Bottom): Residual Distribution Histogram
    ax2.hist(residuals, bins=40, color="#10b981", edgecolor="#065f46", alpha=0.75, density=True)
    ax2.axvline(0, color="#ef4444", linestyle="--", linewidth=1.2)
    format_axis(
        ax2,
        xlabel="Prediction Error (%)",
        ylabel="Probability Density"
    )
    add_subplot_label(ax2, "(b)", x=0.988, y=0.94)
    
    alt_path = plot_dir / "Residuals_Figure_01.png"
    save_publication_figure(fig, [save_path, alt_path])


if __name__ == "__main__":
    from src.data_loader import load_all_raw_data
    from src.preprocessing import combine_and_clean_datasets
    from src.hampel_filter import run_hampel_pipeline
    from src.ceemdan import run_ceemdan_pipeline
    from src.reconstruction import run_reconstruction_pipeline
    from src.feature_engineering import generate_features
    from src.model import chronological_train_val_test_split, train_lightgbm_model
    
    raw_24, raw_25 = load_all_raw_data()
    _, df_clean = combine_and_clean_datasets(raw_24, raw_25)
    df_hampel = run_hampel_pipeline(df_clean)
    df_imfs, imfs = run_ceemdan_pipeline(df_hampel)
    df_recon, _, _ = run_reconstruction_pipeline(df_imfs, imfs)
    df_ready, features, target = generate_features(df_recon)
    
    splits = chronological_train_val_test_split(df_ready, features, target)
    X_tr, y_tr, _ = splits["train"]
    X_v, y_v, _ = splits["val"]
    model = train_lightgbm_model(X_tr, y_tr, X_v, y_v)
    
    metrics = run_evaluation_pipeline(model, splits)
