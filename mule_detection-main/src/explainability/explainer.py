"""
src/explainability/explainer.py
===============================
Explainable AI (XAI) module for the Money Mule Detection System.

Provides three complementary levels of explainability:
  1. Global Explainability (Model-wide):
     SHAP TreeExplainer summary & mean |SHAP| bar plots across accounts,
     showing which behavioral, temporal, and topological features drive
     mule predictions overall.

  2. Local Explainability (Per-Account):
     SHAP values for individual flagged accounts in all_suspicious_accounts.csv,
     generating human-readable reason summaries (e.g., "high fan_out_ratio,
     high burst_score, low tx_amount_std"), a CSV report
     (account_explanations.csv), and local waterfall/bar plots for top mules.

  3. Graph / GNN Explainability (for --with-gnn):
     PyTorch Geometric GNNExplainer on top GNN-flagged accounts, identifying
     the most influential neighboring accounts/edges and node features,
     saved to gnn_explanations.csv and a subgraph importance plot.
"""

import os
import sys
import tempfile
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config.config import (
    OUTPUTS_PLOTS,
    OUTPUTS_RESULTS,
    PLOT_DPI,
    NODE_COLOR_MULE,
    NODE_COLOR_NORMAL,
    NODE_COLOR_SUSPECTED,
    RANDOM_STATE,
)

warnings.filterwarnings("ignore")

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

try:
    import torch
    from torch_geometric.explain import Explainer, GNNExplainer
    PYG_EXPLAIN_AVAILABLE = True
except ImportError:
    PYG_EXPLAIN_AVAILABLE = False


def _save_fig(fig, filename: str) -> str:
    """Save a matplotlib figure safely on Windows and return the path string."""
    OUTPUTS_PLOTS.mkdir(parents=True, exist_ok=True)
    target_path = OUTPUTS_PLOTS / f"{filename}.png"
    try:
        fig.savefig(str(target_path), dpi=PLOT_DPI, bbox_inches="tight")
    except Exception:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
            tmp_name = tmp.name
        try:
            fig.savefig(tmp_name, format="png", dpi=PLOT_DPI, bbox_inches="tight")
            if target_path.exists():
                target_path.unlink()
            os.replace(tmp_name, str(target_path))
        finally:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except Exception:
                    pass
    finally:
        plt.close(fig)
    print(f"  Saved -> {target_path}")
    return str(target_path)


def _extract_positive_shap(shap_values, expected_value) -> tuple[np.ndarray, float]:
    """
    Normalize SHAP outputs across binary classifiers (list, 3D array, or 2D array)
    into (2D array of shape [n_samples, n_features], scalar base_value).
    """
    if isinstance(shap_values, list):
        vals = np.asarray(shap_values[1] if len(shap_values) > 1 else shap_values[0])
    else:
        vals = np.asarray(shap_values)
        if vals.ndim == 3:
            vals = vals[:, :, 1] if vals.shape[2] > 1 else vals[:, :, 0]

    if isinstance(expected_value, (list, np.ndarray)):
        ev_arr = np.asarray(expected_value).ravel()
        base = float(ev_arr[1] if len(ev_arr) > 1 else ev_arr[0])
    else:
        base = float(expected_value)

    return vals, base


def _pick_tree_model(
    rf_model=None,
    rf_scaler=None,
    gb_model=None,
    gb_scaler=None,
    iso_model=None,
    iso_scaler=None,
):
    """Select the best available tree model for SHAP TreeExplainer."""
    if gb_model is not None:
        return "GradientBoosting", gb_model, gb_scaler
    if rf_model is not None:
        return "RandomForest", rf_model, rf_scaler
    if iso_model is not None:
        return "IsolationForest", iso_model, iso_scaler
    return None, None, None


def _build_reason_summary(
    row_raw: pd.Series,
    medians: pd.Series,
    shap_row: np.ndarray,
    feat_cols: list[str],
    top_k: int = 3,
) -> tuple[str, list[tuple[str, float, float]]]:
    """Build a human-readable explanation string for a single account."""
    order = np.argsort(np.abs(shap_row))[::-1][:top_k]
    parts = []
    details = []
    for idx in order:
        col = feat_cols[idx]
        s_val = float(shap_row[idx])
        raw_val = float(row_raw[col])
        med_val = float(medians[col])
        level = "high" if raw_val >= med_val else "low"
        sign = "+" if s_val >= 0 else ""
        parts.append(f"{level} {col} ({sign}{s_val:.3f})")
        details.append((col, s_val, raw_val))
    summary = "Driven by " + ", ".join(parts)
    return summary, details


def explain_tabular_models(
    feature_matrix: pd.DataFrame,
    feat_cols: list[str],
    ensemble_scores: pd.Series,
    suspicious_accounts: list,
    rf_model=None,
    rf_scaler=None,
    gb_model=None,
    gb_scaler=None,
    iso_model=None,
    iso_scaler=None,
    max_global_samples: int = 1000,
    top_local_plots: int = 3,
) -> pd.DataFrame | None:
    """
    Run Global & Local SHAP explainability on the best available tree model.
    Saves:
      - outputs/plots/11_shap_global_summary.png
      - outputs/plots/12_shap_local_top_mules.png
      - outputs/results/account_explanations.csv
    """
    if not SHAP_AVAILABLE:
        print("  SHAP not installed; skipping tabular explainability (pip install shap).")
        return None

    model_name, model, scaler = _pick_tree_model(
        rf_model=rf_model, rf_scaler=rf_scaler,
        gb_model=gb_model, gb_scaler=gb_scaler,
        iso_model=iso_model, iso_scaler=iso_scaler,
    )
    if model is None:
        print("  No tree model available for SHAP explainability.")
        return None

    print(f"\n--- Explainable AI: Global & Local SHAP ({model_name}) ---")

    fm = feature_matrix.copy()
    if "account" in fm.columns:
        fm = fm.set_index("account")

    # Match the exact feature columns used by classical ML models (which may
    # include post-Phase-3 numeric columns like community_id).
    expected_n = getattr(model, "n_features_in_", len(feat_cols))
    if len(feat_cols) != expected_n:
        drop_cols = {"account", "is_fraud", "source", "tx_id"}
        resolved_cols = [
            c for c in fm.columns
            if c not in drop_cols and pd.api.types.is_numeric_dtype(fm[c])
        ]
        if len(resolved_cols) == expected_n:
            feat_cols = resolved_cols

    X_raw_df = fm[feat_cols].fillna(0.0)
    X_model = scaler.transform(X_raw_df.values) if scaler is not None else X_raw_df.values
    X_scaled_df = pd.DataFrame(X_model, index=X_raw_df.index, columns=feat_cols)

    # 1. Global SHAP summary on a representative sample
    if len(X_scaled_df) > max_global_samples:
        X_global_df = X_scaled_df.sample(n=max_global_samples, random_state=RANDOM_STATE)
        X_global_raw = X_raw_df.loc[X_global_df.index]
    else:
        X_global_df = X_scaled_df
        X_global_raw = X_raw_df

    explainer = shap.TreeExplainer(model)
    raw_global_shap = explainer.shap_values(X_global_df.values)
    shap_global, base_val = _extract_positive_shap(raw_global_shap, explainer.expected_value)

    # Plot 11: Global Explainability (Bar + Beeswarm side by side)
    fig = plt.figure(figsize=(15, 7))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.2], wspace=0.35)

    ax1 = fig.add_subplot(gs[0])
    mean_abs = np.abs(shap_global).mean(axis=0)
    top_n = min(15, len(feat_cols))
    top_idx = np.argsort(mean_abs)[-top_n:]
    ax1.barh(
        [feat_cols[i] for i in top_idx],
        mean_abs[top_idx],
        color="#378ADD",
        alpha=0.88,
    )
    ax1.set_title(f"Global Feature Impact ({model_name})", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Mean |SHAP value|")
    ax1.spines[["top", "right"]].set_visible(False)

    ax2 = fig.add_subplot(gs[1])
    plt.sca(ax2)
    shap.summary_plot(
        shap_global,
        X_global_raw,
        max_display=top_n,
        show=False,
        plot_size=None,
    )
    ax2.set_title(f"SHAP Direction & Distribution ({model_name})", fontsize=12, fontweight="bold")

    _save_fig(fig, "11_shap_global_summary")

    # 2. Local SHAP explanations for flagged suspicious accounts
    susp_idx = [a for a in suspicious_accounts if a in X_scaled_df.index]
    if not susp_idx:
        susp_idx = ensemble_scores.sort_values(ascending=False).head(50).index.tolist()
        susp_idx = [a for a in susp_idx if a in X_scaled_df.index]

    # Sort suspicious accounts by ensemble score descending
    scores_aligned = ensemble_scores.reindex(susp_idx).fillna(0.0)
    susp_idx = scores_aligned.sort_values(ascending=False).index.tolist()

    X_local_df = X_scaled_df.loc[susp_idx]
    X_local_raw = X_raw_df.loc[susp_idx]
    raw_local_shap = explainer.shap_values(X_local_df.values)
    shap_local, _ = _extract_positive_shap(raw_local_shap, explainer.expected_value)

    medians = X_raw_df.median()
    records = []
    for i, acc in enumerate(susp_idx):
        summary, details = _build_reason_summary(
            X_local_raw.iloc[i], medians, shap_local[i], feat_cols, top_k=3
        )
        rec = {
            "account": acc,
            "ensemble_score": float(scores_aligned.loc[acc]),
            "model_explained": model_name,
            "explanation_summary": summary,
        }
        for rank, (fname, sval, rval) in enumerate(details, start=1):
            rec[f"top_{rank}_feature"] = fname
            rec[f"top_{rank}_shap"] = round(sval, 5)
            rec[f"top_{rank}_value"] = round(rval, 4)
        records.append(rec)

    exp_df = pd.DataFrame(records)
    out_csv = OUTPUTS_RESULTS / "account_explanations.csv"
    exp_df.to_csv(out_csv, index=False)
    print(f"  Saved {len(exp_df):,} per-account explanations -> {out_csv}")

    # Plot 12: Local SHAP contributions for top N suspicious accounts
    n_plots = min(top_local_plots, len(susp_idx))
    if n_plots > 0:
        fig, axes = plt.subplots(n_plots, 1, figsize=(10, 3.6 * n_plots))
        if n_plots == 1:
            axes = [axes]
        for i in range(n_plots):
            ax = axes[i]
            acc = susp_idx[i]
            s_row = shap_local[i]
            top_k_idx = np.argsort(np.abs(s_row))[-10:]
            vals = s_row[top_k_idx]
            names = [f"{feat_cols[j]} = {X_local_raw.iloc[i, j]:.2f}" for j in top_k_idx]
            colors = [NODE_COLOR_MULE if v > 0 else NODE_COLOR_NORMAL for v in vals]
            ax.barh(names, vals, color=colors, alpha=0.88)
            ax.axvline(0, color="#555555", linewidth=0.9)
            score_val = float(scores_aligned.loc[acc])
            ax.set_title(
                f"Account {acc} (Ensemble Score: {score_val:.3f}) — Local Feature Contributions",
                fontsize=11,
                fontweight="bold",
            )
            ax.set_xlabel("SHAP contribution (+ pushes toward Mule, - toward Normal)")
            ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        _save_fig(fig, "12_shap_local_top_mules")

    return exp_df


if PYG_EXPLAIN_AVAILABLE:
    class _GNNLogitsWrapper(torch.nn.Module):
        """Adapts (logits, embedding) GNN output to logits-only for PyG Explainer."""

        def __init__(self, gnn_model: torch.nn.Module):
            super().__init__()
            self.gnn_model = gnn_model

        def forward(self, x, edge_index):
            logits, _ = self.gnn_model(x, edge_index)
            return logits


def explain_gnn_accounts(
    gnn_res_dict: dict,
    feature_matrix: pd.DataFrame,
    feat_cols: list[str],
    top_k: int = 5,
    epochs: int = 100,
) -> pd.DataFrame | None:
    """
    Run PyTorch Geometric GNNExplainer on top GNN-flagged accounts.
    Identifies influential neighboring accounts/edges and node features.
    Saves:
      - outputs/results/gnn_explanations.csv
      - outputs/plots/13_gnn_subgraph_explanation.png
    """
    if gnn_res_dict is None:
        return None
    if not PYG_EXPLAIN_AVAILABLE:
        print("  torch_geometric.explain unavailable; skipping GNN explainability.")
        return None

    print("\n--- Explainable AI: Graph / GNNExplainer ---")
    model = gnn_res_dict["model"]
    data = gnn_res_dict["data"]
    account_idx = gnn_res_dict["account_idx"]
    proba_series = gnn_res_dict["proba_series"]

    idx_to_account = {idx: acc for acc, idx in account_idx.items()}
    top_accounts = [
        a for a in proba_series.sort_values(ascending=False).head(top_k).index.tolist()
        if a in account_idx
    ]
    if not top_accounts:
        print("  No accounts available for GNN explanation.")
        return None

    model.eval()
    wrapper = _GNNLogitsWrapper(model)
    explainer = Explainer(
        model=wrapper,
        algorithm=GNNExplainer(epochs=epochs),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config=dict(
            mode="multiclass_classification",
            task_level="node",
            return_type="raw",
        ),
    )

    edge_index_np = data.edge_index.cpu().numpy()
    fm_indexed = (
        feature_matrix.set_index("account")
        if "account" in feature_matrix.columns
        else feature_matrix
    )

    records = []
    first_plot_info = None

    for rank, acc in enumerate(top_accounts):
        node_id = account_idx[acc]
        explanation = explainer(data.x, data.edge_index, index=node_id)

        # Edge mask importance for incident edges
        edge_mask = (
            explanation.edge_mask.detach().cpu().numpy()
            if explanation.edge_mask is not None
            else np.zeros(edge_index_np.shape[1])
        )
        incident_mask = (edge_index_np[0] == node_id) | (edge_index_np[1] == node_id)
        incident_indices = np.where(incident_mask)[0]

        neighbor_scores = []
        for e_idx in incident_indices:
            u, v = int(edge_index_np[0, e_idx]), int(edge_index_np[1, e_idx])
            nbr_id = v if u == node_id else u
            direction = "out" if u == node_id else "in"
            nbr_acc = idx_to_account.get(nbr_id, str(nbr_id))
            neighbor_scores.append((nbr_acc, direction, float(edge_mask[e_idx]), nbr_id))

        neighbor_scores.sort(key=lambda x: x[2], reverse=True)
        top_nbrs = neighbor_scores[:5]

        # Node feature mask importance at target node
        if explanation.node_mask is not None:
            nm = explanation.node_mask.detach().cpu().numpy()
            target_feat_imp = nm[node_id] if nm.ndim == 2 else nm.ravel()
            top_f_idx = np.argsort(np.abs(target_feat_imp))[-5:][::-1]
            top_feats_str = "; ".join(
                f"{feat_cols[j]} ({float(target_feat_imp[j]):.3f})"
                for j in top_f_idx if j < len(feat_cols)
            )
        else:
            top_feats_str = ""

        nbr_summary = "; ".join(
            f"{nbr} [{direction}] (imp={imp:.3f})"
            for nbr, direction, imp, _ in top_nbrs
        )
        summary = (
            f"GNN proba={float(proba_series.loc[acc]):.3f}; "
            f"Key neighbors: {nbr_summary or 'none'}; "
            f"Key node features: {top_feats_str or 'none'}"
        )

        records.append({
            "account": acc,
            "gnn_proba": float(proba_series.loc[acc]),
            "top_neighbors": nbr_summary,
            "top_node_features": top_feats_str,
            "gnn_explanation_summary": summary,
        })

        if rank == 0:
            first_plot_info = (acc, node_id, neighbor_scores[:15])

    gnn_exp_df = pd.DataFrame(records)
    out_csv = OUTPUTS_RESULTS / "gnn_explanations.csv"
    gnn_exp_df.to_csv(out_csv, index=False)
    print(f"  Saved {len(gnn_exp_df):,} GNN explanations -> {out_csv}")

    # Plot 13: Ego subgraph importance for top GNN-flagged account
    if first_plot_info is not None:
        target_acc, target_id, top_edges = first_plot_info
        G_sub = nx.DiGraph()
        G_sub.add_node(target_acc)
        for nbr_acc, direction, imp, _ in top_edges:
            if direction == "out":
                G_sub.add_edge(target_acc, nbr_acc, weight=imp)
            else:
                G_sub.add_edge(nbr_acc, target_acc, weight=imp)

        fig, ax = plt.subplots(figsize=(10, 7))
        pos = nx.spring_layout(G_sub, seed=RANDOM_STATE, k=0.9)

        node_colors = []
        node_sizes = []
        for n in G_sub.nodes():
            if n == target_acc:
                node_colors.append(NODE_COLOR_SUSPECTED)
                node_sizes.append(650)
            else:
                is_m = (
                    int(fm_indexed.loc[n, "is_fraud"]) == 1
                    if (n in fm_indexed.index and "is_fraud" in fm_indexed.columns)
                    else False
                )
                node_colors.append(NODE_COLOR_MULE if is_m else NODE_COLOR_NORMAL)
                node_sizes.append(300)

        weights = [G_sub[u][v]["weight"] for u, v in G_sub.edges()]
        max_w = max(weights) if weights and max(weights) > 0 else 1.0
        edge_widths = [1.0 + 4.0 * (w / max_w) for w in weights]

        nx.draw_networkx_nodes(
            G_sub, pos, ax=ax, node_color=node_colors, node_size=node_sizes, alpha=0.92
        )
        nx.draw_networkx_edges(
            G_sub, pos, ax=ax, width=edge_widths, edge_color="#D85A30",
            alpha=0.75, arrows=True, arrowsize=14,
        )
        nx.draw_networkx_labels(G_sub, pos, ax=ax, font_size=8)

        legend_items = [
            mpatches.Patch(color=NODE_COLOR_SUSPECTED, label=f"Target ({target_acc})"),
            mpatches.Patch(color=NODE_COLOR_MULE, label="Known Mule Neighbor"),
            mpatches.Patch(color=NODE_COLOR_NORMAL, label="Normal Neighbor"),
        ]
        ax.legend(handles=legend_items, frameon=False, loc="upper left")
        ax.set_title(
            f"GNNExplainer Subgraph — Account {target_acc} (P={float(proba_series.loc[target_acc]):.3f})",
            fontsize=12,
            fontweight="bold",
        )
        ax.axis("off")
        _save_fig(fig, "13_gnn_subgraph_explanation")

    return gnn_exp_df


def run_explainability(
    feature_matrix: pd.DataFrame,
    feat_cols: list[str],
    ensemble_scores: pd.Series,
    suspicious_accounts: list,
    rf_model=None,
    rf_scaler=None,
    gb_model=None,
    gb_scaler=None,
    iso_model=None,
    iso_scaler=None,
    gnn_res_dict: dict | None = None,
) -> dict:
    """Run all enabled Explainable AI components and return summary artifacts."""
    tab_df = explain_tabular_models(
        feature_matrix=feature_matrix,
        feat_cols=feat_cols,
        ensemble_scores=ensemble_scores,
        suspicious_accounts=suspicious_accounts,
        rf_model=rf_model,
        rf_scaler=rf_scaler,
        gb_model=gb_model,
        gb_scaler=gb_scaler,
        iso_model=iso_model,
        iso_scaler=iso_scaler,
    )
    gnn_df = explain_gnn_accounts(
        gnn_res_dict=gnn_res_dict,
        feature_matrix=feature_matrix,
        feat_cols=feat_cols,
    )
    return {
        "tabular_explanations": tab_df,
        "gnn_explanations": gnn_df,
    }

