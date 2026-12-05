"""Causal graph representation, Tigramite PCMCI discovery, and structural evaluation."""

from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from tigramite import data_processing as pp
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.pcmci import PCMCI

from src.data import REQUIRED_FEATURES, TARGET_COLUMN

ALL_NODES = REQUIRED_FEATURES + [TARGET_COLUMN]

GROUND_TRUTH_EDGES: list[tuple[str, str]] = [
    ("MachineLoad", "Temperature"),
    ("Pressure", "Temperature"),
    ("MachineLoad", "Vibration"),
    ("ToolWear", "Vibration"),
    ("Temperature", "Failure"),
    ("Vibration", "Failure"),
    ("ToolWear", "Failure"),
]


def build_ground_truth_graph() -> nx.DiGraph:
    """Return the ground-truth causal DAG for the simulated industrial system."""
    graph = nx.DiGraph()
    graph.add_nodes_from(ALL_NODES)
    graph.add_edges_from(GROUND_TRUTH_EDGES)
    return graph


def graph_to_dot(graph: nx.DiGraph) -> str:
    """Convert a NetworkX DiGraph to a Graphviz DOT string compatible with DoWhy."""
    lines = ["digraph {"]
    for node in graph.nodes():
        lines.append(f'  "{node}";')
    for src, dst in graph.edges():
        lines.append(f'  "{src}" -> "{dst}";')
    lines.append("}")
    return "\n".join(lines)


def graph_to_adjacency_list(graph: nx.DiGraph) -> dict[str, list[str]]:
    """Return sorted adjacency list mapping node -> list of outgoing neighbors."""
    return {str(node): sorted(str(nbr) for nbr in graph.successors(node)) for node in graph.nodes()}


def _enforce_dag(graph: nx.DiGraph, weights: dict[tuple[str, str], float]) -> nx.DiGraph:
    """Break any cycles by removing the weakest-weight edge in each cycle, and forbid edges out of Failure."""
    dag = graph.copy()
    # Failure is terminal outcome in this domain
    for dst in list(dag.successors(TARGET_COLUMN)):
        dag.remove_edge(TARGET_COLUMN, dst)

    while not nx.is_directed_acyclic_graph(dag):
        cycle = nx.find_cycle(dag, orientation="original")
        # cycle is list of (u, v, direction)
        weakest = min(cycle, key=lambda edge: weights.get((edge[0], edge[1]), 0.0))
        dag.remove_edge(weakest[0], weakest[1])
    return dag


def discover_causal_graph_pcmci(
    df: pd.DataFrame,
    nodes: list[str] | None = None,
    tau_max: int = 2,
    pc_alpha: float = 0.05,
) -> tuple[nx.DiGraph, dict[str, Any]]:
    """Discover a causal graph from time-series data using Tigramite's PCMCI algorithm.

    Assumptions:
      - Stationarity of time-series process
      - Causal sufficiency (no unobserved confounders)
      - Faithfulness and acyclic summary graph

    Returns:
        Tuple of (summary NetworkX DiGraph, discovery details dict).
    """
    var_names = nodes if nodes is not None else ALL_NODES
    missing = [c for c in var_names if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns for causal discovery: {missing}")

    values = df[var_names].to_numpy(dtype=float)
    # Standardize to stabilize partial correlation
    std = np.std(values, axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    norm_values = (values - np.mean(values, axis=0)) / std

    tg_df = pp.DataFrame(norm_values, var_names=var_names)
    parcorr = ParCorr(significance="analytic")
    pcmci = PCMCI(dataframe=tg_df, cond_ind_test=parcorr, verbosity=0)

    results = pcmci.run_pcmci(tau_max=tau_max, pc_alpha=pc_alpha)
    p_matrix = results["p_matrix"]
    val_matrix = results["val_matrix"]
    graph_arr = results["graph"]

    raw_lagged_edges: list[dict[str, Any]] = []
    summary_weights: dict[tuple[str, str], float] = {}

    n_vars = len(var_names)
    for i in range(n_vars):
        for j in range(n_vars):
            if i == j:
                continue
            for lag in range(tau_max + 1):
                link = graph_arr[i, j, lag]
                pval = float(p_matrix[i, j, lag])
                val = float(val_matrix[i, j, lag])
                # Directed link i -> j at lag (--> or o-o for contemporaneous if significant)
                is_directed = link == "-->"
                is_contemp_adj = lag == 0 and link in ("o-o", "x-x") and pval <= pc_alpha
                if is_directed or (is_contemp_adj and var_names[j] == TARGET_COLUMN):
                    src = var_names[i]
                    dst = var_names[j]
                    raw_lagged_edges.append(
                        {
                            "source": src,
                            "target": dst,
                            "lag": int(lag),
                            "strength": round(abs(val), 4),
                            "signed_val": round(val, 4),
                            "p_value": round(pval, 6),
                            "link_type": str(link),
                        }
                    )
                    key = (src, dst)
                    summary_weights[key] = max(summary_weights.get(key, 0.0), abs(val))

    summary_graph = nx.DiGraph()
    summary_graph.add_nodes_from(var_names)
    for (src, dst), weight in summary_weights.items():
        summary_graph.add_edge(src, dst, weight=round(weight, 4))

    summary_graph = _enforce_dag(summary_graph, summary_weights)

    details = {
        "method": "Tigramite PCMCI (ParCorr)",
        "tau_max": int(tau_max),
        "pc_alpha": float(pc_alpha),
        "lagged_edges": sorted(raw_lagged_edges, key=lambda x: x["strength"], reverse=True),
        "weak_edge_warning": any(e["strength"] < 0.1 for e in raw_lagged_edges),
    }
    return summary_graph, details


def evaluate_graph_structure(
    discovered: nx.DiGraph,
    truth: nx.DiGraph,
) -> dict[str, Any]:
    """Compare discovered DAG against ground-truth DAG using Precision, Recall, F1, and SHD."""
    disc_edges = set(discovered.edges())
    true_edges = set(truth.edges())

    tp = len(disc_edges & true_edges)
    fp = len(disc_edges - true_edges)
    fn = len(true_edges - disc_edges)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Structural Hamming Distance (SHD) over unordered node pairs
    nodes = sorted(set(truth.nodes()) | set(discovered.nodes()))
    shd = 0
    for idx, u in enumerate(nodes):
        for v in nodes[idx + 1 :]:
            t_uv = truth.has_edge(u, v)
            t_vu = truth.has_edge(v, u)
            d_uv = discovered.has_edge(u, v)
            d_vu = discovered.has_edge(v, u)
            if (t_uv, t_vu) != (d_uv, d_vu):
                shd += 1

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "shd": int(shd),
        "true_edge_count": len(true_edges),
        "discovered_edge_count": len(disc_edges),
        "matched_edges": sorted(disc_edges & true_edges),
        "missing_edges": sorted(true_edges - disc_edges),
        "extra_edges": sorted(disc_edges - true_edges),
    }

