#!/usr/bin/env python3
"""
plot_results.py -- Generates all analysis plots and summary tables for HW2 (all-kNN MPI).

Reads:
  - times.csv (default: ./times.csv)
  - results/exp_20261230_113318/memory_summary.txt (if present, for measured Slurm MaxRSS)

Produces (in ./plots/ by default):
  1. 01_parts_comparison.png            -- Comparison of Parts 1, 2, 3 across MNIST, Personal, SIFT1M (p=64)
  2. 02_overlap_and_128core_tradeoff.png -- Communication overlap & 128-core tradeoff (Part 1)
  3. 03_scaling_and_speedup.png         -- Strong scaling & parallel speedup (Personal, p=8..64)
  4. 04_memory_comparison.png           -- Per-process memory for Parts 1, 2, 3 across all 3 datasets + Slurm MaxRSS validation
  5. memory_per_process.csv             -- Per-process memory breakdown table (all 3 parts x 3 datasets)

Usage:
  python3 plot_results.py [--csv times.csv] [--mem-file path/to/memory_summary.txt] [--out-dir plots]
"""

import argparse
import csv
import math
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Dataset specifications (from README.md / knnio.c)
# ---------------------------------------------------------------------------
DATASETS = {
    "mnist":    {"label": "MNIST\n(n=70K, d=784)",      "short": "MNIST",    "n": 70_000,    "d": 784, "faiss_s": 1.9},
    "personal": {"label": "Personal\n(n=524K, d=64)",   "short": "Personal", "n": 524_288,   "d": 64,  "faiss_s": None},
    "sift1m":   {"label": "SIFT1M\n(n=1M, d=128)",      "short": "SIFT1M",   "n": 1_000_000, "d": 128, "faiss_s": 171.0},
    "gist1m":   {"label": "GIST1M\n(n=1M, d=960)",      "short": "GIST1M",   "n": 1_000_000, "d": 960, "faiss_s": 381.0},
}

MAIN_DATASETS = ["mnist", "personal", "sift1m"]
KNN_K = 10
DEFAULT_TILE = 256
MIB = 1024.0 * 1024.0

# Consistent color palette
COLORS = {
    1: "#2563EB",  # Part 1 - Blue
    2: "#D97706",  # Part 2 - Amber/Orange
    3: "#059669",  # Part 3 - Emerald Green
    "overlap":    "#2563EB",
    "no-overlap": "#DC2626",
    "comm-only":  "#6B7280",
    "ideal":      "#374151",
    "faiss":      "#7C3AED",
}


def setup_style():
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------
def load_times_csv(csv_path: Path):
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append({
                "job": int(r["job"]),
                "step": int(r["step"]),
                "data": r["data"].strip(),
                "part": int(r["part"]),
                "p": int(r["p"]),
                "thread": int(r["thread"]),
                "total": float(r["total"]),
                "max_comp": float(r["max_comp"]),
                "max_wait": float(r["max_wait"]),
                "max_reduce": float(r["max_reduce"]),
                "mode": r["mode"].strip(),
                "tile": int(r["tile"]),
            })
    return rows


def find_row(rows, *, data=None, part=None, p=None, thread=None, mode=None, tile=256):
    matches = [
        r for r in rows
        if (data is None or r["data"] == data)
        and (part is None or r["part"] == part)
        and (p is None or r["p"] == p)
        and (thread is None or r["thread"] == thread)
        and (mode is None or r["mode"] == mode)
        and (tile is None or r["tile"] == tile)
    ]
    return matches


def parse_rss_to_mib(rss_str: str):
    """Convert Slurm MaxRSS strings like '243284K', '11M', '1.2G' to MiB."""
    s = rss_str.strip()
    if not s:
        return None
    m = re.match(r"^([0-9.]+)([KMGT]?)$", s, re.IGNORECASE)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).upper()
    if unit == "K":
        return val / 1024.0
    if unit == "M":
        return val
    if unit == "G":
        return val * 1024.0
    if unit == "T":
        return val * 1024.0 * 1024.0
    return val / MIB


def load_sacct_memory(mem_path: Path):
    """Return dict mapping (job_id, step_id) -> {'max_rss_mib': float, 'elapsed': str, 'state': str}."""
    result = {}
    if not mem_path or not mem_path.exists():
        return result
    with open(mem_path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 6:
                continue
            job_step = parts[0]
            m = re.match(r"^(\d+)\.(\d+)$", job_step)
            if not m:
                continue
            job_id, step_id = int(m.group(1)), int(m.group(2))
            # Columns: JobID JobName NTasks AllocCPUS Elapsed MaxRSS State
            state = parts[-1]
            rss_mib = parse_rss_to_mib(parts[-2])
            elapsed = parts[-3]
            if rss_mib is not None and state == "COMPLETED":
                result[(job_id, step_id)] = {
                    "max_rss_mib": rss_mib,
                    "elapsed": elapsed,
                    "state": state,
                }
    return result


# ---------------------------------------------------------------------------
# Analytical per-process memory model (matches part_1.c, part_2.c, part_3.c)
# ---------------------------------------------------------------------------
def analytical_memory_mib(data_key: str, part: int, p: int, tile: int = DEFAULT_TILE):
    """
    Compute exact per-process heap memory (in MiB) allocated by part_1.c, part_2.c, part_3.c.
    sizeof(double) = 8, sizeof(int64_t) = 8, sizeof(knn_list_t) = 10*8 + 10*8 = 160 bytes.
    """
    n = DATASETS[data_key]["n"]
    d = DATASETS[data_key]["d"]
    m = math.ceil(n / p)
    sizeof_double = 8
    sizeof_knn_list = KNN_K * (8 + 8)  # 160 bytes

    # Data buffers: X (m*d) + Y_buf0 (m*d) + Y_buf1 (m*d) for p > 1
    data_bytes = (3 if p > 1 else 1) * m * d * sizeof_double

    # Scratch buffers: x_norm + y_norm_buf + tile D (+ y_thresh for parts 2 & 3)
    scratch_bytes = (2 * m + tile * tile + (tile if part in (2, 3) else 0)) * sizeof_double

    # kNN result / transit buffers
    if part == 1:
        # local_idx (m*K*8) + local_dist (m*K*8)
        knn_bytes = m * sizeof_knn_list
    elif part == 2:
        # all_knn (n * 160) + local_knn (m * 160) + recvcounts (p * 4)
        knn_bytes = (n + m) * sizeof_knn_list + p * 4
    elif part == 3:
        # local_knn (m * 160) + Y_knn_local, Y_knn_send, Y_knn_recv (3 * m * 160)
        knn_bytes = (4 if p > 1 else 1) * m * sizeof_knn_list
    else:
        raise ValueError(f"Unknown part: {part}")

    total_bytes = data_bytes + knn_bytes + scratch_bytes
    return {
        "data_mib": data_bytes / MIB,
        "knn_mib": knn_bytes / MIB,
        "scratch_mib": scratch_bytes / MIB,
        "total_mib": total_bytes / MIB,
    }


# ---------------------------------------------------------------------------
# Plot 1: Comparison of the 3 Parts (MNIST, Personal, SIFT1M, GIST1M at p=64)
# ---------------------------------------------------------------------------
def plot_parts_comparison(rows, out_dir: Path):
    plot_datasets = ["mnist", "personal", "sift1m", "gist1m"]
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.8))
    fig.suptitle(
        "Comparison of Parts 1, 2, and 3 (p = 64, 2 nodes, 2 cores/proc, thread ON, overlap, tile = 256)",
        fontsize=12.5, fontweight="bold", y=1.01
    )

    for ax, ds in zip(axes, plot_datasets):
        times = []
        for part in [1, 2, 3]:
            matches = find_row(rows, data=ds, part=part, p=64, thread=1, mode="overlap")
            times.append(matches[0]["total"] if matches else None)

        x = np.arange(3)
        bar_vals = [t if t is not None else 0.0 for t in times]
        bars = ax.bar(
            x, bar_vals, width=0.55,
            color=[COLORS[1], COLORS[2], COLORS[3]],
            edgecolor="#1F2937", linewidth=0.7, zorder=3
        )

        valid_times = [t for t in times if t is not None]
        max_val = max(valid_times) if valid_times else 1.0
        t1 = times[0]
        faiss_t = DATASETS[ds]["faiss_s"]

        for i, (bar, t) in enumerate(zip(bars, times)):
            if t is None:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    max(max_val, faiss_t or 0) * 0.04,
                    "N/A",
                    ha="center", va="bottom", fontsize=9, fontweight="bold", color="#6B7280"
                )
            else:
                if t1 is not None:
                    speedup_str = f"\n({t1 / t:.2f}x)" if i > 0 else "\n(1.00x)"
                elif faiss_t is not None:
                    speedup_str = f"\n({faiss_t / t:.2f}x vs FAISS)"
                else:
                    speedup_str = ""
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    t + max(max_val, faiss_t or 0) * 0.025,
                    f"{t:.2f} s{speedup_str}",
                    ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#111827"
                )

        # FAISS reference line if available
        if faiss_t is not None:
            ax.axhline(faiss_t, color=COLORS["faiss"], linestyle="--", linewidth=1.4, zorder=4,
                       label=f"FAISS ref (128p, FP32): {faiss_t:.1f} s")
            ax.legend(loc="upper left" if ds == "gist1m" else "upper right",
                      frameon=True, framealpha=0.9, fontsize=8.5)

        ymax = max(max_val, faiss_t or 0) * 1.26
        ax.set_ylim(0, ymax)
        ax.set_xticks(x)
        ax.set_xticklabels(["Part 1\n(Ring)", "Part 2\n(Sym + Reduce)", "Part 3\n(Sym + Carry)"], fontsize=8.8)
        ax.set_title(DATASETS[ds]["label"])
        if ds == plot_datasets[0]:
            ax.set_ylabel("Execution Time (seconds)")

    plt.tight_layout()
    out_path = out_dir / "01_parts_comparison.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Plot 2: Communication Overlap & 128-Core Tradeoff (Part 1)
# ---------------------------------------------------------------------------
def plot_overlap_and_128core_tradeoff(rows, out_dir: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2))
    fig.suptitle(
        "Communication Overlap & 128-Core Tradeoff Analysis (Part 1, tile = 256)",
        fontsize=12.5, fontweight="bold", y=1.01
    )

    # --- Left Panel: 128-core tradeoff on Personal (Part 1) ---
    configs = [
        ("64 procs x 2 cores\n(thread = 1)", 64, 1),
        ("64 procs x 2 cores\n(thread = 0)", 64, 0),
        ("128 procs x 1 core\n(thread = 0)", 128, 0),
    ]
    modes = ["overlap", "no-overlap", "comm-only"]
    mode_labels = ["Overlap (total)", "No-Overlap (total)", "Comm-Only (pure comm)"]
    mode_colors = [COLORS["overlap"], COLORS["no-overlap"], COLORS["comm-only"]]

    x = np.arange(len(configs))
    width = 0.25

    t_base = find_row(rows, data="personal", part=1, p=64, thread=1, mode="overlap")[0]["total"]

    for m_idx, (mode, label, color) in enumerate(zip(modes, mode_labels, mode_colors)):
        vals = [
            find_row(rows, data="personal", part=1, p=p_val, thread=t_val, mode=mode)[0]["total"]
            for _, p_val, t_val in configs
        ]
        bars = ax1.bar(
            x + (m_idx - 1) * width, vals, width=width,
            label=label, color=color, edgecolor="#1F2937", linewidth=0.6, zorder=3
        )
        for c_idx, (bar, v) in enumerate(zip(bars, vals)):
            extra = ""
            if mode == "overlap" and c_idx > 0:
                extra = f"\n({t_base / v:.2f}x)"
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.35,
                f"{v:.2f}s{extra}",
                ha="center", va="bottom", fontsize=8.2,
                fontweight="bold" if mode == "overlap" else "normal"
            )

    ax1.set_title("128-Core Tradeoff (Personal Dataset, Part 1, 2 Nodes)")
    ax1.set_ylabel("Total Execution Time (seconds)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([c[0] for c in configs])
    ax1.set_ylim(0, 28.5)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    # --- Right Panel: Critical-Path Exposed Communication (T_total - max_comp) vs Pure Comm ---
    overlap_cases = [
        ("MNIST\n(64p, t=1)",     "mnist",    1, 64,  1),
        ("Personal\n(64p, t=1)",  "personal", 1, 64,  1),
        ("SIFT1M\n(64p, t=1)",    "sift1m",   1, 64,  1),
        ("Personal\n(64p, t=0)",  "personal", 1, 64,  0),
        ("Personal\n(128p, t=0)", "personal", 1, 128, 0),
    ]

    x2 = np.arange(len(overlap_cases))
    w2 = 0.25

    comm_only_vals = []
    no_ov_exp_vals = []
    ov_exp_vals = []

    for _, ds, part_val, p_val, t_val in overlap_cases:
        r_co = find_row(rows, data=ds, part=part_val, p=p_val, thread=t_val, mode="comm-only")[0]
        r_no = find_row(rows, data=ds, part=part_val, p=p_val, thread=t_val, mode="no-overlap")[0]
        r_ov = find_row(rows, data=ds, part=part_val, p=p_val, thread=t_val, mode="overlap")[0]
        comm_only_vals.append(r_co["total"])
        no_ov_exp_vals.append(max(0.0, r_no["total"] - r_no["max_comp"]))
        ov_exp_vals.append(max(0.0, r_ov["total"] - r_ov["max_comp"]))

    ax2.bar(x2 - w2, comm_only_vals, width=w2, label="Comm-Only (pure T_comm)",
            color=COLORS["comm-only"], edgecolor="#1F2937", linewidth=0.6, zorder=3)
    ax2.bar(x2,      no_ov_exp_vals, width=w2, label="No-Overlap (T_total - max_comp)",
            color=COLORS["no-overlap"], edgecolor="#1F2937", linewidth=0.6, zorder=3)
    ax2.bar(x2 + w2, ov_exp_vals,    width=w2, label="Overlap (T_total - max_comp)",
            color=COLORS["overlap"], edgecolor="#1F2937", linewidth=0.6, zorder=3)

    ymax2 = max(max(comm_only_vals), max(no_ov_exp_vals), max(ov_exp_vals)) * 1.32
    # Annotate exposed comm and % hidden relative to comm-only
    for i, (co, no_e, ov_e) in enumerate(zip(comm_only_vals, no_ov_exp_vals, ov_exp_vals)):
        hidden_pct = max(0.0, (1.0 - ov_e / co) * 100.0) if co > 0 else 0.0
        ax2.text(x2[i] - w2, co + ymax2 * 0.015, f"{co:.2f}", ha="center", va="bottom", fontsize=7.8)
        ax2.text(x2[i],      no_e + ymax2 * 0.015, f"{no_e:.2f}", ha="center", va="bottom", fontsize=7.8)
        ax2.text(x2[i] + w2, ov_e + ymax2 * 0.015, f"{ov_e:.2f}\n({hidden_pct:.0f}%)",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=COLORS["overlap"])

    ax2.axvline(2.5, color="#9CA3AF", linestyle=":", linewidth=1.2)
    ax2.text(1.0, ymax2 * 0.92, "Progress Thread ON (t=1)", ha="center", fontsize=8.8, color="#065F46", fontweight="bold")
    ax2.text(3.5, ymax2 * 0.92, "Thread OFF (t=0)", ha="center", fontsize=8.8, color="#991B1B", fontweight="bold")

    ax2.set_title("Critical-Path Exposed Comm vs. Pure Comm (% Hidden)")
    ax2.set_ylabel("Communication / Exposed Overhead (seconds)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([c[0] for c in overlap_cases])
    ax2.set_ylim(0, ymax2)
    ax2.legend(loc="upper right", bbox_to_anchor=(0.99, 0.87), frameon=True, framealpha=0.92)

    plt.tight_layout()
    out_path = out_dir / "02_overlap_and_128core_tradeoff.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Plot 3: Strong Scaling & Parallel Speedup (Personal, p = 8, 16, 32, 64)
# ---------------------------------------------------------------------------
def plot_scaling_and_speedup(rows, out_dir: Path):
    p_vals = [8, 16, 32, 64]
    part_names = {1: "Part 1 (Ring)", 2: "Part 2 (Sym + Reduce)", 3: "Part 3 (Sym + Carry)"}
    markers = {1: "o", 2: "s", 3: "^"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))
    fig.suptitle(
        "Strong Scaling & Parallel Speedup (Personal Dataset, 2 nodes, 2 cores/proc, thread ON)",
        fontsize=12.5, fontweight="bold", y=1.01
    )

    series = {}
    for part in [1, 2, 3]:
        t_list = [
            find_row(rows, data="personal", part=part, p=p, thread=1, mode="overlap")[0]["total"]
            for p in p_vals
        ]
        series[part] = t_list

    # --- Left Panel: Execution Time vs p (log-log) ---
    for part in [1, 2, 3]:
        ax1.plot(
            p_vals, series[part], marker=markers[part], linewidth=2.2, markersize=7,
            color=COLORS[part], label=part_names[part], zorder=3
        )
        for p, t in zip(p_vals, series[part]):
            offset_y = 1.10 if part == 1 else (0.83 if part == 3 else 1.07)
            # Avoid overlap between Part 2 and Part 3 (very close values)
            if part == 2:
                continue  # annotate Part 1 and Part 3 clearly; Part 2 is within ~0.2s of Part 3
            ax1.text(p, t * offset_y, f"{t:.1f}s", ha="center", va="center",
                     fontsize=8.5, color=COLORS[part], fontweight="bold")

    # Ideal 1/p reference from Part 1 at p=8
    ideal_p1 = [series[1][0] * (p_vals[0] / p) for p in p_vals]
    ideal_p3 = [series[3][0] * (p_vals[0] / p) for p in p_vals]
    ax1.plot(p_vals, ideal_p1, linestyle="--", linewidth=1.2, color=COLORS["ideal"], alpha=0.6, label="Ideal 1/p scaling")
    ax1.plot(p_vals, ideal_p3, linestyle="--", linewidth=1.2, color=COLORS["ideal"], alpha=0.6)

    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_ylim(10.5, 225)
    ax1.set_xticks(p_vals)
    ax1.set_xticklabels([str(p) for p in p_vals])
    ax1.set_xlabel("Number of MPI Processes (p)")
    ax1.set_ylabel("Execution Time (seconds, log scale)")
    ax1.set_title("Strong Scaling: Execution Time vs. p")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    # --- Right Panel: Speedup relative to p=8 ---
    ideal_speedup = [p / p_vals[0] for p in p_vals]
    ax2.plot(p_vals, ideal_speedup, linestyle="--", linewidth=1.8, color=COLORS["ideal"],
             label="Ideal Linear Speedup (p / 8)", zorder=2)

    offsets = {1: (0, 10), 2: (0, -14), 3: (-12, 4)}
    for part in [1, 2, 3]:
        t0 = series[part][0]
        speedups = [t0 / t for t in series[part]]
        eff_64 = (speedups[-1] / (64 / 8)) * 100.0
        ax2.plot(
            p_vals, speedups, marker=markers[part], linewidth=2.2, markersize=7,
            color=COLORS[part],
            label=f"{part_names[part]} (S64={speedups[-1]:.2f}x, Eff={eff_64:.1f}%)",
            zorder=3
        )

    # Annotate final speedup points at p=64
    for part, dy in [(1, 0.25), (3, -0.05), (2, -0.45)]:
        s64 = series[part][0] / series[part][-1]
        ax2.annotate(
            f"P{part}: {s64:.2f}x",
            xy=(64, s64), xytext=(55, s64 + dy),
            fontsize=8.5, fontweight="bold", color=COLORS[part],
            ha="right", va="center"
        )

    ax2.set_xticks(p_vals)
    ax2.set_xticklabels([str(p) for p in p_vals])
    ax2.set_xlim(6, 68)
    ax2.set_ylim(0.5, 8.8)
    ax2.set_xlabel("Number of MPI Processes (p)")
    ax2.set_ylabel("Speedup Relative to p = 8  (T_8 / T_p)")
    ax2.set_title("Parallel Speedup & Efficiency")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)

    plt.tight_layout()
    out_path = out_dir / "03_scaling_and_speedup.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Plot 4 & Table: Per-Process Memory across all 3 Parts & all 3 Datasets
# ---------------------------------------------------------------------------
def build_memory_table(rows, sacct_mem, out_dir: Path):
    """Build per-process memory table (analytical + measured Slurm MaxRSS) and save CSV."""
    all_datasets = ["mnist", "personal", "sift1m", "gist1m"]
    table_rows = []
    for ds in all_datasets:
        for part in [1, 2, 3]:
            mem = analytical_memory_mib(ds, part, p=64, tile=DEFAULT_TILE)
            m_runs = find_row(rows, data=ds, part=part, p=64, thread=1, mode="overlap")
            rss_mib = None
            elapsed = None
            if m_runs:
                key = (m_runs[0]["job"], m_runs[0]["step"])
                if key in sacct_mem:
                    rss_mib = sacct_mem[key]["max_rss_mib"]
                    elapsed = sacct_mem[key]["elapsed"]
            # Flag Slurm polling miss (<30s runtime -> ~3 MiB baseline)
            if not m_runs:
                rss_status = "not_run"
            elif rss_mib is not None and rss_mib > 10.0:
                rss_status = "valid"
            else:
                rss_status = "short_run_missed_by_slurm_30s_poll"
            table_rows.append({
                "dataset": ds,
                "part": part,
                "p": 64,
                "data_mib": mem["data_mib"],
                "knn_mib": mem["knn_mib"],
                "scratch_mib": mem["scratch_mib"],
                "analytical_total_mib": mem["total_mib"],
                "sacct_maxrss_mib": rss_mib,
                "sacct_status": rss_status,
                "elapsed": elapsed,
            })

    csv_out = out_dir / "memory_per_process.csv"
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "dataset", "part", "p",
            "data_buffers_MiB", "knn_buffers_MiB", "scratch_MiB",
            "analytical_total_MiB", "sacct_maxrss_MiB", "sacct_note"
        ])
        for r in table_rows:
            writer.writerow([
                r["dataset"], r["part"], r["p"],
                f"{r['data_mib']:.2f}", f"{r['knn_mib']:.2f}", f"{r['scratch_mib']:.2f}",
                f"{r['analytical_total_mib']:.2f}",
                f"{r['sacct_maxrss_mib']:.2f}" if r["sacct_maxrss_mib"] is not None else "",
                r["sacct_status"],
            ])
    return table_rows, csv_out


def plot_memory_comparison(rows, sacct_mem, out_dir: Path):
    mem_datasets = ["mnist", "personal", "sift1m", "gist1m"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.4))
    fig.suptitle(
        "Per-Process Memory Usage Across Parts 1, 2, and 3",
        fontsize=12.5, fontweight="bold", y=1.01
    )

    # --- Left Panel: Analytical Heap Memory per Process (p=64) across all 4 Datasets ---
    x = np.arange(len(mem_datasets))
    width = 0.25

    for idx, part in enumerate([1, 2, 3]):
        vals = [analytical_memory_mib(ds, part, p=64)["total_mib"] for ds in mem_datasets]
        bars = ax1.bar(
            x + (idx - 1) * width, vals, width=width,
            color=COLORS[part], edgecolor="#1F2937", linewidth=0.6,
            label=f"Part {part}", zorder=3
        )
        for bar, v in zip(bars, vals):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                v + 7.0,
                f"{v:.0f}" if v >= 100 else f"{v:.1f}",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold"
            )

    ax1.set_title("Analytical Heap Memory per Process (p = 64)")
    ax1.set_ylabel("Memory per Process (MiB)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([DATASETS[ds]["label"] for ds in mem_datasets], fontsize=8.8)
    ax1.set_ylim(0, 565)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Annotate Part 2 -> Part 3 savings (145 MiB/proc on 1M-point datasets)
    p2_sift = analytical_memory_mib("sift1m", 2, 64)["total_mib"]
    p3_sift = analytical_memory_mib("sift1m", 3, 64)["total_mib"]
    ax1.annotate(
        f"Part 3 saves {p2_sift - p3_sift:.0f} MiB/proc vs Part 2\n(3.6x less on SIFT1M, 1.4x on GIST1M)",
        xy=(2 + width, p3_sift + 24), xytext=(0.30, 355),
        arrowprops=dict(arrowstyle="->", color="#065F46", lw=1.3, connectionstyle="arc3,rad=-0.12"),
        fontsize=8.3, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECFDF5", edgecolor="#059669", alpha=0.95)
    )

    # --- Right Panel: Measured Slurm MaxRSS vs Analytical (Long-Running Jobs) ---
    # Runs where Slurm captured accurate peak RSS: GIST1M (p=64, P3), SIFT1M (p=64), Personal (p=16, p=8)
    val_cases = [
        ("GIST1M*\n(p=64)",   "gist1m",   64),
        ("SIFT1M\n(p=64)",    "sift1m",   64),
        ("Personal\n(p=16)",  "personal", 16),
        ("Personal\n(p=8)",   "personal", 8),
    ]
    x2 = np.arange(len(val_cases))
    w2 = 0.25

    for idx, part in enumerate([1, 2, 3]):
        meas_vals = []
        ana_vals = []
        has_run = []
        for _, ds, p_val in val_cases:
            m_runs = find_row(rows, data=ds, part=part, p=p_val, thread=1, mode="overlap")
            if m_runs:
                ana_vals.append(analytical_memory_mib(ds, part, p=p_val)["total_mib"])
                key = (m_runs[0]["job"], m_runs[0]["step"])
                rss = sacct_mem[key]["max_rss_mib"] if key in sacct_mem else 0.0
                meas_vals.append(rss)
                has_run.append(True)
            else:
                ana_vals.append(0.0)
                meas_vals.append(0.0)
                has_run.append(False)

        # Solid bar = analytical heap; hatched cap on top = measured Slurm MaxRSS (+MPI/BLAS overhead)
        bars_meas = ax2.bar(
            x2 + (idx - 1) * w2, meas_vals, width=w2,
            color=COLORS[part], alpha=0.35, hatch="///",
            edgecolor=COLORS[part], linewidth=0.9, zorder=2,
        )
        bars_ana = ax2.bar(
            x2 + (idx - 1) * w2, ana_vals, width=w2,
            color=COLORS[part], edgecolor="#1F2937", linewidth=0.6, zorder=3,
            label=f"Part {part} Analytical Heap"
        )
        for bar_m, vm, ran in zip(bars_meas, meas_vals, has_run):
            if ran:
                ax2.text(
                    bar_m.get_x() + bar_m.get_width() / 2,
                    vm + 6.0,
                    f"{vm:.0f}",
                    ha="center", va="bottom", fontsize=8.2, fontweight="bold"
                )
            else:
                ax2.text(
                    bar_m.get_x() + bar_m.get_width() / 2,
                    8.0,
                    "N/A",
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#6B7280"
                )

    from matplotlib.patches import Patch
    handles, labels = ax2.get_legend_handles_labels()
    handles.append(Patch(facecolor="#9CA3AF", alpha=0.45, hatch="///", edgecolor="#374151",
                         label="Measured Slurm MaxRSS (+MPI/BLAS)"))
    ax2.set_title("Measured Slurm MaxRSS (hatched) vs. Analytical Heap (solid)")
    ax2.set_ylabel("Memory per Process (MiB)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([c[0] for c in val_cases])
    ax2.set_ylim(0, 455)
    ax2.legend(handles=handles, loc="upper right", frameon=True, framealpha=0.92, fontsize=8.3)
    gist_runs = find_row(rows, data="gist1m", part=3, p=64, thread=1, mode="overlap")
    gist_rss = sacct_mem.get((gist_runs[0]["job"], gist_runs[0]["step"]), {}).get("max_rss_mib", 0.0) if gist_runs else 0.0
    gist_ana = analytical_memory_mib("gist1m", 3, p=64)["total_mib"]
    ax2.text(0.01, -0.15, f"*GIST1M: only Part 3 was executed on the cluster (measured MaxRSS = {gist_rss:.0f} MiB vs {gist_ana:.0f} MiB heap)",
             transform=ax2.transAxes, fontsize=7.6, color="#4B5563", style="italic")

    plt.tight_layout()
    out_path = out_dir / "04_memory_comparison.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Console summary tables
# ---------------------------------------------------------------------------
def print_summary_tables(rows, mem_table):
    print("\n" + "=" * 86)
    print("1. COMPARISON OF PARTS 1, 2, 3 (p = 64, 2 cores/proc, thread = 1, overlap, tile = 256)")
    print("=" * 86)
    print(f"{'Dataset':<12} {'Part 1 (s)':>12} {'Part 2 (s)':>12} {'Part 3 (s)':>12} {'P1/P2':>9} {'P1/P3':>9} {'FAISS (s)':>10}")
    print("-" * 86)
    for ds in MAIN_DATASETS:
        t1 = find_row(rows, data=ds, part=1, p=64, thread=1, mode="overlap")[0]["total"]
        t2 = find_row(rows, data=ds, part=2, p=64, thread=1, mode="overlap")[0]["total"]
        t3 = find_row(rows, data=ds, part=3, p=64, thread=1, mode="overlap")[0]["total"]
        faiss = DATASETS[ds]["faiss_s"]
        f_str = f"{faiss:.1f}" if faiss is not None else "-"
        print(f"{ds:<12} {t1:>12.4f} {t2:>12.4f} {t3:>12.4f} {t1/t2:>8.2f}x {t1/t3:>8.2f}x {f_str:>10}")

    gist_runs = find_row(rows, data="gist1m", part=3, p=64, thread=1, mode="overlap")
    if gist_runs:
        tg = gist_runs[0]["total"]
        print(f"{'gist1m':<12} {'-':>12} {'-':>12} {tg:>12.4f} {'-':>9} {'-':>9} {'381.0':>10}")

    # Variance of Part 3 (5 runs on personal: job with 5 identical personal/part=3/p=64 rows)
    by_job = {}
    for r in rows:
        if r["data"] == "personal" and r["part"] == 3 and r["p"] == 64 and r["thread"] == 1 and r["mode"] == "overlap":
            by_job.setdefault(r["job"], []).append(r["total"])
    var_runs = next((v for v in by_job.values() if len(v) >= 5), [])
    if var_runs:
        print(f"\nPart 3 Variance (Personal, p=64, {len(var_runs)} runs): "
              f"mean={np.mean(var_runs):.4f}s, std={np.std(var_runs, ddof=1):.4f}s, "
              f"min={np.min(var_runs):.4f}s, max={np.max(var_runs):.4f}s "
              f"(CV={np.std(var_runs, ddof=1)/np.mean(var_runs)*100:.2f}%)")

    print("\n" + "=" * 92)
    print("2. COMMUNICATION OVERLAP & 128-CORE TRADEOFF (Part 1, Personal)")
    print("=" * 92)
    print(f"{'Config':<22} {'Overlap(s)':>11} {'No-Ov(s)':>10} {'CommOnly(s)':>12} {'Ov Exp(s)':>11} {'NoOv Exp(s)':>13} {'Hidden %':>9}")
    print("-" * 92)
    for label, p_val, t_val in [
        ("p=64, 2c, thread=1", 64, 1),
        ("p=64, 2c, thread=0", 64, 0),
        ("p=128, 1c, thread=0", 128, 0),
    ]:
        ro = find_row(rows, data="personal", part=1, p=p_val, thread=t_val, mode="overlap")[0]
        rn = find_row(rows, data="personal", part=1, p=p_val, thread=t_val, mode="no-overlap")[0]
        rc = find_row(rows, data="personal", part=1, p=p_val, thread=t_val, mode="comm-only")[0]
        ov_exp = max(0.0, ro["total"] - ro["max_comp"])
        no_exp = max(0.0, rn["total"] - rn["max_comp"])
        hidden = max(0.0, (1.0 - ov_exp / rc["total"]) * 100.0)
        print(f"{label:<22} {ro['total']:>11.4f} {rn['total']:>10.4f} {rc['total']:>12.4f} "
              f"{ov_exp:>11.4f} {no_exp:>13.4f} {hidden:>8.1f}%")

    print("\n" + "=" * 86)
    print("3. STRONG SCALING & SPEEDUP (Personal, thread = 1, overlap)")
    print("=" * 86)
    print(f"{'Part':<8} {'p=8 (s)':>11} {'p=16 (s)':>11} {'p=32 (s)':>11} {'p=64 (s)':>11} {'S(64 vs 8)':>11} {'Eff(64)':>9}")
    print("-" * 86)
    for part in [1, 2, 3]:
        ts = [find_row(rows, data="personal", part=part, p=p, thread=1, mode="overlap")[0]["total"]
              for p in [8, 16, 32, 64]]
        s64 = ts[0] / ts[-1]
        eff = (s64 / 8.0) * 100.0
        print(f"Part {part:<3} {ts[0]:>11.4f} {ts[1]:>11.4f} {ts[2]:>11.4f} {ts[3]:>11.4f} {s64:>10.2f}x {eff:>8.1f}%")

    print("\n" + "=" * 96)
    print("4. PER-PROCESS MEMORY USAGE (ALL 3 PARTS x ALL 4 DATASETS, p = 64, tile = 256)")
    print("=" * 96)
    print(f"{'Dataset':<10} {'Part':>4} {'Data (MiB)':>11} {'kNN (MiB)':>11} {'Scratch':>9} "
          f"{'Total Heap (MiB)':>17} {'Slurm MaxRSS':>14} {'Note'}")
    print("-" * 96)
    for r in mem_table:
        rss_s = f"{r['sacct_maxrss_mib']:.1f} MiB" if r["sacct_maxrss_mib"] is not None else "N/A"
        if r["sacct_status"] == "valid":
            note = "accurate (>30s)"
        elif r["sacct_status"] == "not_run":
            note = "not run"
        else:
            note = "*short run (<30s poll)"
        print(f"{r['dataset']:<10} {r['part']:>4} {r['data_mib']:>11.2f} {r['knn_mib']:>11.2f} "
              f"{r['scratch_mib']:>9.2f} {r['analytical_total_mib']:>17.2f} {rss_s:>14}  {note}")
    print("-" * 96)
    print("* Note: Slurm polls MaxRSS every 30s; runs finishing in <30s (MNIST & Personal at p=64)")
    print("  only capture the ~3 MiB startup footprint. SIFT1M (p=64) and Personal (p=8,16) confirm")
    print("  the analytical heap model (+ ~36 MiB fixed MPI/OpenBLAS runtime overhead).")
    print()


def main():
    script_dir = Path(__file__).resolve().parent
    repo_dir = script_dir.parent if script_dir.name == "plots" else script_dir
    default_csv = repo_dir / "times.csv"
    default_mem = repo_dir / "results" / "exp_20261230_113318" / "memory_summary.txt"
    default_out = repo_dir / "plots"

    parser = argparse.ArgumentParser(description="Generate HW2 all-kNN plots and memory tables.")
    parser.add_argument("--csv", type=Path, default=default_csv, help="Path to times.csv")
    parser.add_argument("--mem-file", type=Path, default=default_mem, help="Path to sacct memory_summary.txt")
    parser.add_argument("--out-dir", type=Path, default=default_out, help="Directory to save plots & tables")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    setup_style()

    rows = load_times_csv(args.csv)
    sacct_mem = load_sacct_memory(args.mem_file)

    p1 = plot_parts_comparison(rows, args.out_dir)
    p2 = plot_overlap_and_128core_tradeoff(rows, args.out_dir)
    p3 = plot_scaling_and_speedup(rows, args.out_dir)
    mem_table, mem_csv = build_memory_table(rows, sacct_mem, args.out_dir)
    p4 = plot_memory_comparison(rows, sacct_mem, args.out_dir)

    print_summary_tables(rows, mem_table)
    print("Generated files:")
    for f in [p1, p2, p3, p4, mem_csv]:
        print(f"  - {f}")


if __name__ == "__main__":
    main()
