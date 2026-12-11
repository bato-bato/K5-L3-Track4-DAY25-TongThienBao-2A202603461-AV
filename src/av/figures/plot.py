"""Generate Day 25 AV report figures from ``src/av/results/*.csv``."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG_DIR = Path(__file__).resolve().parent
RES_DIR = FIG_DIR.parent / "results"


def read_csv(name: str) -> list[dict[str, str]]:
    with open(RES_DIR / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_delay_sweep() -> Path:
    rows = read_csv("delay_sweep.csv")
    speeds = [15.0, 23.0, 30.0]
    series_spec = [
        ("pure_pursuit", False, "Pure Pursuit", "#1f77b4", "-"),
        ("stanley", False, "Stanley", "#d62728", "-"),
        ("mpc", False, "MPC (không bù trễ)", "#ff7f0e", "--"),
        ("mpc", True, "MPC (+ bù trễ)", "#2ca02c", "-"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.8), sharex=True, constrained_layout=True)

    for col, v in enumerate(speeds):
        ax_cte = axes[0, col]
        ax_jrk = axes[1, col]
        for kind, is_comp, label, color, ls in series_spec:
            sub = [
                r for r in rows
                if r["kind"] == kind
                and (bool(r.get("comp_delay")) == is_comp)
                and abs(float(r["v_set"]) - v) < 1e-6
            ]
            # Anchor MPC (+ delay comp) at delay=0 using the delay=0 MPC point for visual continuity
            if is_comp:
                zero = [
                    r for r in rows
                    if r["kind"] == kind
                    and not r.get("comp_delay")
                    and abs(float(r["v_set"]) - v) < 1e-6
                    and abs(float(r["delay"])) < 1e-6
                ]
                sub = zero + sub
            sub.sort(key=lambda r: float(r["delay"]))
            xs = np.array([float(r["delay"]) for r in sub])
            ctes = np.array([float(r["cte_rms"]) for r in sub])
            jrks = np.array([float(r["jerk_max_settled"]) for r in sub])
            oks = np.array([int(r["completed"]) == 1 for r in sub])

            ax_cte.plot(xs, ctes, linestyle=ls, color=color, linewidth=2.0, alpha=0.85, label=label)
            if oks.any():
                ax_cte.scatter(xs[oks], ctes[oks], color=color, marker="o", s=46, zorder=4)
            if (~oks).any():
                ax_cte.scatter(xs[~oks], ctes[~oks], color=color, marker="X", s=78, edgecolor="black", linewidth=0.7, zorder=5)

            ax_jrk.plot(xs, jrks, linestyle=ls, color=color, linewidth=2.0, alpha=0.85)
            if oks.any():
                ax_jrk.scatter(xs[oks], jrks[oks], color=color, marker="o", s=46, zorder=4)
            if (~oks).any():
                ax_jrk.scatter(xs[~oks], jrks[~oks], color=color, marker="X", s=78, edgecolor="black", linewidth=0.7, zorder=5)

        ax_cte.set_title(f"Tốc độ đặt v = {int(v)} m/s", fontsize=11, fontweight="bold")
        ax_cte.set_ylim(0.0, 0.56)
        ax_cte.grid(True, linestyle=":", alpha=0.55)
        ax_cte.set_xticks([0.0, 0.1, 0.2, 0.3])

        ax_jrk.set_yscale("log")
        ax_jrk.set_ylim(0.6, 1200.0)
        ax_jrk.grid(True, which="both", linestyle=":", alpha=0.45)
        ax_jrk.set_xlabel("Độ trễ actuator τ (s)", fontsize=10)
        ax_jrk.set_xticks([0.0, 0.1, 0.2, 0.3])

    axes[0, 0].set_ylabel("CTE rms (m)", fontsize=10)
    axes[1, 0].set_ylabel("jerk_max_settled (m/s³, thang log)", fontsize=10)

    # Legend including status markers
    handles, labels = axes[0, 0].get_legend_handles_labels()
    ok_h = plt.Line2D([0], [0], marker="o", color="gray", linestyle="None", markersize=7, label="Hoàn thành (goal)")
    fail_h = plt.Line2D([0], [0], marker="X", color="gray", markeredgecolor="black", linestyle="None", markersize=8, label="Hỏng (off_road)")
    fig.legend(handles + [ok_h, fail_h], labels + ["Hoàn thành (goal)", "Hỏng (off_road)"],
               loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=6, frameon=True, fontsize=9.2)
    fig.suptitle("Thí nghiệm A · Ảnh hưởng của độ trễ actuator lên sai số bám đường và độ êm (đường trống, AV-SIM)",
                 fontsize=12, fontweight="bold", y=1.13)

    out = FIG_DIR / "tn_a_delay_sweep.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_eval_safety() -> Path:
    rows = read_csv("eval.csv")
    delays = [0.0, 0.1, 0.2, 0.3]

    def agg(safety_flag: int):
        ctes, jrks, lats, comp = [], [], [], []
        for d in delays:
            sub = [r for r in rows if int(r["safety"]) == safety_flag and abs(float(r["delay"]) - d) < 1e-6]
            ctes.append(float(np.median([float(r["cte_rms"]) for r in sub])))
            jrks.append(float(np.median([float(r["jerk_max_settled"]) for r in sub])))
            lats.append(float(np.median([float(r["lat_acc_max"]) for r in sub])))
            comp.append(sum(int(r["completed"]) for r in sub))
        return np.array(ctes), np.array(jrks), np.array(lats), comp

    cte0, jrk0, lat0, cmp0 = agg(0)
    cte1, jrk1, lat1, cmp1 = agg(1)
    xs = np.array(delays)

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1), constrained_layout=True)

    # Panel 1: CTE rms
    ax = axes[0]
    ax.plot(xs, cte0, "-o", color="#d62728", linewidth=2.2, label="Controller (không filter)")
    ax.plot(xs, cte1, "-s", color="#2ca02c", linewidth=2.2, label="Controller + safety_filter")
    ax.axhline(0.30, color="#555555", linestyle="--", linewidth=1.2, label="Ngưỡng trễ 0 (0,30 m)")
    for i, d in enumerate(delays):
        ax.annotate(f"{cmp0[i]}/4", (d, cte0[i]), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8.5, color="#d62728", fontweight="bold")
        ax.annotate(f"{cmp1[i]}/4", (d, cte1[i]), textcoords="offset points", xytext=(0, -14),
                    ha="center", fontsize=8.5, color="#2ca02c", fontweight="bold")
    ax.set_title("Sai số bám đường (CTE rms trung vị)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Độ trễ actuator τ (s)")
    ax.set_ylabel("CTE rms (m)")
    ax.set_ylim(0.18, 0.74)
    ax.set_xticks(delays)
    ax.grid(True, linestyle=":", alpha=0.55)

    # Panel 2: jerk_max_settled
    ax = axes[1]
    ax.plot(xs, jrk0, "-o", color="#d62728", linewidth=2.2)
    ax.plot(xs, jrk1, "-s", color="#2ca02c", linewidth=2.2)
    ax.axhline(8.0, color="#555555", linestyle="--", linewidth=1.2, label="Ngưỡng trễ 0 (8,0 m/s³)")
    ax.set_yscale("log")
    ax.set_ylim(4.0, 400.0)
    ax.set_title("Độ giật sau ổn định (jerk_max_settled)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Độ trễ actuator τ (s)")
    ax.set_ylabel("jerk_max_settled (m/s³, thang log)")
    ax.set_xticks(delays)
    ax.grid(True, which="both", linestyle=":", alpha=0.45)

    # Panel 3: lat_acc_max
    ax = axes[2]
    ax.plot(xs, lat0, "-o", color="#d62728", linewidth=2.2)
    ax.plot(xs, lat1, "-s", color="#2ca02c", linewidth=2.2)
    ax.axhline(3.0, color="#555555", linestyle="--", linewidth=1.2, label="Giới hạn a_lat_max (3,0 m/s²)")
    ax.set_yscale("log")
    ax.set_ylim(0.8, 100.0)
    ax.set_title("Gia tốc ngang lớn nhất (lat_acc_max)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Độ trễ actuator τ (s)")
    ax.set_ylabel("lat_acc_max (m/s², thang log)")
    ax.set_xticks(delays)
    ax.grid(True, which="both", linestyle=":", alpha=0.45)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[:2] + [plt.Line2D([0], [0], color="#555555", linestyle="--", linewidth=1.2)],
               ["Controller (k_lat=2,5, k_soft=1,0)", "Controller + safety_filter", "Ngưỡng rubric / filter"],
               loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=3, frameon=True, fontsize=9.5)
    fig.suptitle("Thí nghiệm B · Đánh giá trên 4 seed eval (v_set = 23 m/s, có xe khác): đánh đổi an toàn và độ êm của safety_filter",
                 fontsize=11.5, fontweight="bold", y=1.18)

    out = FIG_DIR / "tn_b_controller_safety.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    p1 = plot_delay_sweep()
    p2 = plot_eval_safety()
    for p in (p1, p2):
        print(f"Saved {p} ({p.stat().st_size / 1024:.1f} KB)")
