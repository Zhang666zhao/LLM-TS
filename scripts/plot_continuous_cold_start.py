"""Plot Online Code-Evolving Synthesis Agent (CodeEvo-TS) Stage 1 & Stage 2 results.

Generates three figures inside --root-dir (default: work_dir/online_code_evolving_dlinear):
  1. stage1_evolution_codeevo.png: Stage 1 online MSE evolution + promoted code version annotations.
  2. stage1_causal_fitness_trajectory.png: Causal backtest fitness natural-selection curve.
  3. stage2_fullscale_bar_comparison.png: Stage 2 full-scale (n_target) vs Baselines, Oracle & MetaCaster.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

GROUPS = [
    ("electricity_H_K10", "electricity_H (C=1), K=10"),
    ("electricity_H_K20", "electricity_H (C=1), K=20"),
    ("ett1_15T_K10", "ett1_15T / ETTm1 (C=7), K=10"),
    ("ett1_15T_K20", "ett1_15T / ETTm1 (C=7), K=20"),
]


def _load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def plot_codeevo_suite(root_dir: Path) -> None:
    """Render Stage 1 evolution, causal fitness trajectory, and Stage 2 bar charts."""
    summary_path = root_dir / "all_groups_fullscale_summary.json"
    all_comp = json.loads(summary_path.read_text(encoding="utf-8"))

    # 1. Stage 1 MSE evolution + promoted code annotations (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.0), sharex=True)
    for ax, (gkey, title) in zip(axes.flat, GROUPS):
        s1 = all_comp[gkey]["stage1"]
        agent_records = _load_jsonl(root_dir / gkey / "agent_steps.jsonl")
        base_mse = np.array(s1["step_std_mse"]["baseline"])
        agent_mse = np.array(s1["step_std_mse"]["agent"])
        steps = np.arange(len(base_mse))
        cum_base = np.cumsum(base_mse) / (steps + 1)
        cum_agent = np.cumsum(agent_mse) / (steps + 1)

        ax.axvspan(-0.5, 3.5, color="#fef3c7", alpha=0.35, label="Early (0-3)" if gkey == "electricity_H_K10" else None)
        ax.axvspan(3.5, 7.5, color="#dbeafe", alpha=0.30, label="Mid (4-7)" if gkey == "electricity_H_K10" else None)
        ax.axvspan(7.5, 11.5, color="#dcfce7", alpha=0.35, label="Late (8-11)" if gkey == "electricity_H_K10" else None)

        ax.plot(steps, base_mse, color="#ef4444", linestyle="--", marker="o", markersize=4, linewidth=1.5, alpha=0.85, label="Baseline Step MSE")
        ax.plot(steps, agent_mse, color="#2563eb", marker="s", markersize=4, linewidth=1.8, label="CodeEvo-TS Agent Step MSE")
        ax.plot(steps, cum_base, color="#991b1b", linestyle=":", linewidth=1.6, label="Baseline Cumul. MSE")
        ax.plot(steps, cum_agent, color="#1e40af", linestyle="-.", linewidth=1.8, label="CodeEvo-TS Cumul. MSE")

        # Annotate ACCEPTED code version promotions
        acc_steps, acc_vals, acc_lbls = [], [], []
        for r in agent_records:
            ev = r["evolution"]
            if ev["status"] in ("SEED", "ACCEPTED"):
                acc_steps.append(r["step"])
                acc_vals.append(agent_mse[r["step"]])
                acc_lbls.append(ev["active_version"])
        ax.scatter(
            acc_steps,
            acc_vals,
            color="#059669",
            s=52,
            zorder=5,
            edgecolors="#064e3b",
            linewidth=0.8,
            label="Accepted Code Version" if gkey == "electricity_H_K10" else None,
        )
        for sx, sy, sl in zip(acc_steps, acc_vals, acc_lbls):
            ax.annotate(sl, xy=(sx, sy), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7.5, fontweight="bold", color="#065f46")

        imp = s1["overall_improvement"]["std_mse_improvement_pct"]
        win_r = s1["overall_improvement"]["win_rate_mse"] * 100.0
        ax.set_title(
            f"{title}\nS1 Base MSE={s1['baseline_overall']['std_mse']:.4f} vs "
            f"CodeEvo={s1['agent_overall']['std_mse']:.4f} ({imp:+.1f}%, Win={win_r:.0f}%)",
            fontsize=10.2,
        )
        ax.set_ylabel("Standardized MSE")
        ax.grid(alpha=0.25)

    axes[1, 0].set_xlabel("Stage 1 Continuous Step t (stride=32)")
    axes[1, 1].set_xlabel("Stage 1 Continuous Step t (stride=32)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8.6, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(
        "Stage 1 Online Code-Evolving Agent (v0 Seed -> Causal Feedback Evolution, n_syn=5,000)",
        fontsize=13,
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])
    p1 = root_dir / "stage1_evolution_codeevo.png"
    fig.savefig(p1, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot to {p1}")

    # 2. Strictly Causal Backtest Fitness Natural-Selection Trajectory (2x2)
    fig2, axes2 = plt.subplots(2, 2, figsize=(13.2, 8.6), sharex=True)
    for ax, (gkey, title) in zip(axes2.flat, GROUPS):
        agent_records = _load_jsonl(root_dir / gkey / "agent_steps.jsonl")
        evo_steps, inc_vals = [], []
        acc_x, acc_y, acc_l = [], [], []
        rej_x, rej_y = [], []
        for r in agent_records:
            ev = r["evolution"]
            if r["step"] == 0:
                continue
            t = r["step"]
            inc_f = ev["incumbent_fitness"]
            cand_f = ev["cand_fitness"]
            evo_steps.append(t)
            if ev["status"] == "ACCEPTED":
                inc_vals.append(cand_f)
                acc_x.append(t)
                acc_y.append(cand_f)
                acc_l.append(ev["candidate_id"])
            else:
                inc_vals.append(inc_f)
                if cand_f is not None:
                    rej_x.append(t)
                    rej_y.append(cand_f)

        ax.plot(evo_steps, inc_vals, color="#1d4ed8", linewidth=2.0, label="Active Incumbent Causal Fitness" if gkey == "electricity_H_K10" else None)
        if acc_x:
            ax.scatter(acc_x, acc_y, marker="*", s=130, color="#10b981", edgecolors="#064e3b", zorder=5, label="Accepted Candidate" if gkey == "electricity_H_K10" else None)
            for sx, sy, sl in zip(acc_x, acc_y, acc_l):
                ax.annotate(sl, xy=(sx, sy), xytext=(0, -12), textcoords="offset points", ha="center", fontsize=8.0, fontweight="bold", color="#065f46")
        if rej_x:
            ax.scatter(rej_x, rej_y, marker="x", s=55, color="#6b7280", zorder=4, label="Rejected Candidate" if gkey == "electricity_H_K10" else None)

        ax.set_title(f"{title} | Final={all_comp[gkey]['evolution_summary']['final_selected_version']}", fontsize=10.5)
        ax.set_ylabel("Causal Backtest Fitness (lower=better)")
        ax.grid(alpha=0.25)

    axes2[1, 0].set_xlabel("Stage 1 Evolution Step t")
    axes2[1, 1].set_xlabel("Stage 1 Evolution Step t")
    handles2, labels2 = axes2[0, 0].get_legend_handles_labels()
    fig2.legend(handles2, labels2, loc="upper center", ncol=3, fontsize=9.2, bbox_to_anchor=(0.5, 0.955))
    fig2.suptitle(
        "Strictly Causal Backtest Selection Trajectory (Zero Future Leakage)",
        fontsize=13,
        y=0.99,
    )
    fig2.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])
    p2 = root_dir / "stage1_causal_fitness_trajectory.png"
    fig2.savefig(p2, dpi=180, bbox_inches="tight")
    plt.close(fig2)
    print(f"Saved plot to {p2}")

    # 3. Stage 2 Full-Scale n_target Bar Comparison (2x2)
    metacaster_k10 = {
        "electricity_H_K10": 0.300,
        "electricity_H_K20": 0.300,
        "ett1_15T_K10": 0.376,
        "ett1_15T_K20": 0.376,
    }
    fig3, axes3 = plt.subplots(2, 2, figsize=(14, 9.2))
    model_order = [
        ("ColdStart_K_Baseline", "Cold-Start K Base", "#ef4444"),
        ("Stage1_Continuous_Baseline", "Stage1 Cont. Base", "#f97316"),
        ("Agent_CodeEvo_FullScale_K", "CodeEvo FullScale (K)", "#3b82f6"),
        ("Agent_CodeEvo_FullScale_Stage1", "CodeEvo FullScale (S1)", "#1d4ed8"),
        ("Oracle_FullReal_5000", "Oracle Real (5000)", "#10b981"),
    ]
    x = np.arange(len(model_order))
    width = 0.36

    for ax, (gkey, title) in zip(axes3.flat, GROUPS):
        s2 = all_comp[gkey]["stage2"]
        mods = s2["models"]
        n_tgt = s2["n_target_synthetic"]
        ver = s2["evolved_version"]
        vals_t100 = [mods[m[0]]["test_npy_100"]["std_mse"] for m in model_order]
        vals_cont = [mods[m[0]]["continuous_test_region"]["std_mse"] for m in model_order]

        b1 = ax.bar(x - width / 2, vals_t100, width, label="Official test.npy (100)" if gkey == "electricity_H_K10" else None, color=[m[2] for m in model_order], alpha=0.92)
        b2 = ax.bar(x + width / 2, vals_cont, width, label="Entire Cont. Test Region" if gkey == "electricity_H_K10" else None, color=[m[2] for m in model_order], alpha=0.48, hatch="//", edgecolor="#1f2937", linewidth=0.6)
        mc_val = metacaster_k10[gkey]
        ax.axhline(
            mc_val,
            color="#7e22ce",
            linestyle="--",
            linewidth=1.5,
            label="MetaCaster Paper (K=10)" if gkey == "electricity_H_K10" else None,
        )

        for rect in list(b1) + list(b2):
            h = rect.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

        imp_k = all_comp[gkey]["stage2_improvements"]["test_npy_100"]["fullscale_K_vs_ColdStartK_mse_pct"]
        imp_s1 = all_comp[gkey]["stage2_improvements"]["test_npy_100"]["fullscale_Stage1_vs_Stage1Base_mse_pct"]
        ax.set_title(
            f"{title} ({ver}) | n_target={n_tgt:,}\n"
            f"test.npy: Full(K) vs K_Base={imp_k:+.1f}%, Full(S1) vs S1_Base={imp_s1:+.1f}% | MetaCaster(K=10)={mc_val:.3f}",
            fontsize=9.8,
        )
        ax.set_xticks(x)
        ax.set_xticklabels([m[1] for m in model_order], rotation=15, ha="right", fontsize=8.2)
        ax.set_ylabel("Standardized MSE (lower is better)")
        ax.set_ylim(0, max(vals_t100 + vals_cont + [mc_val]) * 1.18)
        ax.grid(axis="y", alpha=0.25)

    handles3, labels3 = axes3[0, 0].get_legend_handles_labels()
    fig3.legend(handles3, labels3, loc="upper center", ncol=3, fontsize=9.2, bbox_to_anchor=(0.5, 0.955))
    fig3.suptitle(
        "Stage 2 Full-Scale CodeEvo-TS (n_target = 30,839 / 44,282) vs Baselines, Oracle & MetaCaster",
        fontsize=13,
        y=0.99,
    )
    fig3.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])
    p3 = root_dir / "stage2_fullscale_bar_comparison.png"
    fig3.savefig(p3, dpi=180, bbox_inches="tight")
    plt.close(fig3)
    print(f"Saved plot to {p3}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root-dir",
        type=Path,
        default=Path("work_dir/online_code_evolving_dlinear"),
    )
    args = parser.parse_args()
    plot_codeevo_suite(Path(args.root_dir))


if __name__ == "__main__":
    main()
