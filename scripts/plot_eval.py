"""A/B comparison figure from logs/eval/eval_results.json (run from /workspace/cyclo_mjlab)."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

d = json.load(open("logs/eval/eval_results.json"))
GROUPS = [("default", "A (default, w=-0.1)", "#257de0"), ("B", "B (w=-0.02)", "#f47230")]
TEXT, TEXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
CMDS = list(d["config"]["commands"])
METRICS = [
  ("lin_vel_err_mps", "Linear velocity error (m/s)"),
  ("yaw_rate_err_radps", "Yaw rate error (rad/s)"),
  ("action_rate_l2", "Action change (sum sq. diff)"),
  ("joint_acc_rms_radps2", "Joint accel RMS (rad/s^2)"),
]


def runs(g):
  return [r for r in d["runs"] if r["group"] == g]


def style(ax, title):
  ax.set_title(title, loc="left", fontsize=10, color=TEXT)
  for s in ("top", "right"):
    ax.spines[s].set_visible(False)
  for s in ("left", "bottom"):
    ax.spines[s].set_color(GRID)
  ax.tick_params(colors=TEXT2, labelsize=8.5)
  ax.yaxis.grid(True, color=GRID, lw=0.8)
  ax.set_axisbelow(True)


fig, axes = plt.subplots(2, 5, figsize=(17, 7.2), gridspec_kw={"height_ratios": [1, 1.1]})
fig.patch.set_facecolor("white")

# Row 1: overall mean over 4 commands, bar = mean of 3 train seeds, dots = each seed
for ax, (key, title) in zip(axes[0], METRICS + [("std", "Policy noise std (mean of 23)")]):
  for i, (g, label, col) in enumerate(GROUPS):
    vals = [r["policy_std"]["mean"] if key == "std" else r["overall"][key] for r in runs(g)]
    m = sum(vals) / len(vals)
    ax.bar(i, m, width=0.55, color=col, alpha=0.85, edgecolor="white", linewidth=2)
    ax.scatter([i - 0.12, i, i + 0.12], vals, s=28, color=TEXT, zorder=3, edgecolor="white", lw=1)
    ax.text(i, max(vals) * 1.04, f"{m:.3g}", ha="center", va="bottom", fontsize=9, color=TEXT)
  ax.set_xticks([0, 1], ["A", "B"])
  ax.set_ylim(0, max(ax.get_ylim()[1], 0) * 1.08)
  style(ax, title)

# Row 2: per-command group means, dots = each seed
for ax, (key, title) in zip(axes[1], METRICS):
  w = 0.36
  for j, (g, label, col) in enumerate(GROUPS):
    for c_i, c in enumerate(CMDS):
      vals = [r["per_command"][c][key] for r in runs(g)]
      x = c_i + (j - 0.5) * w
      ax.bar(x, sum(vals) / 3, width=w * 0.92, color=col, alpha=0.85,
             edgecolor="white", linewidth=2, label=label if c_i == 0 else None)
      ax.scatter([x] * 3, vals, s=14, color=TEXT, zorder=3, edgecolor="white", lw=0.8)
  ax.set_xticks(range(len(CMDS)), CMDS)
  style(ax, title.split(" (")[0] + ", by command")
  ax.title.set_fontsize(9.5)

ax = axes[1][4]
ax.axis("off")
cmd = d["config"]["commands"]
lines = [
  "Deterministic eval (no exploration noise), model_2999.pt",
  f"{d['config']['envs_per_command']} envs per command, eval seed {d['config']['eval_seed']}",
  f"{d['config']['steps']} steps (20 s), first {d['config']['warmup_steps']} steps excluded",
  "Identical initial state for all 6 models",
  "",
  "Commands (vx m/s, vy m/s, wz rad/s):",
] + [f"  {k}: {v}" for k, v in cmd.items()] + [
  "",
  "Fall rate: 0 / 1024 for all 6 models",
  "Bars = mean of 3 train seeds (42, 43, 44)",
  "Dots = individual seeds",
]
ax.text(0, 1, "\n".join(lines), va="top", fontsize=9, color=TEXT2, family="monospace")
h, l = axes[1][0].get_legend_handles_labels()
fig.legend(h, l, loc="upper right", frameon=False, fontsize=10, ncol=2)
fig.suptitle("K1 Rev2 velocity: A (default) vs B (action_rate_l2 = -0.02), deterministic evaluation",
             x=0.01, ha="left", fontsize=12.5, color=TEXT)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig("logs/eval/ab_comparison.png", dpi=130)
print("saved logs/eval/ab_comparison.png")
