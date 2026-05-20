"""
evaluate_formation_v2.py — Evaluation of the Formation V2 PPO agent
====================================================================
Loads a PPO model and runs N deterministic evaluation episodes.

Usage:
  python3 evaluate_formation_v2.py \
      --model checkpoints_formation_v2/stage1_final.zip \
      --episodes 10

Output:
  Console statistics
  plots/formation_v2_eval.png  (4-panel figure)
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stable_baselines3 import PPO
from environment_formation_v2 import FormationEnvV2, WAYPOINTS

_EVAL_ACOUSTIC = {
    1: dict(drop_prob=0.0,  latency_max=0.05),
    2: dict(drop_prob=0.10, latency_max=0.30),
    3: dict(drop_prob=0.25, latency_max=0.50),
}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model",    default="checkpoints_formation_v2/stage1_final.zip")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--stage",    type=int, default=1, choices=[1, 2, 3])
    return p.parse_args()


def _run_episode(env: FormationEnvV2, model: PPO) -> dict:
    obs, info = env.reset()
    handshake  = info.get("handshake_success", False)

    total_reward  = 0.0
    steps         = 0
    form_errors:  list[float] = []
    leader_traj:  list[tuple] = []
    follower_traj: list[tuple] = []
    sonar_detections = 0
    wps_completed    = 0

    success = collision = timeout = False

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        total_reward += reward
        steps        += 1
        form_errors.append(float(info["form_err"]))
        leader_traj.append((float(info["lx"]), float(info["ly"])))
        follower_traj.append((float(info["fx"]), float(info["fy"])))
        wps_completed = int(info.get("wps_completed", 0))

        if terminated or truncated:
            if terminated:
                success   = reward > 50.0
                collision = not success
            else:
                timeout = True
            break

    return {
        "total_reward":   total_reward,
        "steps":          steps,
        "success":        success,
        "collision":      collision,
        "timeout":        timeout,
        "handshake":      handshake,
        "mean_form_err":  float(np.mean(form_errors)) if form_errors else 0.0,
        "max_form_err":   float(np.max(form_errors))  if form_errors else 0.0,
        "wps_completed":  wps_completed,
        "sonar_detections": sonar_detections,
        "form_errors":    form_errors,
        "leader_traj":    leader_traj,
        "follower_traj":  follower_traj,
    }


def evaluate(model_path: str, n_episodes: int, stage: int) -> None:
    if not os.path.exists(model_path):
        alt = model_path if model_path.endswith(".zip") else model_path + ".zip"
        if os.path.exists(alt):
            model_path = alt
        else:
            sys.exit(f"Model not found: {model_path}\n"
                     "  Run: python3 train_formation_v2.py --stage 1")

    cfg = _EVAL_ACOUSTIC[stage]
    env = FormationEnvV2(
        goal_x=36.27, goal_y=0.60, goal_z=-90.0,
        lateral_offset_y=3.0, max_steps=500, step_duration=0.3,
        acoustic_drop_prob=cfg["drop_prob"],
        acoustic_latency_max=cfg["latency_max"],
    )
    model = PPO.load(model_path, env=env)
    print(f"\n[Eval] Model: {model_path}  Stage {stage}  Episodes: {n_episodes}\n")

    results = []
    for ep in range(n_episodes):
        r = _run_episode(env, model)
        results.append(r)
        status = ("SUCCESS" if r["success"] else
                  ("COLLISION" if r["collision"] else "TIMEOUT"))
        print(f"  Ep {ep+1:3d}/{n_episodes}  {status:<10}  "
              f"R={r['total_reward']:7.1f}  steps={r['steps']:4d}  "
              f"form_err={r['mean_form_err']:.2f}m  "
              f"wps={r['wps_completed']}/6  "
              f"handshake={'OK' if r['handshake'] else 'FAIL'}")

    env.close()

    # Statistics
    print(f"\n{'=' * 55}")
    print("  === Evaluation Results ===")
    print(f"{'=' * 55}")
    print(f"  Success rate:       {np.mean([r['success'] for r in results])*100:5.1f} %")
    print(f"  Collision rate:     {np.mean([r['collision'] for r in results])*100:5.1f} %")
    print(f"  Timeout rate:       {np.mean([r['timeout'] for r in results])*100:5.1f} %")
    print(f"  Handshake rate:     {np.mean([r['handshake'] for r in results])*100:5.1f} %")
    print(f"  Mean form error:    {np.mean([r['mean_form_err'] for r in results]):.2f} m")
    print(f"  Mean wps completed: {np.mean([r['wps_completed'] for r in results]):.1f} / 6")
    print(f"  Mean reward:        {np.mean([r['total_reward'] for r in results]):.2f}")
    print(f"{'=' * 55}")

    os.makedirs("plots", exist_ok=True)
    _make_plots(results)


def _make_plots(results: list[dict]) -> None:
    rewards   = [r["total_reward"] for r in results]
    best_idx  = int(np.argmax(rewards))
    worst_idx = int(np.argmin(rewards))
    best  = results[best_idx]
    worst = results[worst_idx]

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle("Multi-AUV Formation V2 — PPO Evaluation",
                 fontsize=14, fontweight="bold")

    # ── Panel 1: XY trajectory (best episode) ─────────────────────────────────
    ax = axes[0, 0]
    lt = best["leader_traj"]
    ft = best["follower_traj"]
    if len(lt) > 1:
        lxs = [p[0] for p in lt]
        lys = [p[1] for p in lt]
        ax.plot(lxs, lys, "b-", lw=2.0, alpha=0.8, label="Leader")
        ax.plot(lxs, [y + 3.0 for y in lys],
                "b--", lw=1.0, alpha=0.3, label="Ideal slot (+3m)")
        ax.plot(lxs[0], lys[0], "bs", markersize=9, zorder=5)
    if len(ft) > 1:
        fxs = [p[0] for p in ft]
        fys = [p[1] for p in ft]
        ax.plot(fxs, fys, color="orange", lw=2.0, alpha=0.8, label="Follower")
        ax.plot(fxs[0], fys[0], "s", color="orange", markersize=9, zorder=5)
        ax.plot(fxs[-1], fys[-1], "^", color="orange", markersize=9, zorder=5)
    for i, (wx, wy) in enumerate(WAYPOINTS):
        ax.plot(wx, wy, "g.", markersize=10, zorder=6)
        ax.annotate(f"WP{i}", (wx, wy), textcoords="offset points",
                    xytext=(4, 4), fontsize=7, color="green")
    ax.plot(36.27, 0.60, "g*", markersize=14, zorder=7, label="Goal")
    ax.set_title(f"Trajectory — Best Ep {best_idx+1} "
                 f"(R={best['total_reward']:.0f}, err={best['mean_form_err']:.2f}m)")
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    ax.legend(fontsize=8); ax.set_aspect("equal"); ax.grid(True, alpha=0.3)

    # ── Panel 2: Formation error over time ─────────────────────────────────────
    ax = axes[0, 1]
    if best["form_errors"]:
        ax.plot(best["form_errors"], "g-", lw=1.5,
                label=f"Best Ep {best_idx+1} (R={best['total_reward']:.0f})")
    if worst["form_errors"] and worst_idx != best_idx:
        ax.plot(worst["form_errors"], "r-", lw=1.5,
                label=f"Worst Ep {worst_idx+1} (R={worst['total_reward']:.0f})")
    ax.axhline(3.0, color="gray", ls="--", lw=1.2, label="Success threshold: 3m")
    ax.set_title("Formation Error over Time")
    ax.set_xlabel("Step"); ax.set_ylabel("Formation error (m)")
    ax.legend(fontsize=8); ax.set_ylim(bottom=0); ax.grid(True, alpha=0.3)

    # ── Panel 3: Waypoints completed histogram ─────────────────────────────────
    ax = axes[1, 0]
    wps_counts = [r["wps_completed"] for r in results]
    bins = list(range(0, 8))
    ax.hist(wps_counts, bins=bins, color="steelblue", edgecolor="black",
            alpha=0.85, align="left")
    ax.set_title("Waypoints Completed per Episode")
    ax.set_xlabel("Waypoints completed (0–6)")
    ax.set_ylabel("Episodes")
    ax.set_xticks(range(7))
    ax.grid(axis="y", alpha=0.3)

    # ── Panel 4: Success / Timeout / Collision bar chart ──────────────────────
    ax = axes[1, 1]
    cats   = ["Success", "Collision", "Timeout"]
    vals   = [sum(r["success"] for r in results),
              sum(r["collision"] for r in results),
              sum(r["timeout"] for r in results)]
    colors = ["steelblue", "firebrick", "darkorange"]
    bars = ax.bar(cats, vals, color=colors, alpha=0.85, width=0.5)
    for bar, v in zip(bars, vals):
        if v > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                    str(int(v)), ha="center", va="bottom", fontsize=11)
    ax.set_title(f"Episode Outcomes (n={len(results)})")
    ax.set_ylabel("Episodes")
    ax.set_ylim(0, max(vals) * 1.3 + 1)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = "plots/formation_v2_eval.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Plot saved: {path}")


if __name__ == "__main__":
    args = _parse_args()
    evaluate(args.model, args.episodes, args.stage)
