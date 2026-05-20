"""
evaluate_formation.py — Evaluation & Visualisierung des trainierten Formation-Agenten
=======================================================================================
Lädt ein PPO-Modell und führt N Evaluierungsepisoden mit deterministischer Policy aus.

Verwendung:
  python3 evaluate_formation.py \
      --model checkpoints_formation/formation_ppo_stage1_final.zip \
      --episodes 10

Ausgabe:
  - Konsolenstatistiken
  - plots/formation_evaluierung.png  (4-Panel-Figur)
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")   # kein Display erforderlich
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from stable_baselines3 import PPO
from environment_formation import FormationEnv


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Formation-Agent evaluieren",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--model", type=str,
        default="checkpoints_formation/formation_ppo_stage1_final.zip",
        help="Pfad zur gespeicherten .zip-Modelldatei",
    )
    p.add_argument(
        "--episodes", type=int, default=10,
        help="Anzahl Evaluierungsepisoden",
    )
    p.add_argument(
        "--stage", type=int, default=1, choices=[1, 2, 3],
        help="Akustisches Rauschprofil (1=kein, 2=realistisch, 3=hart)",
    )
    return p.parse_args()


# ── Acoustic-Profil für Evaluation ───────────────────────────────────────────

_EVAL_ACOUSTIC = {
    1: dict(drop_prob=0.0,  latency_max=0.05),
    2: dict(drop_prob=0.10, latency_max=0.50),
    3: dict(drop_prob=0.30, latency_max=0.50),
}


# ── Einzelne Episode auführen ─────────────────────────────────────────────────

def _episode_ausfuehren(
    env:   FormationEnv,
    model: PPO,
) -> dict:
    """
    Führt eine Episode mit deterministischer Policy aus.
    Gibt vollständige Per-Schritt-Daten zurück.
    """
    obs, _ = env.reset()

    total_reward   = 0.0
    steps          = 0
    form_errors    = []
    sonar_mins     = []
    leader_traj    = []     # [(x, y), ...]
    follower_traj  = []     # [(x, y), ...]
    dist_goals     = []

    success   = False
    collision = False
    timeout   = False

    while True:
        # Deterministische Aktion (kein Exploration-Rauschen)
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        total_reward  += reward
        steps         += 1

        form_errors.append(float(info["form_err"]))
        sonar_mins.append(float(info["sonar_min"]))
        dist_goals.append(float(info["dist_goal"]))
        leader_traj.append((float(info["lx"]), float(info["ly"])))
        follower_traj.append((float(info["fx"]), float(info["fy"])))

        if terminated or truncated:
            # Ausgang klassifizieren
            if terminated:
                # success = großer positiver Schritt-Reward + Zielkriterium
                if reward > 50.0:
                    success = True
                else:
                    collision = True
            else:
                timeout = True
            break

    return {
        "total_reward":    total_reward,
        "steps":           steps,
        "success":         success,
        "collision":       collision,
        "timeout":         timeout,
        "dist_final":      dist_goals[-1] if dist_goals else float("inf"),
        "mean_form_err":   float(np.mean(form_errors))  if form_errors else 0.0,
        "max_form_err":    float(np.max(form_errors))   if form_errors else 0.0,
        "min_sonar":       float(np.min(sonar_mins))    if sonar_mins  else float("inf"),
        "form_errors":     form_errors,
        "sonar_mins":      sonar_mins,
        "leader_traj":     leader_traj,
        "follower_traj":   follower_traj,
    }


# ── Hauptevaluierungsfunktion ─────────────────────────────────────────────────

def evaluieren(
    model_path:  str,
    n_episodes:  int,
    stage:       int,
) -> None:
    """Lädt Modell, führt Episoden aus, druckt Statistiken, speichert Plots."""

    # ── Modell prüfen ─────────────────────────────────────────────────────────
    if not os.path.exists(model_path):
        alt = model_path if model_path.endswith(".zip") else model_path + ".zip"
        if os.path.exists(alt):
            model_path = alt
        else:
            sys.exit(
                f"Fehler: Modell nicht gefunden: {model_path}\n"
                "  Bitte zuerst: python3 train_formation.py --stage 1"
            )

    # ── Umgebung ──────────────────────────────────────────────────────────────
    akustik = _EVAL_ACOUSTIC[stage]
    env = FormationEnv(
        goal_x               = 30.0,
        goal_y               =  0.0,
        goal_z               = -90.0,
        lateral_offset_y     =  3.0,
        max_steps            = 400,
        step_duration        =  0.5,
        acoustic_drop_prob   = akustik["drop_prob"],
        acoustic_latency_max = akustik["latency_max"],
    )

    model = PPO.load(model_path, env=env)
    print(f"\n[Evaluierung] Modell geladen: {model_path}")
    print(f"[Evaluierung] Starte {n_episodes} Episoden (Stage {stage})...\n")

    # ── Episoden ausführen ────────────────────────────────────────────────────
    ergebnisse = []

    for ep in range(n_episodes):
        erg = _episode_ausfuehren(env, model)
        ergebnisse.append(erg)

        status = "✓ ERFOLG" if erg["success"] else (
                 "✗ KOLLIS" if erg["collision"] else "⊘ TIMEOUT")
        print(
            f"  Ep {ep+1:3d}/{n_episodes}  {status}  "
            f"R={erg['total_reward']:7.1f}  "
            f"Schritte={erg['steps']:4d}  "
            f"FormFehler={erg['mean_form_err']:.2f}m  "
            f"dist={erg['dist_final']:.1f}m"
        )

    env.close()

    # ── Statistiken ───────────────────────────────────────────────────────────
    erfolge    = [e["success"]    for e in ergebnisse]
    kollision  = [e["collision"]  for e in ergebnisse]
    timeouts   = [e["timeout"]    for e in ergebnisse]
    rewards    = [e["total_reward"]  for e in ergebnisse]
    schritte   = [e["steps"]         for e in ergebnisse]
    form_means = [e["mean_form_err"] for e in ergebnisse]
    dists      = [e["dist_final"]    for e in ergebnisse]

    print(f"\n{'=' * 55}")
    print("  === Evaluation Results ===")
    print(f"{'=' * 55}")
    print(f"  Erfolgsrate:               {np.mean(erfolge)*100:5.1f} %")
    print(f"  Kollisionsrate:            {np.mean(kollision)*100:5.1f} %")
    print(f"  Mittlerer Formations-Fehler: {np.mean(form_means):.2f} m")
    print(f"  Mittlere Belohnung:        {np.mean(rewards):.2f}")
    print(f"  Mittlere Schrittanzahl:    {np.mean(schritte):.1f}")
    print(f"  Mittlere finale Distanz:   {np.mean(dists):.2f} m")
    print(f"{'=' * 55}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    os.makedirs("plots", exist_ok=True)
    _plots_erzeugen(ergebnisse, ergebnisse, erfolge, kollision, timeouts, form_means)


# ── Plot-Erzeugung ────────────────────────────────────────────────────────────

def _plots_erzeugen(
    ergebnisse, alle, erfolge, kollision, timeouts, form_means,
) -> None:
    """Erzeugt und speichert vier Auswertungsplots als PNG."""

    fig, achsen = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle("Multi-AUV Formation — PPO Evaluierungsergebnisse",
                 fontsize=14, fontweight="bold")

    rewards = [e["total_reward"] for e in ergebnisse]
    bestes_idx   = int(np.argmax(rewards))
    schlechtester_idx = int(np.argmin(rewards))

    # ── Panel 1: Formationsfehler über Zeit (beste + schlechteste Episode) ────
    ax = achsen[0, 0]

    bestes    = ergebnisse[bestes_idx]
    schlechtestes = ergebnisse[schlechtester_idx]

    if bestes["form_errors"]:
        ax.plot(bestes["form_errors"],
                color="green", linewidth=1.5, alpha=0.9,
                label=f"Beste Ep. {bestes_idx+1} (R={bestes['total_reward']:.0f})")

    if schlechtestes["form_errors"] and schlechtester_idx != bestes_idx:
        ax.plot(schlechtestes["form_errors"],
                color="red", linewidth=1.5, alpha=0.9,
                label=f"Schlechteste Ep. {schlechtester_idx+1} "
                      f"(R={schlechtestes['total_reward']:.0f})")

    # Erfolgsschwelle
    ax.axhline(2.5, color="gray", linestyle="--", linewidth=1.2,
               label="Erfolgsschwelle: 2.5 m")

    ax.set_title("Formationsfehler über Zeit")
    ax.set_xlabel("Schritt")
    ax.set_ylabel("Formationsfehler (m)")
    ax.legend(fontsize=8)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)

    # ── Panel 2: Ergebnis-Balkendiagramm ──────────────────────────────────────
    ax = achsen[0, 1]

    kategorien = ["Erfolg", "Kollision", "Timeout"]
    werte      = [
        sum(erfolge),
        sum(kollision),
        sum(timeouts),
    ]
    farben = ["steelblue", "firebrick", "darkorange"]

    bars = ax.bar(kategorien, werte, color=farben, alpha=0.85, width=0.5)

    # Werte über den Balken
    for bar, v in zip(bars, werte):
        if v > 0:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.1,
                    str(int(v)), ha="center", va="bottom", fontsize=11)

    ax.set_title(f"Episodenergebnisse (n={len(ergebnisse)})")
    ax.set_ylabel("Anzahl Episoden")
    ax.set_ylim(0, max(werte) * 1.25 + 1)
    ax.grid(axis="y", alpha=0.3)

    # ── Panel 3: XY-Trajektorie der besten Episode ────────────────────────────
    ax = achsen[1, 0]

    lt = bestes["leader_traj"]
    ft = bestes["follower_traj"]

    if len(lt) > 1:
        lx_list = [p[0] for p in lt]
        ly_list = [p[1] for p in lt]
        ax.plot(lx_list, ly_list, "b-", linewidth=2.0, alpha=0.8, label="Leader")
        ax.plot(lx_list[0], ly_list[0], "bs", markersize=9, zorder=5)

        # Idealer Follower-Pfad (Leader +3m in y) als gestrichelte Linie
        ax.plot(lx_list, [y + 3.0 for y in ly_list],
                "b--", linewidth=1.0, alpha=0.4, label="Ideal-Slot (Leader+3m)")

    if len(ft) > 1:
        fx_list = [p[0] for p in ft]
        fy_list = [p[1] for p in ft]
        ax.plot(fx_list, fy_list, "orange", linewidth=2.0, alpha=0.8,
                label="Follower")
        ax.plot(fx_list[0], fy_list[0], "s", color="orange", markersize=9, zorder=5)
        ax.plot(fx_list[-1], fy_list[-1], "^", color="orange", markersize=9, zorder=5)

    # Ziel
    ax.plot(30.0, 0.0, "g*", markersize=14, zorder=6, label="Ziel (30,0)")
    ax.plot(30.0, 3.0, "g*", markersize=10, zorder=6, alpha=0.6,
            label="Ziel-Slot (30,3)")
    kreis = plt.Circle((30.0, 0.0), 2.0, color="green",
                        fill=False, linestyle="--", alpha=0.5)
    ax.add_patch(kreis)

    ax.set_title(
        f"Trajektorie — Beste Ep. {bestes_idx+1}"
        f" (R={bestes['total_reward']:.0f}, "
        f"FormFehler={bestes['mean_form_err']:.2f}m)"
    )
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    # ── Panel 4: Histogramm der mittleren Formationsfehler ────────────────────
    ax = achsen[1, 1]

    ax.hist(form_means, bins=min(len(form_means), 15),
            color="mediumpurple", edgecolor="black", alpha=0.85)
    ax.axvline(np.mean(form_means), color="red", linestyle="--", linewidth=1.5,
               label=f"Mittelwert: {np.mean(form_means):.2f} m")
    ax.axvline(2.5, color="gray", linestyle=":", linewidth=1.2,
               label="Erfolgsschwelle: 2.5 m")

    ax.set_title("Verteilung: Mittl. Formationsfehler pro Episode")
    ax.set_xlabel("Mittlerer Formationsfehler (m)")
    ax.set_ylabel("Häufigkeit")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # ── Speichern ──────────────────────────────────────────────────────────────
    plt.tight_layout()
    datei = "plots/formation_evaluierung.png"
    plt.savefig(datei, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Plot gespeichert: {datei}")


# ── Einstiegspunkt ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = _parse_args()
    evaluieren(
        model_path = args.model,
        n_episodes = args.episodes,
        stage      = args.stage,
    )
