"""
evaluate.py — Evaluation & Visualisierung des trainierten PPO-Agenten
=======================================================================
Lädt das trainierte Modell und führt N Evaluierungsepisoden aus.
Erzeugt vier Plots:
  1. Belohnung pro Episode (Balken, farblich nach Erfolg/Kollision/Timeout)
  2. Schrittanzahl pro Episode
  3. XY-Trajektorie der besten Episode mit Toleranzkreis
  4. Sonar-Mindestdistanz der besten Episode mit Kollisionsgrenze

Starten:
  cd /root/ros2_auv_ws/src/auv_mapping/rl
  python3 evaluate.py
"""

from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import yaml

import matplotlib
matplotlib.use("Agg")   # kein Display erforderlich — speichert direkt als Datei
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from environment_map import AUVEnv
from reward import (
    BelohnungsFunktion,
    ZielBelohnung,
    SchrittStrafe,
    KollisionsStrafe,
    DistanzReward,
    TimeoutStrafe,
)
from agent import PPOAgent


# ── Hilfsfunktionen ───────────────────────────────────────────────────────────

def konfiguration_laden(pfad: str = "config_map.yaml") -> dict:
    p = Path(pfad)
    if not p.exists():
        sys.exit(f"Fehler: config.yaml nicht gefunden: {pfad}")
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def belohnungsfunktion_erstellen(reward_cfg: dict) -> BelohnungsFunktion:
    """Identisch zu train.py — für Umgebungserstellung benötigt."""
    komponenten = [
        ZielBelohnung(betrag=reward_cfg["goal_reward"]),
        SchrittStrafe(betrag=reward_cfg["step_penalty"]),
        KollisionsStrafe(betrag=reward_cfg["collision_penalty"]),
        TimeoutStrafe(betrag=reward_cfg["timeout_penalty"]),
    ]
    if reward_cfg.get("use_distance_shaping", True):
        komponenten.append(DistanzReward(skalierung=reward_cfg["distance_scale"]))
    return BelohnungsFunktion(komponenten)


def umgebung_erstellen(auv_cfg: dict, bf: BelohnungsFunktion) -> AUVEnv:
    return AUVEnv(
        goal_x           = auv_cfg["goal_x"],
        goal_y           = auv_cfg["goal_y"],
        goal_z           = auv_cfg["goal_z"],
        goal_tolerance   = auv_cfg["goal_tolerance"],
        start_x          = auv_cfg["start_x"],
        start_y          = auv_cfg["start_y"],
        start_z          = auv_cfg["start_z"],
        max_steps        = auv_cfg["max_steps"],
        step_duration    = auv_cfg["step_duration"],
        sonar_max_range  = auv_cfg["sonar_max_range"],
        max_dist         = auv_cfg["max_dist"],
        max_surge        = auv_cfg["max_surge"],
        max_yaw          = auv_cfg["max_yaw"],
        max_heave        = auv_cfg["max_heave"],
        collision_dist   = auv_cfg["collision_dist"],
        gz_world         = auv_cfg.get("gz_world", "oceans_waves"),
        gz_model         = auv_cfg.get("gz_model", "bluerov2_heavy"),
        use_set_pose     = auv_cfg.get("use_set_pose", True),
        belohnungs_funktion = bf,
    )


# ── Episode ausführen ─────────────────────────────────────────────────────────

def episode_ausfuehren(env: AUVEnv, agent: PPOAgent) -> dict:
    """
    Führt eine Episode mit deterministischer Policy aus (kein Exploration-Rauschen).
    Sammelt Trajektorie (x,y) und Sonar-Mindistanz pro Schritt.
    """
    obs, _ = env.reset()

    gesamt_reward  = 0.0
    schritte       = 0
    traj_x         = [env._node.x]
    traj_y         = [env._node.y]
    min_sonar_hist = []
    erfolg         = False
    kollision      = False

    while True:
        # deterministic=True → keine Exploration — bestes Verhalten
        aktion = agent.predizieren(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(aktion)

        gesamt_reward += reward
        schritte      += 1
        traj_x.append(info["x"])
        traj_y.append(info["y"])

        # Sonar-Mindestdistanz in diesem Schritt aufzeichnen
        if env._node.have_sonar and env._node.sonar_ranges:
            gueltige = [r for r in env._node.sonar_ranges
                        if r > 0 and not (r != r) and r != float("inf")]
            if gueltige:
                min_sonar_hist.append(min(gueltige))

        if terminated or truncated:
            erfolg    = info.get("ziel_erreicht", False)
            kollision = info.get("kollision", False)
            break

    return {
        "belohnung":  gesamt_reward,
        "schritte":   schritte,
        "erfolg":     erfolg,
        "kollision":  kollision,
        "dist_final": info.get("dist_xy", float("inf")),
        "traj_x":     traj_x,
        "traj_y":     traj_y,
        "min_sonar":  min_sonar_hist,
    }


# ── Hauptevaluierung ──────────────────────────────────────────────────────────

def evaluieren(config_pfad: str = "config_map.yaml") -> None:
    """Lädt Modell, führt N Episoden aus, berechnet Statistiken, erzeugt Plots."""
    config     = konfiguration_laden(config_pfad)
    auv_cfg    = config["auv"]
    reward_cfg = config["reward"]
    eval_cfg   = config["evaluation"]

    # ── Modell laden ──────────────────────────────────────────────────────────
    modell_pfad = Path(eval_cfg.get("model_path", "checkpoints/auv_ppo_final.zip"))
    if not modell_pfad.exists():
        sys.exit(
            f"Fehler: Modell nicht gefunden: {modell_pfad}\n"
            "  Bitte zuerst: python3 train.py"
        )

    # ── Umgebung ──────────────────────────────────────────────────────────────
    bf  = belohnungsfunktion_erstellen(reward_cfg)
    env = umgebung_erstellen(auv_cfg, bf)

    agent = PPOAgent.laden(str(modell_pfad), env)
    print(f"\n[Evaluierung] Starte {eval_cfg['episodes']} Episoden...\n")

    # ── Episoden ausführen ────────────────────────────────────────────────────
    ergebnisse = []
    for ep in range(eval_cfg["episodes"]):
        erg = episode_ausfuehren(env, agent)
        ergebnisse.append(erg)
        status = "✓" if erg["erfolg"] else ("✗K" if erg["kollision"] else "✗T")
        print(f"  Ep {ep+1:3d}/{eval_cfg['episodes']}  {status}  "
              f"Reward={erg['belohnung']:7.1f}  "
              f"Schritte={erg['schritte']:4d}  "
              f"distFinal={erg['dist_final']:.1f}m")

    env.close()

    # ── Statistiken ───────────────────────────────────────────────────────────
    belohnungen  = [e["belohnung"]  for e in ergebnisse]
    schritte     = [e["schritte"]   for e in ergebnisse]
    erfolge      = [e["erfolg"]     for e in ergebnisse]
    kollisionen  = [e["kollision"]  for e in ergebnisse]
    dist_finals  = [e["dist_final"] for e in ergebnisse]

    print(f"\n{'=' * 55}")
    print(f"  Evaluierungsergebnisse ({eval_cfg['episodes']} Episoden)")
    print(f"{'=' * 55}")
    print(f"  Erfolgsrate:               {np.mean(erfolge)*100:.1f}%")
    print(f"  Kollisionsrate:            {np.mean(kollisionen)*100:.1f}%")
    print(f"  Mittlere Belohnung:        {np.mean(belohnungen):.2f}")
    print(f"  Beste / Schlechteste:      {max(belohnungen):.1f} / {min(belohnungen):.1f}")
    print(f"  Mittlere Schrittanzahl:    {np.mean(schritte):.1f}")
    print(f"  Mittlere finale Distanz:   {np.mean(dist_finals):.2f} m")
    print(f"{'=' * 55}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    if eval_cfg.get("plot_results", True):
        _plots_erzeugen(
            ergebnisse  = ergebnisse,
            belohnungen = belohnungen,
            schritte    = schritte,
            erfolge     = erfolge,
            kollisionen = kollisionen,
            auv_cfg     = auv_cfg,
            speicher    = eval_cfg.get("plot_dir", "plots"),
        )


# ── Plot-Erzeugung ────────────────────────────────────────────────────────────

def _plots_erzeugen(
    ergebnisse, belohnungen, schritte, erfolge, kollisionen,
    auv_cfg, speicher,
) -> None:
    """Erzeugt und speichert vier Auswertungsplots als PNG."""
    speicher_pfad = Path(speicher)
    speicher_pfad.mkdir(parents=True, exist_ok=True)

    fig, achsen = plt.subplots(2, 2, figsize=(13, 10))
    fig.suptitle("BlueROV2 AUV — PPO Evaluierungsergebnisse",
                 fontsize=14, fontweight="bold")

    # ── Plot 1: Belohnung pro Episode ─────────────────────────────────────────
    ax = achsen[0, 0]
    # Farbe je nach Episodenergebnis
    farben = [
        "steelblue" if e["erfolg"] else
        ("firebrick" if e["kollision"] else "darkorange")
        for e in ergebnisse
    ]
    ax.bar(range(len(belohnungen)), belohnungen, color=farben, alpha=0.85)
    ax.axhline(np.mean(belohnungen), color="black", linestyle="--", linewidth=1.5,
               label=f"Mittelwert: {np.mean(belohnungen):.1f}")
    ax.axhline(0, color="gray", linewidth=0.5)
    # Farbige Legende
    leg = [
        mpatches.Patch(color="steelblue",  label="Ziel erreicht"),
        mpatches.Patch(color="firebrick",  label="Kollision"),
        mpatches.Patch(color="darkorange", label="Timeout"),
    ]
    ax.legend(handles=leg + [ax.lines[0]])
    ax.set_title("Belohnung pro Episode")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Gesamtbelohnung")

    # ── Plot 2: Schrittanzahl pro Episode ──────────────────────────────────────
    ax = achsen[0, 1]
    ax.plot(schritte, "o-", markersize=3, alpha=0.7, color="darkorange", linewidth=1)
    ax.axhline(np.mean(schritte), color="red", linestyle="--",
               label=f"Mittelwert: {np.mean(schritte):.0f}")
    ax.axhline(auv_cfg["max_steps"], color="gray", linestyle=":",
               label=f"max_steps={auv_cfg['max_steps']}")
    ax.set_title("Schrittanzahl pro Episode")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Anzahl Schritte")
    ax.legend()

    # ── Plot 3: XY-Trajektorie der besten Episode ──────────────────────────────
    ax = achsen[1, 0]
    bestes_idx = int(np.argmax(belohnungen))
    bestes     = ergebnisse[bestes_idx]
    traj_x     = bestes["traj_x"]
    traj_y     = bestes["traj_y"]

    # Farbverlauf entlang der Trajektorie (hell = Start, dunkel = Ende)
    n = len(traj_x)
    if n > 1:
        for i in range(n - 1):
            alpha = 0.25 + 0.75 * (i / n)
            ax.plot(traj_x[i:i+2], traj_y[i:i+2], "-", color="royalblue",
                    alpha=alpha, linewidth=2.0)

    ax.plot(traj_x[0],  traj_y[0],  "gs", markersize=10, label="Start",      zorder=5)
    ax.plot(traj_x[-1], traj_y[-1], "r^", markersize=10, label="AUV-Endpos.", zorder=5)
    ax.plot(auv_cfg["goal_x"], auv_cfg["goal_y"], "g*",
            markersize=14, label="Ziel", zorder=5)

    # Toleranzkreis um das Ziel
    kreis = plt.Circle(
        (auv_cfg["goal_x"], auv_cfg["goal_y"]),
        auv_cfg["goal_tolerance"],
        color="green", fill=False, linestyle="--", alpha=0.6,
    )
    ax.add_patch(kreis)

    status_str = "✓ Ziel" if bestes["erfolg"] else ("✗ Kollision" if bestes["kollision"] else "✗ Timeout")
    ax.set_title(
        f"Beste Trajektorie (Ep {bestes_idx+1} | "
        f"R={bestes['belohnung']:.1f} | {status_str})"
    )
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    # ── Plot 4: Sonar-Mindistanz der besten Episode ───────────────────────────
    ax = achsen[1, 1]
    min_sonar = bestes.get("min_sonar", [])

    if min_sonar:
        x_vals = range(len(min_sonar))
        ax.plot(x_vals, min_sonar, "-", color="mediumpurple", linewidth=1.5,
                alpha=0.9, label="Min. Sonar-Distanz")
        ax.axhline(auv_cfg["collision_dist"], color="red", linestyle="--", linewidth=1.5,
                   label=f"Kollisionsgrenze: {auv_cfg['collision_dist']} m")
        # Kollisionszone rot hinterlegen
        ax.fill_between(
            x_vals, min_sonar, auv_cfg["collision_dist"],
            where=[v < auv_cfg["collision_dist"] for v in min_sonar],
            color="red", alpha=0.25, label="Kollisionszone",
        )
        ax.set_ylim(bottom=0)
        ax.legend()
    else:
        ax.text(0.5, 0.5, "Keine Sonar-Daten verfügbar",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=12, color="gray")

    ax.set_title("Sonar-Mindestdistanz (beste Episode)")
    ax.set_xlabel("Schritt")
    ax.set_ylabel("Distanz (m)")

    # ── Speichern ──────────────────────────────────────────────────────────────
    plt.tight_layout()
    datei = speicher_pfad / "auv_evaluierung.png"
    plt.savefig(datei, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Plot gespeichert: {datei}")


# ── Einstiegspunkt ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    evaluieren()
