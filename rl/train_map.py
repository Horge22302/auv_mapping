"""
train.py — PPO-Trainingsloop für BlueROV2 AUV in Gazebo
=========================================================
Ablauf:
  1. Konfiguration aus config.yaml laden
  2. Modulare BelohnungsFunktion aus reward.py zusammenbauen
  3. AUVEnv mit ROS2/Gazebo-Anbindung erstellen
  4. PPOAgent (SB3) erstellen und trainieren
  5. Finales Modell speichern

Voraussetzung:
  Gazebo + auv_full_stack.launch.py laufen bereits im Hintergrund.

Starten:
  cd /root/ros2_auv_ws/src/auv_mapping/rl
  python3 train.py

TensorBoard anzeigen:
  tensorboard --logdir runs/auv_ppo
"""

from __future__ import annotations
import sys
from pathlib import Path

import yaml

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
    """Lädt alle Hyperparameter aus der YAML-Datei."""
    p = Path(pfad)
    if not p.exists():
        sys.exit(f"Fehler: config.yaml nicht gefunden: {pfad}")
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def belohnungsfunktion_erstellen(reward_cfg: dict) -> BelohnungsFunktion:
    """
    Baut die modulare BelohnungsFunktion aus der Konfiguration zusammen.
    Neue Komponenten: einfach hier hinzufügen — kein weiterer Code nötig.
    """
    komponenten = [
        ZielBelohnung(betrag=reward_cfg["goal_reward"]),
        SchrittStrafe(betrag=reward_cfg["step_penalty"]),
        KollisionsStrafe(betrag=reward_cfg["collision_penalty"]),
        TimeoutStrafe(betrag=reward_cfg["timeout_penalty"]),
    ]
    # Distanz-basiertes Dense-Reward aktivieren (stark empfohlen)
    if reward_cfg.get("use_distance_shaping", True):
        komponenten.append(DistanzReward(skalierung=reward_cfg["distance_scale"]))

    return BelohnungsFunktion(komponenten)


def umgebung_erstellen(
    auv_cfg:             dict,
    belohnungs_funktion: BelohnungsFunktion,
) -> AUVEnv:
    """Erstellt die AUVEnv mit allen Parametern aus der Konfiguration."""
    return AUVEnv(
        goal_x           = auv_cfg["goal_x"],
        goal_y           = auv_cfg["goal_y"],
        goal_z           = auv_cfg["goal_z"],
        goal_tolerance   = auv_cfg["goal_tolerance"],
        start_x          = auv_cfg["start_x"],
        start_y          = auv_cfg["start_y"],
        start_z          = auv_cfg["start_z"],
        randomize_start  = auv_cfg.get("randomize_start", False),
        randomize_goal   = auv_cfg.get("randomize_goal",  False),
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
        belohnungs_funktion = belohnungs_funktion,
    )


# ── Haupttrainingsloop ────────────────────────────────────────────────────────

def trainieren(config_pfad: str = "config_map.yaml") -> None:
    """
    Führt das vollständige PPO-Training durch.

    SB3 verwaltet den inneren Rollout-Loop, Policy-Updates und TensorBoard-Logging.
    Dieser Code konfiguriert nur Umgebung, Reward und Hyperparameter.
    """
    config     = konfiguration_laden(config_pfad)
    auv_cfg    = config["auv"]
    train_cfg  = config["training"]
    reward_cfg = config["reward"]

    print("=" * 62)
    print("  BlueROV2 AUV — PPO Training")
    print("=" * 62)
    print(f"  Ziel:          ({auv_cfg['goal_x']}, {auv_cfg['goal_y']}, {auv_cfg['goal_z']})")
    print(f"  Start:         ({auv_cfg['start_x']}, {auv_cfg['start_y']}, {auv_cfg['start_z']})")
    print(f"  max_steps:     {auv_cfg['max_steps']}")
    print(f"  step_duration: {auv_cfg['step_duration']} s")
    print(f"  Timesteps:     {train_cfg['total_timesteps']:,}")
    print(f"  Lernrate:      {train_cfg['learning_rate']}")
    print(f"  n_steps:       {train_cfg['n_steps']}  batch={train_cfg['batch_size']}")
    print("=" * 62)

    # ── Belohnungsfunktion und Umgebung ────────────────────────────────────────
    belohnungs_funktion = belohnungsfunktion_erstellen(reward_cfg)
    env = umgebung_erstellen(auv_cfg, belohnungs_funktion)

    print(f"\n{belohnungs_funktion}\n")

    # ── Gymnasium-Kompatibilitätsprüfung ──────────────────────────────────────
    # Warnt wenn reset()/step() gegen das Gymnasium-API verstoßen.
    # Hinweis: Blockiert kurz da reset() und mehrere step()-Aufrufe ausgeführt werden.
    PPOAgent.umgebung_pruefen(env)

    # ── PPO-Agent erstellen ────────────────────────────────────────────────────
    agent = PPOAgent(env, config)
    print(f"\nPolicy: {agent.policy_info}")
    print(f"TensorBoard: tensorboard --logdir {train_cfg['tensorboard_dir']}\n")

    # ── Training starten ───────────────────────────────────────────────────────
    # SB3 übernimmt den inneren Loop — Fortschritt erscheint in TensorBoard.
    agent.lernen(
        total_timesteps = train_cfg["total_timesteps"],
        checkpoint_dir  = train_cfg["checkpoint_dir"],
        save_interval   = train_cfg["save_interval"],
        log_interval    = train_cfg.get("log_interval", 10),
    )

    # ── Finales Modell speichern ───────────────────────────────────────────────
    finaler_pfad = Path(train_cfg["checkpoint_dir"]) / "auv_ppo_final"
    agent.speichern(str(finaler_pfad))

    print(f"\n{'=' * 62}")
    print(f"  Training abgeschlossen")
    print(f"{'=' * 62}")
    print(f"  Finales Modell: {finaler_pfad}.zip")
    print(f"  Evaluierung:    python3 evaluate.py")
    print(f"  TensorBoard:    tensorboard --logdir {train_cfg['tensorboard_dir']}")
    print(f"{'=' * 62}")

    env.close()


# ── Einstiegspunkt ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    trainieren()
