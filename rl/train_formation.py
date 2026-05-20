"""
train_formation.py — PPO Curriculum-Training für Multi-AUV Formation
=====================================================================
Drei Curriculum-Stufen für schrittweise Schwierigkeitssteigerung:

  Stage 1:  drop=0 %   latency=50 ms    — kein akustisches Rauschen (einfach)
  Stage 2:  drop=10 %  latency=500 ms   — realistisches Modem
  Stage 3:  drop=30 %  latency=500 ms   — degradiertes Modem (hart)

Verwendung:
  python3 train_formation.py --stage 1
  python3 train_formation.py --stage 2 --resume checkpoints_formation/formation_ppo_stage1_final.zip

TensorBoard:
  tensorboard --logdir /root/ros2_auv_ws/logs/formation_ppo/
"""

from __future__ import annotations

import argparse
import os
import sys

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_checker import check_env   # noqa: F401 — für manuelle Prüfung

from environment_formation import FormationEnv


# ── Curriculum-Konfiguration ──────────────────────────────────────────────────

STAGE_CONFIG: dict[int, dict] = {
    1: dict(
        acoustic_drop_prob   = 0.0,
        acoustic_latency_max = 0.05,
        description          = "kein Rauschen (einfach)",
    ),
    2: dict(
        acoustic_drop_prob   = 0.10,
        acoustic_latency_max = 0.50,
        description          = "realistisches Modem",
    ),
    3: dict(
        acoustic_drop_prob   = 0.30,
        acoustic_latency_max = 0.50,
        description          = "degradiertes Modem (hart)",
    ),
}


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Formation PPO Training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--stage", type=int, default=1, choices=[1, 2, 3],
        help="Curriculum-Stufe (1=einfach, 2=realistisch, 3=hart)",
    )
    p.add_argument(
        "--resume", type=str, default=None,
        help="Pfad zu einem gespeicherten Modell (.zip) zum Weitermachen",
    )
    p.add_argument(
        "--timesteps", type=int, default=300_000,
        help="Gesamtanzahl Trainingsschritte",
    )
    return p.parse_args()


# ── Trainingsloop ─────────────────────────────────────────────────────────────

def trainieren(
    stage:           int,
    resume_path:     str | None,
    total_timesteps: int,
) -> None:
    """Führt das PPO-Training für eine Curriculum-Stufe durch."""

    cfg = STAGE_CONFIG[stage]

    # ── Umgebung erstellen ─────────────────────────────────────────────────────
    env = FormationEnv(
        goal_x               = 36.50,
        goal_y               =  3.0,
        goal_z               = -90.0,
        lateral_offset_y     =  3.0,
        max_steps            = 400,
        step_duration        =  0.5,
        acoustic_drop_prob   = cfg["acoustic_drop_prob"],
        acoustic_latency_max = cfg["acoustic_latency_max"],
    )

    # ── Konsolen-Header ────────────────────────────────────────────────────────
    print("=" * 58)
    print("  === Formation PPO Training ===")
    print(f"  Stage: {stage}  — {cfg['description']}")
    print(f"  drop_prob: {cfg['acoustic_drop_prob']:.0%}  "
          f"latency_max: {cfg['acoustic_latency_max']:.2f}s")
    print(f"  Observation: {env.observation_space.shape}"
          f"  Action: {env.action_space.shape}")
    print(f"  Timesteps: {total_timesteps:,}")
    print(f"  Checkpoints: checkpoints_formation/")
    print(f"  TensorBoard:  tensorboard --logdir /root/ros2_auv_ws/logs/formation_ppo/")
    print("=" * 58)

    # ── Verzeichnisse anlegen ──────────────────────────────────────────────────
    os.makedirs("checkpoints_formation", exist_ok=True)
    os.makedirs("/root/ros2_auv_ws/logs/formation_ppo", exist_ok=True)

    # ── Modell erstellen oder laden ────────────────────────────────────────────
    if resume_path is not None:
        if not os.path.exists(resume_path):
            # SB3 hängt .zip automatisch an — nochmal versuchen
            if os.path.exists(resume_path + ".zip"):
                resume_path = resume_path + ".zip"
            else:
                sys.exit(f"Fehler: Modell nicht gefunden: {resume_path}")
        print(f"\nLade Modell: {resume_path}")
        model = PPO.load(resume_path, env=env)
        # Lernrate nach dem Laden zurücksetzen (für Curriculum-Feintuning)
        model.learning_rate = 3e-4
        print("Modell geladen — Training wird fortgesetzt.\n")
    else:
        model = PPO(
            "MlpPolicy",
            env,
            device          = "cpu",
            learning_rate   = 3e-4,
            n_steps         = 2048,
            batch_size      = 64,
            n_epochs        = 10,
            gamma           = 0.99,
            gae_lambda      = 0.95,
            clip_range      = 0.2,
            policy_kwargs   = dict(net_arch=[128, 128]),
            tensorboard_log = "/root/ros2_auv_ws/logs/formation_ppo/",
            verbose         = 1,
        )

    print(f"Policy-Architektur: {model.policy}\n")

    # ── Checkpoint-Callback ────────────────────────────────────────────────────
    checkpoint = CheckpointCallback(
        save_freq   = 10_000,
        save_path   = "checkpoints_formation/",
        name_prefix = f"formation_ppo_stage{stage}",
        verbose     = 1,
    )

    # ── Training ───────────────────────────────────────────────────────────────
    model.learn(
        total_timesteps = total_timesteps,
        callback        = checkpoint,
        progress_bar    = True,
    )

    # ── Finales Modell speichern ───────────────────────────────────────────────
    final_path = f"checkpoints_formation/formation_ppo_stage{stage}_final"
    model.save(final_path)

    print(f"\n{'=' * 58}")
    print(f"  Training Stage {stage} abgeschlossen")
    print(f"  Finales Modell: {final_path}.zip")
    if stage < 3:
        next_stage = stage + 1
        print(f"\n  Weiter mit Stage {next_stage}:")
        print(f"    python3 train_formation.py --stage {next_stage} "
              f"--resume {final_path}.zip")
    print(f"{'=' * 58}")

    env.close()


# ── Einstiegspunkt ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = _parse_args()
    trainieren(
        stage           = args.stage,
        resume_path     = args.resume,
        total_timesteps = args.timesteps,
    )
