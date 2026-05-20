"""
train_formation_v2.py — PPO Curriculum Training for Multi-AUV Formation V2
===========================================================================
Curriculum stages:
  Stage 1: drop=0 %   latency=50 ms   — perfect comms (easy)
  Stage 2: drop=10 %  latency=300 ms  — realistic modem
  Stage 3: drop=25 %  latency=500 ms  — degraded modem (hard)

Usage:
  python3 train_formation_v2.py --stage 1
  python3 train_formation_v2.py --stage 2 --resume checkpoints_formation_v2/stage1_final.zip

TensorBoard:
  tensorboard --logdir /root/ros2_auv_ws/logs/formation_v2_ppo/
"""

from __future__ import annotations

import argparse
import os
import sys

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback

from environment_formation_v2 import FormationEnvV2


STAGE_CONFIG: dict[int, dict] = {
    1: dict(drop_prob=0.0,  latency_max=0.05,  description="perfect comms (easy)"),
    2: dict(drop_prob=0.10, latency_max=0.30,  description="realistic modem"),
    3: dict(drop_prob=0.25, latency_max=0.50,  description="degraded modem (hard)"),
}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Formation V2 PPO Training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--stage",     type=int, default=1, choices=[1, 2, 3])
    p.add_argument("--resume",    type=str, default=None,
                   help="Path to saved model .zip to continue from")
    p.add_argument("--timesteps", type=int, default=500_000)
    return p.parse_args()


def train(stage: int, resume_path: str | None, total_timesteps: int) -> None:
    cfg = STAGE_CONFIG[stage]

    env = FormationEnvV2(
        goal_x               = 11.27,
        goal_y               =  0.60,
        goal_z               = -90.0,
        lateral_offset_y     =  3.0,
        max_steps            = 100,
        step_duration        =  0.2,
        acoustic_drop_prob   = cfg["drop_prob"],
        acoustic_latency_max = cfg["latency_max"],
    )

    print("=" * 58)
    print("  === Formation V2 PPO Training ===")
    print(f"  Stage {stage}: {cfg['description']}")
    print(f"  drop={cfg['drop_prob']*100:.0f}%  "
          f"latency_max={cfg['latency_max']*1000:.0f}ms")
    print(f"  obs={env.observation_space.shape}  "
          f"action={env.action_space.shape}")
    print(f"  Timesteps: {total_timesteps:,}")
    print("=" * 58)

    os.makedirs("checkpoints_formation_v2", exist_ok=True)
    os.makedirs("/root/ros2_auv_ws/logs/formation_v2_ppo", exist_ok=True)

    if resume_path is not None:
        if not os.path.exists(resume_path):
            alt = resume_path + ".zip"
            if os.path.exists(alt):
                resume_path = alt
            else:
                sys.exit(f"Error: model not found: {resume_path}")
        print(f"\nLoading model: {resume_path}")
        model = PPO.load(resume_path, env=env)
        model.learning_rate = 3e-4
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
            policy_kwargs   = dict(net_arch=[256, 256]),
            tensorboard_log = "/root/ros2_auv_ws/logs/formation_v2_ppo/",
            verbose         = 1,
        )

    checkpoint = CheckpointCallback(
        save_freq   = 10_000,
        save_path   = "checkpoints_formation_v2/",
        name_prefix = f"formation_v2_stage{stage}",
        verbose     = 1,
    )

    model.learn(
        total_timesteps = total_timesteps,
        callback        = checkpoint,
        progress_bar    = True,
    )

    final_path = f"checkpoints_formation_v2/stage{stage}_final"
    model.save(final_path)

    print(f"\n{'=' * 58}")
    print(f"  Stage {stage} done — saved: {final_path}.zip")
    if stage < 3:
        ns = stage + 1
        print(f"\n  Next stage {ns}:")
        print(f"    python3 train_formation_v2.py --stage {ns} "
              f"--resume {final_path}.zip")
    print(f"{'=' * 58}")

    env.close()


if __name__ == "__main__":
    args = _parse_args()
    train(args.stage, args.resume, args.timesteps)
