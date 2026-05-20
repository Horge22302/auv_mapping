"""
agent.py — PPO-Agent Wrapper (Stable-Baselines3)
=================================================
Kapselt das SB3-PPO-Modell hinter einer einfachen Schnittstelle.
Alle Hyperparameter kommen aus config.yaml (training-Sektion).
"""

from __future__ import annotations

from pathlib import Path
import shutil

import numpy as np

try:
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback, CallbackList
    from stable_baselines3.common.env_checker import check_env
    _SB3_OK = True
except ImportError:
    PPO = None
    BaseCallback = object
    CallbackList = None
    check_env = None
    _SB3_OK = False


class _LogCallback(BaseCallback if _SB3_OK else object):
    """
    Gibt nach jedem abgeschlossenen Rollout eine kompakte Zeile aus.
    """

    def __init__(self, log_interval: int = 10):
        super().__init__(verbose=0)
        self.log_interval = int(log_interval)
        self._rollout = 0

    def _on_rollout_end(self) -> None:
        self._rollout += 1

        if self.log_interval > 0 and self._rollout % self.log_interval != 0:
            return

        ep_rew = self.model.ep_info_buffer
        if not ep_rew:
            return

        mittl_r = np.mean([e["r"] for e in ep_rew])
        mittl_l = np.mean([e["l"] for e in ep_rew])

        print(
            f"  [Rollout {self._rollout:5d}] "
            f"Belohnung={mittl_r:7.1f}  "
            f"Länge={mittl_l:5.0f}  "
            f"Schritte={self.num_timesteps:7d}"
        )

    def _on_step(self) -> bool:
        return True


class RollingCheckpointCallback(BaseCallback if _SB3_OK else object):
    """
    Speichert immer nur zwei Zwischenstände:
      - auv_ppo_latest.zip
      - auv_ppo_backup.zip
    """

    def __init__(
        self,
        save_freq: int,
        save_path: str,
        name_prefix: str = "auv_ppo",
        verbose: int = 1,
    ):
        super().__init__(verbose=verbose)
        self.save_freq = int(save_freq)
        self.save_path = Path(save_path)
        self.name_prefix = name_prefix
        self.save_path.mkdir(parents=True, exist_ok=True)

    def _on_step(self) -> bool:
        if self.save_freq <= 0:
            return True

        if self.n_calls % self.save_freq != 0:
            return True

        latest = self.save_path / f"{self.name_prefix}_latest.zip"
        backup = self.save_path / f"{self.name_prefix}_backup.zip"

        if latest.exists():
            shutil.copy2(latest, backup)

        # SB3 hängt .zip selbst an, wenn man ohne Endung speichert.
        save_base = self.save_path / f"{self.name_prefix}_latest"
        self.model.save(str(save_base))

        if self.verbose:
            print(f"  Rolling-Checkpoint gespeichert: {latest}")

        return True


class PPOAgent:
    """
    Wrapper um Stable-Baselines3 PPO.
    """

    def __init__(self, env, config: dict):
        if not _SB3_OK:
            raise ImportError(
                "stable-baselines3 nicht gefunden.\n"
                "Installiere es im passenden Python-Environment."
            )

        train_cfg = config["training"]
        tb_verz = Path(train_cfg["tensorboard_dir"])
        tb_verz.mkdir(parents=True, exist_ok=True)

        self.model = PPO(
            "MlpPolicy",
            env,
            verbose=0,
            tensorboard_log=str(tb_verz),
            learning_rate=train_cfg["learning_rate"],
            n_steps=train_cfg["n_steps"],
            batch_size=train_cfg["batch_size"],
            n_epochs=train_cfg["n_epochs"],
            gamma=train_cfg["gamma"],
            gae_lambda=train_cfg["gae_lambda"],
            clip_range=train_cfg["clip_range"],
        )

    def lernen(
        self,
        total_timesteps: int,
        checkpoint_dir: str,
        save_interval: int,
        log_interval: int = 10,
    ) -> None:
        ckpt_verz = Path(checkpoint_dir)
        ckpt_verz.mkdir(parents=True, exist_ok=True)

        callbacks = CallbackList(
            [
                RollingCheckpointCallback(
                    save_freq=save_interval,
                    save_path=str(ckpt_verz),
                    name_prefix="auv_ppo",
                    verbose=1,
                ),
                _LogCallback(log_interval=log_interval),
            ]
        )

        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            progress_bar=True,
        )

    def predizieren(
        self,
        obs: np.ndarray,
        deterministic: bool = True,
    ) -> np.ndarray:
        aktion, _ = self.model.predict(obs, deterministic=deterministic)
        return aktion

    def speichern(self, pfad: str) -> None:
        Path(pfad).parent.mkdir(parents=True, exist_ok=True)
        self.model.save(pfad)
        print(f"  Modell gespeichert: {pfad}.zip")

    @classmethod
    def laden(cls, pfad: str, env=None) -> "PPOAgent":
        if not _SB3_OK:
            raise ImportError("stable-baselines3 nicht gefunden.")

        agent = cls.__new__(cls)
        agent.model = PPO.load(pfad, env=env)
        print(f"  Modell geladen: {pfad}")
        return agent

    @property
    def policy_info(self) -> str:
        return str(self.model.policy)

    @staticmethod
    def umgebung_pruefen(env) -> None:
        if not _SB3_OK:
            print("  check_env übersprungen: stable-baselines3 nicht verfügbar")
            return

        print("  Prüfe Gymnasium-Kompatibilität (check_env)...")
        check_env(env, warn=True)
        print("  → Environment-Check bestanden")
