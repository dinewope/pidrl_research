"""TD3 training for both RL arms. Requires stable-baselines3 (CPU is enough).

    pip install "stable-baselines3[extra]" torch --index-url https://pypi.org/simple

Four agents, and you need all four for the comparison to survive review:

    td3_direct_clean   TD3 -> (v, omega), trained on the clean plant   [draft's arm]
    td3_direct_dr      same, trained with domain randomisation         [fair arm]
    hybrid_clean       TD3 -> PID gains, trained on the clean plant
    hybrid_dr          same, trained with domain randomisation         [headline arm]

Both modes get an identical observation, identical reward, identical network,
and an identical step budget. Any of those three differing is a confound, and it
is the first thing a control reviewer looks for.
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from .controllers import HybridRLPID, PIDGains
from .env import SimConfig

TOTAL_STEPS = 300_000
SEEDS = (0, 1, 2, 3, 4)          # five *training* seeds, not just eval seeds


def make_env(mode: str, dr: bool, nominal_gains, seed: int, conditions):
    from .env import PathFollowEnv
    cfg = SimConfig()
    base = None
    if mode == "gains":
        lat = PIDGains(*nominal_gains[:3])
        head = PIDGains(nominal_gains[3], 0.0, nominal_gains[4])
        base = HybridRLPID(lat, head, cfg.robot.dt, policy=None, v_nom=cfg.v_nom)
    env = PathFollowEnv(cfg, mode=mode, train_conditions=conditions,
                        domain_randomise=dr, base_controller=base)
    env.reset(seed=seed)
    return env


def train(mode="gains", dr=False, seed=0, steps=TOTAL_STEPS,
          nominal_gains=(2.0, 0.02, 0.05, 2.0, 0.02), out_dir="models"):
    from stable_baselines3 import TD3
    from stable_baselines3.common.noise import NormalActionNoise
    from stable_baselines3.common.monitor import Monitor

    conditions = ("clean",) if not dr else ("clean", "impulse_high",
                                            "slip_severe", "latency_250")
    env = Monitor(make_env(mode, dr, nominal_gains, seed, conditions))
    n_act = env.action_space.shape[0]
    model = TD3(
        "MlpPolicy", env, seed=seed, verbose=1,
        learning_rate=3e-4, buffer_size=300_000, batch_size=256, tau=0.005,
        gamma=0.99, train_freq=(1, "step"), gradient_steps=1,
        policy_delay=2, target_policy_noise=0.2, target_noise_clip=0.5,
        action_noise=NormalActionNoise(np.zeros(n_act), 0.1 * np.ones(n_act)),
        policy_kwargs=dict(net_arch=[256, 256]),
    )
    model.learn(total_timesteps=steps, progress_bar=False)
    os.makedirs(out_dir, exist_ok=True)
    tag = f"td3_{mode}{'_dr' if dr else '_clean'}_s{seed}"
    model.save(os.path.join(out_dir, tag))
    print("saved", tag)
    return model


def load_policy(path):
    """Return a callable obs -> action, deterministic, for use in rollout()."""
    from stable_baselines3 import TD3
    model = TD3.load(path, device="cpu")

    def policy(obs):
        a, _ = model.predict(np.asarray(obs, np.float32), deterministic=True)
        return a
    return policy


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gains", "direct"], default="gains")
    ap.add_argument("--dr", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=TOTAL_STEPS)
    a = ap.parse_args()
    train(a.mode, a.dr, a.seed, a.steps)
