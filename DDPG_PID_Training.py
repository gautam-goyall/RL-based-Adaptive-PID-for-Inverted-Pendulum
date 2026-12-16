import gymnasium as gym
from stable_baselines3 import DDPG
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise
import numpy as np

from RL_PID_Wrapper import PIDWrapper

# ===== TRAIN ENV =====
train_env = gym.make("Pendulum-v1")
train_env = PIDWrapper(train_env)
train_env = Monitor(train_env, filename="DDPG_PID")

# ===== ACTION NOISE =====
n_actions = train_env.action_space.shape[0]
action_noise = NormalActionNoise(
    mean=np.zeros(n_actions),
    sigma=0.5 * np.ones(n_actions)
)

# ===== MODEL =====
model = DDPG(
    "MlpPolicy",
    train_env,
    learning_rate=1e-4,
    buffer_size=200_000,
    learning_starts=5_000,
    batch_size=256,
    tau=0.005,
    gamma=0.99,
    action_noise=action_noise,
    policy_kwargs=dict(net_arch=[128, 128]),
    verbose=1
)

# ===== TRAIN =====
model.learn(
    total_timesteps=1_000_000
)

model.save("DDPG_PID.zip")

print("Training complete.")