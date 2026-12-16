import gymnasium as gym
from stable_baselines3 import TD3
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise
import numpy as np

from RL_PID_Wrapper import PIDWrapper


# ===== ENV =====
env = gym.make("Pendulum-v1")
env = PIDWrapper(env)
env = Monitor(env, filename="TD3_DDPG_PID")

# ===== NOISE =====
n_actions = env.action_space.shape[0]
action_noise = NormalActionNoise(
    mean=np.zeros(n_actions),
    sigma=0.5 * np.ones(n_actions)
)

# ===== MODEL =====
model = TD3(
    "MlpPolicy",
    env,
    learning_rate=1e-4,
    buffer_size=200_000,
    batch_size=256,
    gamma=0.99,
    tau=0.005,
    action_noise=action_noise,
    policy_kwargs=dict(net_arch=[128, 128]),
    verbose=1
)

# ===== TRAIN =====
model.learn(total_timesteps=1_000_000)

model.save("TD3_DDPG_PID.zip")

print("TD3 training complete.")