import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from RL_PID_Wrapper import PIDWrapper

# ===== TRAIN ENV =====
train_env = gym.make("Pendulum-v1")
train_env = PIDWrapper(train_env)
train_env = Monitor(train_env, filename="PPO_PID")

# ===== MODEL =====
model = PPO(
    "MlpPolicy",
    train_env,
    learning_rate=1e-4,
    n_steps=2048,
    batch_size=128,
    policy_kwargs=dict(net_arch=[128, 128]),
    verbose=1
)

# ===== TRAIN =====
model.learn(
    total_timesteps=1_000_000
)

model.save("PPO_PID.zip")

print("Training complete.")