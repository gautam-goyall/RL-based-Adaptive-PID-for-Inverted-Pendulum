import gymnasium as gym
from stable_baselines3 import A2C
from stable_baselines3.common.monitor import Monitor

from RL_PID_Wrapper import PIDWrapper


# ===== TRAIN ENV =====
train_env = gym.make("Pendulum-v1")
train_env = PIDWrapper(train_env)
train_env = Monitor(train_env, filename="A2C_PID")


# ===== MODEL =====
model = A2C(
    "MlpPolicy",
    train_env,
    learning_rate=1e-4,
    n_steps=5,                     # small rollout (A2C style)
    gamma=0.99,
    gae_lambda=1.0,
    ent_coef=0.01,                 # encourages exploration
    vf_coef=0.5,
    policy_kwargs=dict(net_arch=[128, 128]),
    verbose=1
)


# ===== TRAIN =====
model.learn(total_timesteps=1_000_000)

# ===== SAVE =====
model.save("A2C_PID.zip")

print("A2C training complete.")