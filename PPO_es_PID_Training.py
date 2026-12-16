import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnNoModelImprovement

from RL_PID_Wrapper import PIDWrapper


# ===== TRAIN ENV =====
train_env = gym.make("Pendulum-v1")
train_env = PIDWrapper(train_env)
train_env = Monitor(train_env, filename="PPO_es_PID")


# ===== EVAL ENV (separate, IMPORTANT) =====
eval_env = gym.make("Pendulum-v1")
eval_env = PIDWrapper(eval_env)


# ===== EARLY STOPPING =====
stop_callback = StopTrainingOnNoModelImprovement(
    max_no_improvement_evals=5,   # stop if no improvement for 5 evals
    min_evals=10,                # wait at least 10 evals
    verbose=1
)

eval_callback = EvalCallback(
    eval_env,
    best_model_save_path="./logs/",   # saves best model here
    log_path="./logs/",
    eval_freq=10000,                 # evaluate every 10k steps
    deterministic=True,
    callback_after_eval=stop_callback
)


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
    total_timesteps=1_000_000,   # large → early stopping will cut it
    callback=eval_callback
)


# ===== SAVE FINAL MODEL =====
model.save("PPO_es_PID.zip")
print("Training complete.")
print("Best model saved at: logs/best_model.zip")