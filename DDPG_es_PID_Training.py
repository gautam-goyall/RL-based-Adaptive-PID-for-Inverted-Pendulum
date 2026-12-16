import gymnasium as gym
from stable_baselines3 import DDPG
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.callbacks import BaseCallback
import numpy as np

from RL_PID_Wrapper import PIDWrapper

# ===== EARLY STOPPING CALLBACK =====
class EarlyStoppingCallback(BaseCallback):
    """
    Stops training if mean reward hasn't improved by `min_delta`
    for `patience` evaluations in a row.
    """
    def __init__(self, eval_env, eval_freq=10_000, patience=5, min_delta=5.0, verbose=1):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.patience = patience
        self.min_delta = min_delta

        self.best_mean_reward = -np.inf
        self.no_improve_count = 0

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq != 0:
            return True  # continue training

        # Run 5 eval episodes
        rewards = []
        for _ in range(5):
            obs, _ = self.eval_env.reset()
            done = False
            ep_reward = 0.0
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = self.eval_env.step(action)
                ep_reward += reward
                done = terminated or truncated
            rewards.append(ep_reward)

        mean_reward = np.mean(rewards)

        if self.verbose:
            print(f"[EarlyStopping] Step {self.num_timesteps} | "
                  f"Mean Reward: {mean_reward:.2f} | "
                  f"Best: {self.best_mean_reward:.2f} | "
                  f"No-improve count: {self.no_improve_count}/{self.patience}")

        if mean_reward > self.best_mean_reward + self.min_delta:
            self.best_mean_reward = mean_reward
            self.no_improve_count = 0
            self.model.save("DDPG_es_cb_PID.zip")
            if self.verbose:
                print(f"  --> New best! Model saved.")
        else:
            self.no_improve_count += 1
            if self.no_improve_count >= self.patience:
                print(f"[EarlyStopping] No improvement for {self.patience} evals. Stopping.")
                return False  # stops training

        return True  # continue training


# ===== TRAIN ENV =====
train_env = gym.make("Pendulum-v1")
train_env = PIDWrapper(train_env)
train_env = Monitor(train_env, filename="DDPG_es_PID")

# ===== EVAL ENV (separate, no Monitor) =====
eval_env = gym.make("Pendulum-v1")
eval_env = PIDWrapper(eval_env)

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

# ===== CALLBACK =====
early_stopping = EarlyStoppingCallback(
    eval_env=eval_env,
    eval_freq=10_000,   # evaluate every 10k steps
    patience=5,         # stop after 5 evals with no improvement
    min_delta=5.0,      # must improve by at least 5 reward units to count
    verbose=1
)

# ===== TRAIN =====
model.learn(
    total_timesteps=1_000_000,
    callback=early_stopping
)
model.save("DDPG_es_PID.zip")

print("Training complete.")
print(f"Best mean reward achieved: {early_stopping.best_mean_reward:.2f}")