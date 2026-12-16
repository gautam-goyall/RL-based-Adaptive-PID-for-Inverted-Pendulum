import gymnasium as gym
import numpy as np

from stable_baselines3 import TD3
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.callbacks import BaseCallback

from RL_PID_Wrapper import PIDWrapper


# ===== EARLY STOPPING CALLBACK =====
class EarlyStoppingCallback(BaseCallback):
    def __init__(self, eval_env, eval_freq=10_000, patience=8, min_delta=5.0, verbose=1):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.patience = patience
        self.min_delta = min_delta

        self.best_mean_reward = -np.inf
        self.no_improve_count = 0

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq != 0:
            return True

        rewards = []

        for _ in range(5):  # eval episodes
            obs, _ = self.eval_env.reset()

            # same initial condition
            theta0 = np.pi
            self.eval_env.unwrapped.state = np.array([theta0, 0.0])
            obs = np.array([np.cos(theta0), np.sin(theta0), 0.0])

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
            print(f"[ES] Step {self.num_timesteps} | Mean: {mean_reward:.2f} | "
                  f"Best: {self.best_mean_reward:.2f} | "
                  f"NoImprove: {self.no_improve_count}/{self.patience}")

        if mean_reward > self.best_mean_reward + self.min_delta:
            self.best_mean_reward = mean_reward
            self.no_improve_count = 0

            self.model.save("TD3_DDPG_es_cb_PID.zip")
            print("  --> New best model saved")

        else:
            self.no_improve_count += 1

            if self.no_improve_count >= self.patience:
                print("Early stopping triggered")
                return False

        return True


# ===== TRAIN ENV =====
train_env = gym.make("Pendulum-v1")
train_env = PIDWrapper(train_env)
train_env = Monitor(train_env, filename="TD3_DDPG_es_PID")


# ===== EVAL ENV =====
eval_env = gym.make("Pendulum-v1")
eval_env = PIDWrapper(eval_env)


# ===== ACTION NOISE =====
n_actions = train_env.action_space.shape[0]

action_noise = NormalActionNoise(
    mean=np.zeros(n_actions),
    sigma=0.5 * np.ones(n_actions)
)


# ===== MODEL =====
model = TD3(
    "MlpPolicy",
    train_env,
    learning_rate=1e-4,
    buffer_size=200_000,
    batch_size=256,
    gamma=0.99,
    tau=0.005,
    action_noise=action_noise,
    policy_kwargs=dict(net_arch=[128, 128]),
    verbose=1
)


# ===== CALLBACK =====
early_stopping = EarlyStoppingCallback(
    eval_env=eval_env,
    eval_freq=10_000,
    patience=8,
    min_delta=5.0,
    verbose=1
)


# ===== TRAIN =====
model.learn(
    total_timesteps=1_000_000,
    callback=early_stopping
)

# ===== SAVE FINAL MODEL =====
model.save("TD3_DDPG_es_PID.zip")
print("Training complete.")
print("Best model saved as: TD3_DDPG_es_PID.zip")