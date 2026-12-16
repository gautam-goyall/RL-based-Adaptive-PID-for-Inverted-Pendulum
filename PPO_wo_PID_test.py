from stable_baselines3 import PPO
import numpy as np
#import random
import gymnasium as gym

env = gym.make("Pendulum-v1", render_mode="human")

model = PPO.load("PPO_wo_PID.zip")

obs, _ = env.reset()

theta = np.pi * 1 / 1
theta_dot = 0.0

env.unwrapped.state = np.array([theta, theta_dot])
obs = np.array([np.cos(theta), np.sin(theta), theta_dot]) 
t=0
for _ in range(200):
    action, _ = model.predict(obs)
    
    obs, reward, terminated, truncated, _ = env.step(action)
    t+=reward
    if terminated or truncated:
        break
    
print("Total reward:", t)        