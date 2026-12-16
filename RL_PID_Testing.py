import numpy as np
import gymnasium as gym
from stable_baselines3 import DDPG, PPO, A2C,TD3
from RL_PID_Wrapper import PIDWrapper
import pandas as pd

env = gym.make("Pendulum-v1", render_mode='human')
env = PIDWrapper(env)

file = "TD3_DDPG_es_cb"

model = TD3.load(file + "_PID.zip")

obs, _ = env.reset()

theta = np.pi * 1 / 1
theta_dot = 0.0

env.unwrapped.state = np.array([theta, theta_dot])
obs = np.array([np.cos(theta), np.sin(theta), theta_dot])   

i=0
t=0
ise=[]
for _ in range(200):
    i+=1
    action, _ = model.predict(obs)

    obs, reward, done, trunc, _ = env.step(action)
    t+=reward
    ise.append(np.degrees(np.arctan2(obs[1], obs[0])))
    env.render()
    if done or trunc:
        break
    #Kp, Ki, Kd = action
    #print("step =", i, f",Kp={Kp:.2f}, Ki={Ki:.2f}, Kd={Kd:.2f}, reward={reward:.2f}, theta={np.degrees(np.arctan2(obs[1], obs[0])):.2f}")
#df = pd.read_csv('theta_vs_step.csv')
#df["A2C"] = ise
#df.insert(0, file, ise)
#df.to_csv('theta_vs_step.csv', index=False)
#print(ise)
print("Total reward:", t)

env.close()