import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("TD3_DDPG_es_PID.monitor.csv", skiprows=1)
rewards = []
rewards.append(data["r"])

smoothed = rewards[0].rolling(window=50).mean()
n = [i*200 for i in range(len(smoothed))]


plt.figure(figsize=(8,5))
plt.plot(n, smoothed)

plt.xlabel("Episode")
plt.ylabel("Smoothed Reward")
plt.title("Training Performance of TD3/DDPG-Early Stopping based PID Controller")
#plt.tight_layout()

plt.show()