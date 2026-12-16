import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("theta_vs_step.csv", skiprows=1)

for col in data.columns[:1]:
    rewards = data[col].values
    
plt.figure(figsize=(8,5))
plt.plot(rewards)

plt.xlabel("Steps")
plt.ylabel("Theta (degrees)")
plt.title("Step Response of TD3/DDPG-Early Stopping-EvalCallback based PID Controller")
#plt.tight_layout()

plt.show()