import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import itertools

colors = plt.cm.tab20.colors  # 20 distinct colors
color_cycle = itertools.cycle(colors)

df = pd.read_csv("logs.csv")


plt.figure(figsize=(10, 6))

for col in df.columns[1:]:
    #if col in ("DDPG","DDPG_es", "PPO","PPO_es", "Traditional", "IMC", "PPO_es_cb", "DDPG_es_cb"):
    ise = (df[col].values)*np.pi**2/180**2
    label = col.upper()
    for i in range (1, 200):
        ise[i] += ise[i-1]
    final = f"{(ise[-1]/1e2):.2f}"
    s = " ("+ final + "x 10^6)"
    if col == "TD3_DDPG_es_cb":
        s = s+ " (Best)"
    plt.plot(
            ise,
            label=label + s,
            color=next(color_cycle),
            linewidth=3
        )

plt.xlabel("Steps", fontsize=12)
plt.ylabel("Cumulative ISE (|θ²|)", fontsize=12)
plt.title("Step vs ISE Comparison (θ₀ = π)", fontsize=14)

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.yscale("log")
plt.show()