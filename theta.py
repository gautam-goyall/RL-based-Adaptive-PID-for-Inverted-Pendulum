import pandas as pd
import matplotlib.pyplot as plt
import itertools

colors = plt.cm.tab20.colors  # 20 distinct colors
color_cycle = itertools.cycle(colors)

df = pd.read_csv("logs.csv")


plt.figure(figsize=(10, 6))
min = 200
err = 1
error = 1.8 * err
for col in df.columns[1:]:
    #if col in ("DDPG","DDPG_es", "PPO","PPO_es", "Traditional", "IMC", "PPO_es_cb", "DDPG_es_cb"):
    ise = (df[col].values)
    label = col.upper()
    ise = ise**0.5
    sp = -1
    
    if ise[-1] > error:
        sp = -1
    else:
        for i in range (-1, -200, -1):
            if ise[i] > error:
                sp = 201 + i
                break
    if sp < min and sp != -1:
        min = sp
        ss = " (Best: " + label + ")"
    s = "("+ str(sp) + ")"
    plt.plot(
            ise,
            label=label + s,
            color=next(color_cycle),
            linewidth=3
        )
plt.plot([error]*200, label="Threshold" + ss, color='black', linestyle='--', linewidth=2)
plt.xlabel("Steps", fontsize=12)
plt.ylabel("(|θ|)", fontsize=12)
plt.title("Step vs |θ| Comparison (θ₀ = π)\n for error of " + str(err) + "%", fontsize=14)

plt.legend()
plt.grid(True)
#plt.tight_layout()
plt.show()