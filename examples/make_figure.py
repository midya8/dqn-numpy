import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

main = np.load("assets/returns.npy")
abl = np.load("assets/ablation_returns.npy")

def smooth(x, w=20):
    return np.convolve(x, np.ones(w) / w, mode="valid")

fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
ax.plot(smooth(main), label="double DQN, target network", color="#1a6faf")
ax.plot(smooth(abl), label="same recipe, no target network", color="#c0392b")
ax.axhline(475, color="gray", lw=1, ls="--")
ax.text(len(main) * 0.02, 482, "solve threshold (mean100 = 475)", fontsize=8, color="gray")
ax.set_xlabel("episode")
ax.set_ylabel("return (20-episode moving average)")
ax.set_ylim(0, 520)
ax.legend(loc="upper left", fontsize=9)
fig.tight_layout()
fig.savefig("assets/learning_curve.png")
