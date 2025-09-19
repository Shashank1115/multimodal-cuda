# src/plot_bench.py
import pandas as pd
import matplotlib.pyplot as plt
import os
df = pd.read_csv("results/end2end_bench.csv")
# compute per-query times
df["encode_ms_per_q"] = df["encode_s"] * 1000 / df["q"]
df["search_ms_per_q"] = df["search_s"] * 1000 / df["q"]
df["end2end_ms_per_q"] = df["end2end_s"] * 1000 / df["q"]

plt.figure(figsize=(6,4))
plt.boxplot([df["encode_ms_per_q"], df["search_ms_per_q"], df["end2end_ms_per_q"]], labels=["encode(ms/q)","search(ms/q)","end2end(ms/q)"])
plt.title("End2End Latency per Query (ms)")
plt.ylabel("ms")
os.makedirs("results", exist_ok=True)
plt.savefig("results/end2end_box.png", dpi=150, bbox_inches="tight")
print("Saved results/end2end_box.png")
