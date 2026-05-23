import pandas as pd
import numpy as np

data = pd.read_csv(
    "raw_keystrokes.csv",
    names=["user","session","key","event","Time"]
)

data["Time"] = pd.to_numeric(data["Time"], errors="coerce")
data = data.dropna()
data = data.sort_values(by=["user","session","Time"])

def stats(x):
    return [
        np.mean(x), np.std(x), np.median(x),
        np.min(x), np.max(x),
        np.percentile(x,25), np.percentile(x,75)
    ]

rows = []

for (user, session), df in data.groupby(["user","session"]):

    down = df[df["event"] == "Down"]
    up = df[df["event"] == "Up"]

    if len(down) < 5:
        continue

    H = [(up.iloc[i]["Time"] - down.iloc[i]["Time"]) for i in range(min(len(down), len(up)))]
    DD = [(down.iloc[i]["Time"] - down.iloc[i-1]["Time"]) for i in range(1,len(down))]
    UD = [(down.iloc[i]["Time"] - up.iloc[i-1]["Time"]) for i in range(1,min(len(up),len(down)))]

    duration = down.iloc[-1]["Time"] - down.iloc[0]["Time"]
    speed = len(down) / (duration/1000 + 1e-5)

    # Digraphs
    keys = down["key"].values
    digraphs = {}
    for i in range(len(keys)-1):
        pair = (keys[i], keys[i+1])
        time_diff = down.iloc[i+1]["Time"] - down.iloc[i]["Time"]

        if pair not in digraphs:
            digraphs[pair] = []
        digraphs[pair].append(time_diff)

    digraph_features = []
    for pair in list(digraphs.keys())[:20]:  # limit
        digraph_features.append(np.mean(digraphs[pair]))

    features = (
        stats(H) +
        stats(UD) +
        stats(DD) +
        [duration, speed] +
        digraph_features
    )

    rows.append([user] + features)

df_out = pd.DataFrame(rows)
df_out.to_csv("features.csv", index=False)

print("Feature extraction complete")