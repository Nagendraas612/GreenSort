"""Project GreenSort - Member 3: Waste-Stream Clustering.
Run from the folder that contains cleaned_data.csv:  python clustering.py
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "Daily_Waste_Generation_Tons",
    "Recycling_Rate",
    "Waste_Segregation_Rate",
    "Municipal_Efficiency_Score",
]


def make_pipeline(k):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=k, random_state=42, n_init=10)),
    ])


# 1-2. Load and select
df = pd.read_csv("cleaned_data.csv")
X = df[FEATURES]

# 3-5. Scale, fit and score each k
scores = {}
for k in [2, 3, 4, 5]:
    pipe = make_pipeline(k).fit(X)
    scores[k] = silhouette_score(pipe["scaler"].transform(X), pipe["kmeans"].labels_)
    print(f"k={k}  silhouette={scores[k]:.4f}")

# 6-7. Best k and final pipeline
best_k = max(scores, key=scores.get)
pipeline = make_pipeline(best_k).fit(X)
joblib.dump(pipeline, "cluster_model.joblib")
with open("cluster_metrics.json", "w") as f:
    json.dump({"Best_k": best_k, "Silhouette": round(float(scores[best_k]), 4)}, f)

# 8. Cluster profile
labels = pipeline.predict(X)
grouped = df[FEATURES].groupby(labels)
profile = grouped.mean().round(2)
profile["Records"] = grouped.size()
profile.index.name = "Cluster"
profile.to_csv("cluster_profile.csv")
print(profile.to_string())

# 9. Scatter chart
fig, ax = plt.subplots(figsize=(10, 6))
colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]
for c in range(best_k):
    m = labels == c
    ax.scatter(X.loc[m, FEATURES[0]], X.loc[m, FEATURES[1]], s=6, alpha=0.35,
               color=colors[c], label=f"Cluster {c} (n={m.sum():,})")
ax.set_xlabel("Daily waste generation (tons)")
ax.set_ylabel("Recycling rate (%)")
ax.set_title(f"Waste-stream clusters (k={best_k})")
ax.legend(markerscale=3)
fig.tight_layout()
fig.savefig("cluster_scatter.png", dpi=150)

# Check: the saved file works on raw (unscaled) input, as the Flask app will use it
loaded = joblib.load("cluster_model.joblib")
assert (loaded.predict(X) == labels).all()
print("Reload check passed")
