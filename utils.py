import numpy as np
import matplotlib.pyplot as plt

COLORS = ["tab:blue", "tab:orange", "tab:green"]


def plot_kmeans_clusters(X, labels, centroids, title="K-Means Clusters", save_path=None):
    K = centroids.shape[0]
    fig, ax = plt.subplots(figsize=(6, 5))
    for k in range(K):
        mask = labels == k
        ax.scatter(X[mask, 0], X[mask, 1], s=10, alpha=0.6,
                   color=COLORS[k % len(COLORS)], label=f"Cluster {k}")
    ax.scatter(centroids[:, 0], centroids[:, 1], s=120, marker="x",
               c="red", linewidths=2, label="Centroids")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120)
    plt.show()


def plot_kmeans_multi_run(results, title="Inertia across random inits", save_path=None):
    # results: list of (seed, inertia, iters)
    seeds   = [r[0] for r in results]
    inertia = [r[1] for r in results]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(seeds, inertia, color="steelblue", alpha=0.8)
    ax.axhline(min(inertia), color="red", linestyle="--", linewidth=1, label=f"Min = {min(inertia):.1f}")
    ax.set_xlabel("Random seed")
    ax.set_ylabel("Inertia")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120)
    plt.show()
