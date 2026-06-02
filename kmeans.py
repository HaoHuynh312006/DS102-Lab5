import numpy as np
from scipy.spatial.distance import cdist


class KMeans:
    def __init__(self):
        self.centroids = []

    def _init_centroids(self, X, K):
        return X[np.random.choice(X.shape[0], K)]

    def _assign_labels(self, X, centroids):
        D = cdist(X, centroids)
        return np.argmin(D, axis=1)

    def _update_centroids(self, X, labels, K):
        centroids = np.zeros((K, X.shape[1]))
        for k in range(K):
            Xk = X[labels == k, :]
            centroids[k, :] = np.mean(Xk, axis=0)
        return centroids

    def has_converged(self, centroids, new_centroids):
        return (
            set([tuple(a) for a in centroids])
            == set([tuple(a) for a in new_centroids])
        )

    def fit(self, X, K):
        current_centroid = self._init_centroids(X, K)
        self.centroids.append(current_centroid)
        labels = []
        it = 0
        while True:
            labels.append(self._assign_labels(X, current_centroid))
            new_centroids = self._update_centroids(X, labels[-1], K)
            if self.has_converged(current_centroid, new_centroids):
                break
            self.centroids.append(new_centroids)
            current_centroid = new_centroids
            it += 1
        return labels, it
