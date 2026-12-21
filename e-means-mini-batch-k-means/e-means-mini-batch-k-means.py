
import numpy as np

def e_means(
    X: list,
    centroids: list,
    batches: list,
    alpha: float
) -> dict:

    # Convert inputs to NumPy arrays
    X = np.asarray(X, dtype=float)
    C = np.array(centroids, dtype=float, copy=True)

    k, d = C.shape

    # Initialize running statistics
    S = C.copy()
    N = np.ones(k, dtype=float)

    # Process mini-batches
    for batch in batches:

        points = X[batch]

        # Squared Euclidean distances
        distances = np.sum(
            (points[:, None, :] - C[None, :, :]) ** 2,
            axis=2
        )

        # Assign points to nearest centroids
        labels = np.argmin(distances, axis=1)

        # Calculate batch sums
        batch_sums = np.zeros((k, d), dtype=float)
        np.add.at(batch_sums, labels, points)

        # Calculate batch counts
        batch_counts = np.bincount(
            labels, minlength=k
        )

        # EMA updates
        S = (1 - alpha) * S + alpha * batch_sums
        N = (1 - alpha) * N + alpha * batch_counts

        # Update centroids with nonzero counts
        valid = N > 0
        C[valid] = S[valid] / N[valid, None]

    # Final assignment of all data points
    distances = np.sum(
        (X[:, None, :] - C[None, :, :]) ** 2,
        axis=2
    )

    labels = np.argmin(distances, axis=1)

    # Final clustering MSE
    mse = float(np.mean(
        distances[np.arange(len(X)), labels]
    ))

    return {
        "centroids": C,
        "counts": N,
        "labels": labels,
        "mse": mse
    }
