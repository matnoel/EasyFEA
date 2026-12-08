# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
k_means
=======

KMeans using scikit-learn according to https://www.youtube.com/watch?v=i-gxm_ofjBo.
"""

import matplotlib.pyplot as plt
import numpy as np

from easyfea import terminal, viz

from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score

if __name__ == "__main__":
    # https://www.youtube.com/watch?v=i-gxm_ofjBo

    terminal.clear()

    N = 1000

    K = 5

    data = make_blobs(N, 2, centers=5, cluster_std=1, random_state=101)[0]

    kmeans = KMeans(K, n_init="auto")

    clusters = kmeans.fit_predict(data)

    ax = viz.matplotlib.init_axes()
    ax.plot(*data.T, "bo")
    ax.set_title("data")

    ax_c = viz.matplotlib.init_axes()
    for k in range(K):
        idx = np.where(clusters == k)
        ax_c.plot(*data[idx].T, "o")
        ax_c.plot(*np.mean(data[idx], 0), ls="", marker="+", c="black", zorder=10)

    sil_score = []
    sse = []

    array_k = np.arange(2, 20)

    for k in array_k:
        kmeans = KMeans(k, n_init="auto")

        clusters = kmeans.fit_predict(data)

        sse.append(kmeans.inertia_)
        sil_score.append(silhouette_score(data, clusters))

    a_sse = viz.matplotlib.init_axes()
    a_sse.plot(array_k, sse)
    a_sse.set_title("sse")

    a_sil = viz.matplotlib.init_axes()
    a_sil.plot(array_k, sil_score)
    a_sil.set_title("silhouette score")

    plt.show()
