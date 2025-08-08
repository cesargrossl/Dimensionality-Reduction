# -*- coding: utf-8 -*-
"""
Geração de Espiral 3D, PCA e Kernel PCA com salvamento de resultados
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA, KernelPCA

# Criar pasta para salvar resultados
os.makedirs("results_02", exist_ok=True)

# Parâmetros da espiral
a = 0.1
theta_init = 0.5
theta_fin = 2.05 * np.pi
theta_step = 0.2

thetas = np.arange(theta_init, theta_fin + 1e-9, theta_step)
r = a * thetas
xs = r * np.cos(thetas)
ys = r * np.sin(thetas)

# Gerar pontos empilhados em z
zs = np.linspace(-1, 1, 11)
points, z_ids, theta_ids = [], [], []
for zi, z in enumerate(zs):
    for ti, (x, y) in enumerate(zip(xs, ys)):
        points.append([x, y, z])
        z_ids.append(zi)
        theta_ids.append(ti)

X = np.array(points)
z_ids = np.array(z_ids)
theta_ids = np.array(theta_ids)

# Marcadores diferentes para cada camada z
markers = ['o','^','s','x','+','D','v','<','>','*','p']

# ----- Gráfico 3D -----
fig = plt.figure(figsize=(7, 6))
ax = fig.add_subplot(111, projection='3d')
for zi, z in enumerate(zs):
    sel = (z_ids == zi)
    ax.scatter(X[sel, 0], X[sel, 1], X[sel, 2],
               marker=markers[zi], c=theta_ids[sel],
               label=f'z={z:.1f}', alpha=0.9)
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_zlabel('z')
ax.set_title('Espiral de Arquimedes 3D (cores=theta, marcadores=níveis z)')
ax.legend(loc='upper left', ncol=2, fontsize=8)
plt.tight_layout()
plt.savefig("results_02/spiral_3d.png")
plt.close()

# ----- PCA -----
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

plt.figure(figsize=(7, 6))
for zi, z in enumerate(zs):
    sel = (z_ids == zi)
    plt.scatter(X_pca[sel, 0], X_pca[sel, 1],
                marker=markers[zi], c=theta_ids[sel],
                label=f'z={z:.1f}', alpha=0.9)
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('PCA linear (2 componentes) da espiral 3D')
plt.legend(loc='best', ncol=2, fontsize=8)
plt.tight_layout()
plt.savefig("results_02/pca_linear.png")
plt.close()

# Salvar variância explicada
with open("results_02/pca_variance.txt", "w", encoding="utf-8") as f:
    f.write(f"Variância explicada (PC1, PC2): {pca.explained_variance_ratio_}\n")

# ----- Kernel PCA (RBF) com diferentes gammas -----
gammas = [1.0, 5.0, 10.0, 20.0]
for g in gammas:
    kpca = KernelPCA(n_components=2, kernel='rbf', gamma=g, fit_inverse_transform=False)
    X_kpca = kpca.fit_transform(X)
    plt.figure(figsize=(7, 6))
    for zi, z in enumerate(zs):
        sel = (z_ids == zi)
        plt.scatter(X_kpca[sel, 0], X_kpca[sel, 1],
                    marker=markers[zi], c=theta_ids[sel],
                    label=f'z={z:.1f}', alpha=0.9)
    plt.xlabel('KPCA1')
    plt.ylabel('KPCA2')
    plt.title(f'Kernel PCA (RBF) m=2 | gamma={g}')
    plt.legend(loc='best', ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(f"results_02/kpca_gamma_{g}.png")
    plt.close()

print("Todos os gráficos e resultados foram salvos na pasta results_02.")
