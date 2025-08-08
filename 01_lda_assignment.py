# -*- coding: utf-8 -*-
"""
Assignment 4 - Pattern Recognition
Script aprimorado:
- LDA robusto para 2 classes (projeção em 1D usando os autovalores não nulos).
- Gera gráfico de dispersão 3D e salva múltiplos ângulos de visualização como PNGs.
- Salva projeção 1D (scatter) e histograma.
- Exibe a razão de Fisher e diagnósticos úteis.
Todos os resultados são salvos dentro da pasta results_01.
"""
import numpy as np
import matplotlib.pyplot as plt
import os

# Pasta de saída
OUT_DIR = "results_01"
os.makedirs(OUT_DIR, exist_ok=True)

# Reprodutibilidade
np.random.seed(42)

# -------------------------------
# 1) Gerar conjunto de dados (conforme especificação)
# -------------------------------
n_dim = 3
n1 = 100
n2_groups = 8
n2_per_group = 100
n2 = n2_groups * n2_per_group

# Matrizes de covariância para cada classe
S1 = np.array([[0.5, 0, 0],
               [0, 0.5, 0],
               [0, 0, 0.01]], float)

S2 = np.array([[1, 0, 0],
               [0, 1, 0],
               [0, 0, 0.01]], float)

# Deslocamento para os grupos da Classe 2
a = 6.0
means_class2 = [
    np.array([a,    0,   0], float),
    np.array([a/2,  a/2, 0], float),
    np.array([0,    a,   0], float),
    np.array([-a/2, a/2, 0], float),
    np.array([-a,   0,   0], float),
    np.array([-a/2,-a/2, 0], float),
    np.array([0,   -a,   0], float),
    np.array([a/2, -a/2, 0], float),
]

# Gerando amostras
X1 = np.random.multivariate_normal(mean=np.zeros(n_dim), cov=S1, size=n1)
X2 = np.vstack([np.random.multivariate_normal(mean=m, cov=S2, size=n2_per_group)
                for m in means_class2])

# Conjunto total e rótulos
X = np.vstack([X1, X2])
y = np.array([0]*n1 + [1]*n2)

# -------------------------------
# 2) Gráfico 3D salvo de múltiplos ângulos
# -------------------------------
def save_scatter_3d(X1, X2, fname_prefix='scatter3d'):
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    angles = [
        (20,  30),
        (20,  90),
        (20, 150),
        (60,  30),
        (60,  90),
        (60, 150),
    ]
    for i, (elev, azim) in enumerate(angles, start=1):
        fig = plt.figure(figsize=(7, 6))
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(X1[:, 0], X1[:, 1], X1[:, 2], label='Classe 1 (100)')
        ax.scatter(X2[:, 0], X2[:, 1], X2[:, 2], label='Classe 2 (800)', alpha=0.6)
        ax.set_xlabel('x1'); ax.set_ylabel('x2'); ax.set_zlabel('x3')
        ax.set_title(f'Dispersão 3D (elev={elev}, azim={azim})')
        ax.view_init(elev=elev, azim=azim)
        ax.legend(loc='best')
        plt.tight_layout()
        out = os.path.join(OUT_DIR, f'{fname_prefix}_{i:02d}.png')
        plt.savefig(out, dpi=160)
        plt.close(fig)
    return len(angles)

num_views = save_scatter_3d(X1, X2)

# -------------------------------
# 3) LDA (duas classes -> subespaço 1D)
# -------------------------------
mu1, mu2, mu = X1.mean(axis=0), X2.mean(axis=0), X.mean(axis=0)

# Dispersão intra-classe
Sw = (X1 - mu1).T @ (X1 - mu1) + (X2 - mu2).T @ (X2 - mu2)

# Dispersão entre-classes
Sb = (n1 * np.outer(mu1 - mu, mu1 - mu) +
      n2 * np.outer(mu2 - mu, mu2 - mu))

# Resolve problema de autovalor generalizado usando pseudo-inversa (robusto)
from numpy.linalg import pinv
M = pinv(Sw) @ Sb
eigvals, eigvecs = np.linalg.eig(M)

# Ordenar por autovalores decrescentes (parte real)
order = np.argsort(eigvals.real)[::-1]
eigvals = eigvals[order].real
eigvecs = eigvecs[:, order].real

# Manter apenas autovalores não nulos (tolerância)
tol = 1e-8
nonzero = eigvals > tol
# Para duas classes, espera-se exatamente um autovalor não nulo
W = eigvecs[:, nonzero]

# Normalizar colunas
W = W / np.linalg.norm(W, axis=0, keepdims=True)

# Projetar para o subespaço LDA (1D neste caso)
Z = X @ W
Z = Z.reshape(-1)  # achatar para vetor 1D

# Médias e razão de Fisher em 1D
m1_z = (X1 @ W).mean()
m2_z = (X2 @ W).mean()
num = (m2_z - m1_z) ** 2
den = np.var(Z[y == 0]) + np.var(Z[y == 1])
fisher_ratio = float(num / den)

# -------------------------------
# 4) Gráficos das projeções 1D
# -------------------------------
# Dispersão 1D
plt.figure(figsize=(7, 3.2))
eps = 0.02
plt.scatter(Z[y == 0], np.zeros_like(Z[y == 0]) + eps, label='Classe 1')
plt.scatter(Z[y == 1], np.zeros_like(Z[y == 1]) - eps, label='Classe 2', alpha=0.7)
plt.axvline(m1_z, linestyle='--')
plt.axvline(m2_z, linestyle='--')
plt.xlabel('Projeção LDA (w^T x)')
plt.yticks([])
plt.title('Projeção LDA (duas classes → 1D)')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'lda_proj_scatter.png'), dpi=160)
plt.close()

# Histograma 1D
plt.figure(figsize=(7, 3.5))
plt.hist(Z[y == 0], bins=30, alpha=0.7, label='Classe 1', density=True)
plt.hist(Z[y == 1], bins=30, alpha=0.7, label='Classe 2', density=True)
plt.xlabel('Projeção LDA (w^T x)')
plt.ylabel('Densidade')
plt.title('Distribuição das projeções LDA')
plt.legend(loc='best')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'lda_proj_hist.png'), dpi=160)
plt.close()

# -------------------------------
# 5) Salvar dataset (opcional) e exibir resumo
# -------------------------------
import csv
with open(os.path.join(OUT_DIR, 'dataset_generated.csv'), 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['x1','x2','x3','label'])
    for row, label in zip(X, y):
        writer.writerow([row[0], row[1], row[2], int(label)])

print('Vistas 3D salvas:', num_views, 'arquivos nomeados scatter3d_*.png')
print('Salvos: lda_proj_scatter.png, lda_proj_hist.png')
print('Autovalores (decrescente):', eigvals[:5])
print('Máscara de autovalores não nulos:', nonzero.tolist())
print('Razão de Fisher:', fisher_ratio)
