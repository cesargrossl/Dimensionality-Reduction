# Projeto de Análise de Dados: LDA, PCA e Kernel PCA

Este projeto contém dois scripts Python desenvolvidos para a disciplina de **Pattern Recognition**, com foco na aplicação de técnicas de **Análise Discriminante Linear (LDA)**, **PCA** e **Kernel PCA** em diferentes conjuntos de dados sintéticos.

## Estrutura do Projeto

- `01_lda_assignment.py`  
  Gera um dataset sintético com duas classes, aplica **LDA** para projeção em 1D, calcula a razão de Fisher e produz visualizações 3D e 1D.  
  **Principais etapas**:
  - Geração de dados multivariados para duas classes.
  - Visualização 3D sob múltiplos ângulos.
  - Cálculo das matrizes de dispersão intra e entre classes.
  - Resolução do problema de autovalor generalizado (pseudo-inversa para robustez).
  - Projeção em 1D e cálculo da razão de Fisher.
  - Salvamento de gráficos e dataset.

- `02_spiral_pca_kpca.py`  
  Gera uma espiral 3D e aplica **PCA** e **Kernel PCA** (RBF) para redução de dimensionalidade.  
  **Principais etapas**:
  - Geração de pontos de uma espiral de Arquimedes empilhada em diferentes valores de z.
  - Aplicação de PCA linear (2 componentes) e salvamento da variância explicada.
  - Aplicação de Kernel PCA com diferentes valores de gamma (1.0, 5.0, 10.0, 20.0).
  - Salvamento de gráficos comparativos.

## Resultados Gerados

- Pasta `results_01/`:
  - Gráficos 3D (`scatter3d_*.png`).
  - Projeção LDA 1D (`lda_proj_scatter.png`, `lda_proj_hist.png`).
  - Dataset gerado (`dataset_generated.csv`).

- Pasta `results_02/`:
  - Espiral 3D (`spiral_3d.png`).
  - PCA linear (`pca_linear.png` + `pca_variance.txt`).
  - Kernel PCA com diferentes gammas (`kpca_gamma_*.png`).

## Requisitos

- Python 3.x
- Bibliotecas:
  - numpy
  - matplotlib
  - scikit-learn

Para instalar as dependências:

```bash
pip install numpy matplotlib scikit-learn
```

## Execução

1. **LDA**:
   ```bash
   python 01_lda_assignment.py
   ```
   Resultados em `results_01/`.

2. **PCA e Kernel PCA**:
   ```bash
   python 02_spiral_pca_kpca.py
   ```
   Resultados em `results_02/`.

---
**Autor:** Cesar Grossl  
**Disciplina:** Pattern Recognition  
**Instituição:** UTFPR
