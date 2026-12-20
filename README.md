# Uncovering Academic Profiles via Dimensionality Reduction

## Problem Statement
Raw academic grade averages often mask subtle inter-disciplinary trade-offs—such as strong performance in STEM paired with moderate struggle in humanities, or solid elective grades masking lower core academic scores. This project applies **linear dimensionality reduction (Principal Component Analysis — PCA)** and **non-linear manifold learning (t-Distributed Stochastic Neighbor Embedding — t-SNE)** to 8-subject student grade vectors (`math`, `science`, `cs`, `band`, `english`, `history`, `spanish`, `physed`) for 100 students (`dataset/student_grades.csv`) to uncover interpretable academic profiles and support data-informed, human-in-the-loop advising.

---

## Summary of Findings

- **Dataset Audit & Standardization**:
  - `dataset/student_grades.csv` contains **100 student records** and **9 columns** (`student_id` + 8 integer subject scores), with **0 missing values** and **0 duplicate records**.
  - Subject standard deviations vary by ~3× (`band` $\sigma = 6.28$, `physed` $\sigma = 8.07$ vs. `spanish` $\sigma = 18.41$, `history` $\sigma = 17.48$), making Z-score standardization (`StandardScaler`, $\mu=0, \sigma=1$) essential before dimensionality reduction.
- **Correlation Structure**:
  - Three distinct blocks emerge: **STEM** (`math`, `science`, `cs`, $r \approx 0.97\text{–}0.98$), **Humanities** (`english`, `history`, `spanish`, $r \approx 0.96\text{–}0.97$), and **Electives/Activity** (`band`, `physed`, $r = 0.80$).
  - `band` and `physed` are nearly orthogonal ($r = -0.04$ to $+0.13$) to all six core academic subjects, while STEM and Humanities correlate moderately ($r = 0.74\text{–}0.77$).
- **PCA (Linear Dimensionality Reduction)**:
  - **PC1 (65.20% variance)**: Overall Core Academic Aptitude (uniform positive loadings of $0.406\text{–}0.411$ across all 6 core subjects; near-zero on `band`/`physed`).
  - **PC2 (22.59% variance)**: Electives & Physical Activity Orientation (`band` $0.706$, `physed` $0.702$).
  - **PC1 + PC2 = 87.79% cumulative variance**, directly meeting the 85–95% variance target.
  - **PC3 (8.21% variance; 96.00% cumulative)**: STEM vs. Humanities Orientation (contrasting `cs`/`math`/`science` at $+0.38\text{ to }+0.44$ against `english`/`spanish`/`history` at $-0.40\text{ to }-0.41$).
- **t-SNE (Non-Linear Manifold Learning)**:
  - Tuned across `perplexity` $\in \{5, 15, 30, 45\}$ and `learning_rate` $\in \{\text{"auto"}, 50, 200\}$ (`random_state=42`, `init="pca"`).
  - `perplexity=15, learning_rate="auto"` ($\text{KL divergence} = 0.304$) provides clear local neighborhood separation without over-fragmenting $N=100$ points.
  - Because t-SNE optimizes local neighborhood probabilities, inter-cluster distances and cluster sizes should not be overinterpreted.
- **Illustrative Academic Profiles** *(exploratory patterns, not automated classification)*:
  - **All-Round High Performers**: e.g., Student `37` (overall mean 85.0; STEM 90.7, Humanities 93.3) and Student `40` (overall mean 87.9; STEM 91.7, Humanities 89.3).
  - **STEM-Leaning Profiles**: e.g., Student `11` (STEM 46.0 vs. Humanities 30.3, $+15.7$ gap) and Student `43` (STEM 45.7 vs. Humanities 31.7, $+14.0$ gap).
  - **Humanities-Leaning Profiles**: e.g., Student `67` (Humanities 83.3 vs. STEM 50.0, $-33.3$ gap) and Student `18` (Humanities 84.3 vs. STEM 52.0, $-32.3$ gap).
  - **Additional Core Support Candidates**: e.g., Student `30` (core subjects 21–44, yet `band` 78 and `physed` 76) and Student `35` (core subjects 30–39, yet `band` 74 and `physed` 70).

---

## Repository Structure

```text
├── dataset/
│   └── student_grades.csv                          # Original 100-student, 8-subject dataset
├── notebooks/
│   ├── 01_pca_academic_profiles.ipynb              # EDA, StandardScaler preprocessing, and PCA
│   └── 02_tsne_academic_profiles.ipynb             # t-SNE tuning, PCA vs. t-SNE comparison, profiles
├── outputs/
│   ├── figures/                                    # Saved high-resolution PNG charts
│   └── tables/                                     # Saved CSVs (variance, loadings, projections, tuning)
├── presentation/
│   └── Uncovering_Academic_Profiles_Presentation.pptx
├── src/
│   └── utils.py                                    # Modular data loading, validation & scaling helpers
├── requirements.txt
└── README.md
```

---

## Reproduction Instructions

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Execute the notebooks in order**:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace notebooks/01_pca_academic_profiles.ipynb
   jupyter nbconvert --to notebook --execute --inplace notebooks/02_tsne_academic_profiles.ipynb
   ```
3. **GitHub Submission Naming**: When pushing to GitHub, follow the problem statement's repository naming format: `Dimentionality_Reduction_ProjectName_TMP`.
