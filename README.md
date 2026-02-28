# 🎯 Intern Skill Gap Analyzer
### NLP-Powered Competency Profiling & Training Recommendation System

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![NLP](https://img.shields.io/badge/NLP-TF--IDF-green)](https://en.wikipedia.org/wiki/Tf%E2%80%93idf)
[![Clustering](https://img.shields.io/badge/Clustering-K--Means-purple)](https://en.wikipedia.org/wiki/K-means_clustering)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

---

## 📌 Project Description

**Intern Skill Gap Analyzer** is an end-to-end machine learning project that uses **Natural Language Processing (NLP)** and **unsupervised clustering** to automatically identify skill deficiencies in intern cohorts and generate personalized training recommendations — benchmarked against real-world industry job descriptions.

The system ingests intern skill profiles and industry job requirements, vectorizes them using **TF-IDF**, groups interns into competency clusters via **K-Means**, and computes **cosine similarity** scores to match each intern to the most relevant job role. Gaps between what interns know and what industry demands are quantified, visualized, and translated into actionable learning roadmaps.

> **Use Case:** HR departments, university career centers, and training coordinators can use this tool to proactively upskill intern cohorts before or during their placement.

---

## 🔍 Key Findings

Based on the analysis of **200 intern profiles** across **6 departments** benchmarked against **10 industry job descriptions**:

- 🔴 **REST APIs** and **Docker** are the top critical gaps — interns show less than 10% coverage against 40% industry demand
- 🔴 **Statistics**, **Cloud Computing**, and **Deep Learning** are severely under-represented in Data Science interns
- 🔴 **Marketing Strategy** shows a 100% gap in the Marketing department — completely absent from intern skill sets
- 🟠 **Git** (69% gap) and **Requirements Gathering** (67% gap) are urgent department-specific priorities
- 🟢 Soft skills like **Communication**, **Teamwork**, and **Problem Solving** are well covered (>70% intern penetration)
- 📊 Cluster 3 (Marketing focus) achieves the highest single job alignment: **0.45 cosine similarity** with the Marketing Analyst role
- 📊 The Silhouette Score of **0.065** at K=6 confirms 6 meaningfully distinct intern competency profiles

---

## 🏗️ Project Architecture

```
intern-skill-gap-analyzer/
│
├── main.py                           ← Full pipeline (single-file, 14 sections)
│
├── outputs/                          ← Auto-generated on run
│   ├── 01_optimal_k_selection.png
│   ├── 02_intern_clusters_pca.png
│   ├── 03_cluster_skill_profiles.png
│   ├── 04_skill_gap_analysis.png
│   ├── 05_cluster_job_similarity_heatmap.png
│   ├── 06_wordclouds_comparison.png
│   ├── 07_department_skill_gaps.png
│   ├── intern_profiles_clustered.csv
│   ├── skill_gap_report.csv
│   └── department_gap_report.csv
│
├── requirements.txt                  ← Python dependencies
└── README.md                         ← This file
```

---

## ⚙️ Methodology

```
Raw Text (Intern Skills + Job Descriptions)
                    │
                    ▼
       ┌────────────────────────┐
       │      Preprocessing      │  Lowercase → Regex clean
       │                         │  → Lemmatize → Remove stopwords
       └────────────────────────┘
                    │
                    ▼
       ┌────────────────────────┐
       │    TF-IDF Vectorizer    │  max_features=100
       │                         │  ngrams=(1,2), sublinear_tf=True
       └────────────────────────┘
                    │
         ┌──────────┴──────────┐
         ▼                     ▼
   Intern Matrix           Job Matrix
   (200 × 100)             (10 × 100)        ← Shared vocabulary
         │                     │
         ▼                     ▼
     K-Means             Cosine Similarity
   Clustering            (intern ↔ job match)
   K=6, L2 norm
         │
         ▼
   Cluster Profiles → Skill Gap Computation → Training Recommendations
```

### Model Decisions

| Component | Choice | Rationale |
|---|---|---|
| Vectorizer | TF-IDF with bigrams | Captures skill phrases like "machine learning", "cloud computing" |
| Normalization | L2 before clustering | Prevents high-skill-count profiles from dominating distance metrics |
| Optimal K | Elbow + Silhouette | Two-method validation avoids single-metric bias |
| Dimensionality reduction | PCA 2D | Used for visualization only; clustering runs on full 100D space |
| Similarity metric | Cosine similarity | Scale-invariant; ideal for sparse TF-IDF vectors |

---

## 📊 Results Summary

### Cluster Profiles (K=6)

| Cluster | Dominant Focus | Size | Strongest Job Alignment | Score |
|---|---|---|---|---|
| Cluster 0 | HR Tech | 33 | Data Analyst | 0.39 |
| Cluster 1 | Software Engineering | 32 | Data Analyst | 0.31 |
| Cluster 2 | Business Analysis | 42 | Business Analyst | 0.28 |
| Cluster 3 | Marketing | 21 | **Marketing Analyst** | **0.45** |
| Cluster 4 | HR Tech / Cloud | 28 | Data Scientist | 0.35 |
| Cluster 5 | Software Engineering | 44 | Data Analyst | 0.35 |

### Top Skill Gaps (Global View)

| Skill | Industry Demand | Intern Coverage | Gap | Severity |
|---|---|---|---|---|
| REST APIs | 40% | 6.0% | 34.0% | 🔴 High |
| Docker | 40% | 8.5% | 31.5% | 🔴 High |
| CI/CD | 30% | 0.0% | 30.0% | 🟠 Medium |
| SQL | 80% | 59.0% | 21.0% | 🟠 Medium |
| Cloud Computing | 30% | 16.0% | 14.0% | 🟠 Medium |
| PyTorch | 20% | 6.0% | 14.0% | 🟠 Medium |

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation

**Step 1 — Clone the repository**
```bash
git clone https://github.com/your-username/intern-skill-gap-analyzer.git
cd intern-skill-gap-analyzer
```

**Step 2 — Install dependencies**
```bash
pip install -r requirements.txt
```

**Step 3 — Run the project**
```bash
python main.py
```

All 7 PNG charts and 3 CSV reports are saved automatically to the `outputs/` folder.

---

## 📦 Requirements

```
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.1.0
matplotlib>=3.6.0
seaborn>=0.12.0
wordcloud>=1.9.0
nltk>=3.8.0
plotly>=5.11.0
```

---

## 💡 Using Your Own Data

To replace the synthetic dataset with real intern data, modify **Section 2** in `main.py`:

```python
# Load your own intern CSV instead of the generator
interns_df = pd.read_csv('your_intern_data.csv')

# Required columns:
#   intern_id   → unique ID string e.g. "INT_001"
#   name        → intern name
#   department  → department name (must match job 'domain' values)
#   skills      → comma-separated skills e.g. "Python, SQL, Excel"
```

To plug in real job descriptions:
```python
jobs_df = pd.read_csv('your_jobs_data.csv')

# Required columns:
#   job_id      → unique ID e.g. "JD001"
#   title       → job title
#   domain      → must match intern 'department' values
#   description → comma-separated or free-text skills
```

**Recommended Public Datasets:**
- [LinkedIn Jobs & Skills 2024](https://www.kaggle.com/datasets/asaniczka/1-3m-linkedin-jobs-and-skills-2024) — Kaggle
- [Job Description Dataset](https://www.kaggle.com/datasets/ravindrasinghrana/job-description-dataset) — Kaggle
- [Data Science Job Postings & Skills](https://www.kaggle.com/datasets/dissfya/data-science-job-postings-and-skills) — Kaggle

---

## 🔧 Tunable Parameters

```python
# Reproducibility
RANDOM_SEED = 42

# Number of intern clusters
OPTIMAL_K = 6

# TF-IDF settings (Section 4 in main.py)
TfidfVectorizer(
    max_features = 100,    # Vocabulary size — increase for richer datasets
    ngram_range  = (1, 2), # Captures single words and 2-word skill phrases
    min_df       = 2,      # Minimum number of interns a skill must appear in
    sublinear_tf = True,   # Applies log(tf) — reduces dominance of common words
)
```

---

## 🗺️ Roadmap

- [ ] **BERT / Sentence Transformers** — Contextual embeddings for richer skill semantics
- [ ] **Live job scraping** — Auto-fetch postings from LinkedIn or Indeed
- [ ] **Streamlit Dashboard** — Interactive web UI for HR teams to explore results
- [ ] **Longitudinal tracking** — Monitor intern skill growth over time
- [ ] **LLM-generated recommendations** — Narrative training plans via Claude or GPT API
- [ ] **Skill taxonomy mapping** — Align free-text skills to ESCO or O*NET standards

---

## 🧰 Tech Stack

| Category | Technology |
|---|---|
| Language | Python 3.8+ |
| Data Processing | Pandas, NumPy |
| NLP | NLTK (lemmatization, stopwords), TF-IDF |
| Machine Learning | scikit-learn (K-Means, PCA, Cosine Similarity, Silhouette) |
| Visualization | Matplotlib, Seaborn, WordCloud |
| Interactive Charts | Plotly (optional) |
| IDE | VS Code / Google Colab compatible |

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgements

- [scikit-learn](https://scikit-learn.org/) — ML algorithms and TF-IDF vectorizer
- [NLTK](https://www.nltk.org/) — Natural language processing toolkit
- [WordCloud by amueller](https://github.com/amueller/word_cloud) — Word cloud generation
- [Kaggle](https://www.kaggle.com/) — Public dataset community and inspiration

---

<p align="center">
  <sub>Built with Python · NLP · K-Means Clustering · TF-IDF · Cosine Similarity</sub>
</p>
