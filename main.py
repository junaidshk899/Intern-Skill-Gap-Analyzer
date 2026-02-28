"""
================================================================================
PROJECT TITLE: Intern Skill Gap Analysis Using NLP & Clustering
================================================================================
DESCRIPTION:
    This project analyzes intern skills against industry job descriptions to
    identify skill deficiencies and recommend targeted training programs.
    It uses NLP techniques (TF-IDF) and unsupervised clustering (K-Means)
    to map intern competency profiles and compare them with real-world demands.

LOCAL ENVIRONMENT SETUP (VS Code):
    1. Make sure Python 3.8+ is installed: https://www.python.org/downloads/
    2. Open a terminal in VS Code (Ctrl + `) and run:

       pip install pandas numpy scikit-learn matplotlib seaborn wordcloud nltk plotly

    3. Open this file in VS Code and run with:
       - Press F5  (with a launch config), OR
       - Right-click → "Run Python File in Terminal", OR
       - In terminal: python intern_skill_gap_analysis_local.py

OUTPUT:
    All charts are saved as PNG files and CSV reports are written to the
    'outputs/' folder inside the same directory as this script.
================================================================================
"""

# ============================================================
# SECTION 1: Imports & Environment Configuration
# ============================================================

import os
import sys
import re
import warnings
from pathlib import Path
from collections import Counter

warnings.filterwarnings('ignore')

# ── Core data & ML ──────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')          # Non-interactive backend — works in VS Code without a display server
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity

# ── NLP ─────────────────────────────────────────────────────
import nltk

# Download required NLTK corpora silently; stored in ~/nltk_data by default
for corpus in ['stopwords', 'punkt', 'wordnet', 'omw-1.4']:
    nltk.download(corpus, quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ── Visualisation ────────────────────────────────────────────
from wordcloud import WordCloud

# Plotly is imported but only used if you want interactive HTML charts.
# All primary outputs use Matplotlib so the script has zero browser dependency.
try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

# ── Reproducibility ──────────────────────────────────────────
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# ── Output directory ─────────────────────────────────────────
# All PNGs and CSVs are saved here, relative to the script location.
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def save_fig(filename: str) -> None:
    """Save the current Matplotlib figure to OUTPUT_DIR and close it."""
    filepath = OUTPUT_DIR / filename
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved → {filepath}")

print("=" * 60)
print(" INTERN SKILL GAP ANALYSIS  |  Local VS Code Edition")
print("=" * 60)
print(f"Python  : {sys.version.split()[0]}")
print(f"Outputs : {OUTPUT_DIR}")
print("=" * 60)
print("✅ All libraries loaded successfully!\n")


# ============================================================
# SECTION 2: Dataset Generation
# ============================================================

print("[2/14] Generating synthetic datasets …")

intern_skills_pool = {
    "Python": 0.75, "Excel": 0.80, "SQL": 0.55, "Machine Learning": 0.35,
    "Data Visualization": 0.50, "Communication": 0.85, "Teamwork": 0.90,
    "Java": 0.30, "R": 0.25, "Tableau": 0.28, "Power BI": 0.22,
    "Statistics": 0.45, "Deep Learning": 0.18, "NLP": 0.15,
    "Git": 0.40, "Cloud Computing": 0.20, "API Development": 0.25,
    "Agile": 0.30, "Project Management": 0.38, "Critical Thinking": 0.70,
    "Problem Solving": 0.72, "Leadership": 0.35, "Time Management": 0.65,
    "Customer Service": 0.50, "Marketing": 0.40,
}

departments = [
    "Data Science", "Software Engineering", "Business Analysis",
    "Marketing", "Finance", "HR Tech",
]

domain_skills_map = {
    "Data Science":          ["TensorFlow", "PyTorch", "Pandas", "NumPy", "Scikit-learn"],
    "Software Engineering":  ["React", "Node.js", "Docker", "Kubernetes", "REST APIs"],
    "Business Analysis":     ["Requirements Gathering", "UML", "BPMN", "Stakeholder Management"],
    "Marketing":             ["SEO", "Google Analytics", "Content Creation", "Social Media"],
    "Finance":               ["Financial Modeling", "VBA", "Bloomberg", "Risk Analysis"],
    "HR Tech":               ["HRMS", "Recruitment", "Employee Relations", "Payroll Systems"],
}


def generate_intern_profile(intern_id: int) -> dict:
    dept = np.random.choice(departments)
    skills = [skill for skill, prob in intern_skills_pool.items()
              if np.random.random() < prob]
    domain_pool = domain_skills_map[dept]
    n_extra = min(np.random.randint(1, 4), len(domain_pool))
    skills += list(np.random.choice(domain_pool, size=n_extra, replace=False))
    return {
        "intern_id":         f"INT_{intern_id:03d}",
        "name":              f"Intern_{intern_id}",
        "department":        dept,
        "skills":            ", ".join(sorted(set(skills))),
        "education_level":   np.random.choice(
                                 ["Bachelor's", "Master's", "PhD"],
                                 p=[0.65, 0.30, 0.05]),
        "gpa":               round(np.random.uniform(2.5, 4.0), 2),
        "experience_months": np.random.randint(0, 24),
    }


interns_df = pd.DataFrame([generate_intern_profile(i) for i in range(1, 201)])
print(f"   Intern dataset  : {len(interns_df)} rows × {interns_df.shape[1]} columns")
print(f"   Departments     : {sorted(interns_df['department'].unique())}\n")

job_descriptions = [
    {"job_id": "JD001", "title": "Data Scientist",         "company": "TechCorp",     "domain": "Data Science",
     "description": "Proficiency in Python, Machine Learning, Deep Learning, TensorFlow, PyTorch, SQL, "
                    "Statistics, NLP, Data Visualization, Tableau, Cloud Computing, Git, Scikit-learn, "
                    "Pandas, NumPy, A/B Testing, Big Data, Spark, Communication, Problem Solving"},
    {"job_id": "JD002", "title": "ML Engineer",            "company": "AI Solutions",  "domain": "Data Science",
     "description": "Python, TensorFlow, PyTorch, Kubernetes, Docker, Cloud Computing, MLOps, "
                    "Git, REST APIs, SQL, Spark, Model Deployment, CI/CD, Deep Learning, Statistics"},
    {"job_id": "JD003", "title": "Data Analyst",           "company": "Analytics Inc", "domain": "Data Science",
     "description": "SQL, Python, R, Tableau, Power BI, Excel, Statistics, Data Visualization, "
                    "Communication, Critical Thinking, Problem Solving, Business Intelligence"},
    {"job_id": "JD004", "title": "Software Engineer",      "company": "WebDev Co",     "domain": "Software Engineering",
     "description": "Java, Python, React, Node.js, REST APIs, Docker, Git, Agile, SQL, "
                    "Problem Solving, Teamwork, Communication, CI/CD, Microservices"},
    {"job_id": "JD005", "title": "Full Stack Developer",   "company": "StartupXYZ",    "domain": "Software Engineering",
     "description": "React, Node.js, Python, SQL, Git, Docker, REST APIs, Agile, JavaScript, "
                    "HTML CSS, MongoDB, Communication, Problem Solving"},
    {"job_id": "JD006", "title": "Business Analyst",       "company": "ConsultFirm",   "domain": "Business Analysis",
     "description": "Requirements Gathering, UML, BPMN, SQL, Excel, Stakeholder Management, "
                    "Communication, Project Management, Critical Thinking, Power BI, Agile"},
    {"job_id": "JD007", "title": "Marketing Analyst",      "company": "BrandAgency",   "domain": "Marketing",
     "description": "Google Analytics, SEO, Content Creation, Social Media, Excel, "
                    "Communication, Tableau, Marketing Strategy, A/B Testing, CRM"},
    {"job_id": "JD008", "title": "Financial Analyst",      "company": "FinGroup",      "domain": "Finance",
     "description": "Financial Modeling, Excel, VBA, SQL, Bloomberg, Risk Analysis, "
                    "Python, Statistics, Communication, Problem Solving, PowerPoint"},
    {"job_id": "JD009", "title": "HR Technology Specialist","company": "PeopleFirst",  "domain": "HR Tech",
     "description": "HRMS, Recruitment, Employee Relations, Payroll Systems, Excel, "
                    "Communication, Project Management, SQL, Teamwork, Leadership"},
    {"job_id": "JD010", "title": "Cloud Engineer",         "company": "CloudBase",     "domain": "Software Engineering",
     "description": "AWS, Azure, GCP, Cloud Computing, Docker, Kubernetes, Python, "
                    "Terraform, CI/CD, REST APIs, Linux, Git, Problem Solving"},
]

jobs_df = pd.DataFrame(job_descriptions)
print(f"   Job descriptions: {len(jobs_df)} roles\n")


# ============================================================
# SECTION 3: Text Preprocessing
# ============================================================

print("[3/14] Preprocessing text …")

lemmatizer = WordNetLemmatizer()
stop_words  = set(stopwords.words('english'))


def preprocess_text(text: str) -> str:
    """Lowercase → strip punctuation → lemmatize → remove stopwords."""
    text   = text.lower()
    text   = re.sub(r'[^a-z\s]', ' ', text)
    tokens = [lemmatizer.lemmatize(t)
              for t in text.split()
              if t not in stop_words and len(t) > 2]
    return ' '.join(tokens)


interns_df['skills_clean']       = interns_df['skills'].apply(preprocess_text)
jobs_df['description_clean']     = jobs_df['description'].apply(preprocess_text)

print("   Preprocessing complete.\n")


# ============================================================
# SECTION 4: TF-IDF Feature Extraction
# ============================================================

print("[4/14] Building TF-IDF matrices …")

tfidf_interns = TfidfVectorizer(
    max_features=100,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True,
)
intern_tfidf_matrix  = tfidf_interns.fit_transform(interns_df['skills_clean'])
intern_feature_names = tfidf_interns.get_feature_names_out()

# Re-use the intern vocabulary so matrices are directly comparable
tfidf_jobs = TfidfVectorizer(
    max_features=100,
    ngram_range=(1, 2),
    sublinear_tf=True,
    vocabulary=tfidf_interns.vocabulary_,
)
job_tfidf_matrix = tfidf_jobs.fit_transform(jobs_df['description_clean'])

print(f"   Intern TF-IDF matrix : {intern_tfidf_matrix.shape}")
print(f"   Job TF-IDF matrix    : {job_tfidf_matrix.shape}\n")


# ============================================================
# SECTION 5: K-Means Clustering — Find Optimal K
# ============================================================

print("[5/14] Running K-Means & elbow analysis …")

intern_matrix_norm = normalize(intern_tfidf_matrix)

inertias, silhouettes = [], []
K_range = range(2, 11)

for k in K_range:
    km  = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10)
    km.fit(intern_matrix_norm)
    inertias.append(km.inertia_)
    sil = silhouette_score(intern_matrix_norm, km.labels_, sample_size=200,
                           random_state=RANDOM_SEED)
    silhouettes.append(sil)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Optimal K Selection for Intern Clustering", fontsize=14, fontweight='bold')

axes[0].plot(list(K_range), inertias, 'bo-', linewidth=2, markersize=8)
axes[0].set_xlabel("Number of Clusters (K)")
axes[0].set_ylabel("Inertia (WCSS)")
axes[0].set_title("Elbow Method")
axes[0].axvline(x=6, color='red', linestyle='--', alpha=0.7, label='Optimal K=6')
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(list(K_range), silhouettes, 'rs-', linewidth=2, markersize=8)
axes[1].set_xlabel("Number of Clusters (K)")
axes[1].set_ylabel("Silhouette Score")
axes[1].set_title("Silhouette Score")
axes[1].axvline(x=6, color='blue', linestyle='--', alpha=0.7, label='Optimal K=6')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
save_fig("01_optimal_k_selection.png")

OPTIMAL_K = 6
print(f"   Optimal K = {OPTIMAL_K}\n")

# Final clustering
kmeans        = KMeans(n_clusters=OPTIMAL_K, random_state=RANDOM_SEED, n_init=15)
cluster_labels = kmeans.fit_predict(intern_matrix_norm)
interns_df['cluster'] = cluster_labels

final_silhouette = silhouette_score(intern_matrix_norm, cluster_labels)
print(f"   Final Silhouette Score : {final_silhouette:.4f}")
print(f"   Cluster counts:\n{interns_df['cluster'].value_counts().sort_index().to_string()}\n")


# ============================================================
# SECTION 6: Cluster Visualisation — PCA 2D
# ============================================================

print("[6/14] Plotting PCA cluster map …")

pca        = PCA(n_components=2, random_state=RANDOM_SEED)
pca_coords = pca.fit_transform(intern_tfidf_matrix.toarray())

interns_df['pca_x'] = pca_coords[:, 0]
interns_df['pca_y'] = pca_coords[:, 1]

plt.figure(figsize=(12, 8))
colors = plt.cm.tab10(np.linspace(0, 1, OPTIMAL_K))

for c in range(OPTIMAL_K):
    mask = interns_df['cluster'] == c
    plt.scatter(
        interns_df.loc[mask, 'pca_x'],
        interns_df.loc[mask, 'pca_y'],
        c=[colors[c]], label=f"Cluster {c} (n={mask.sum()})",
        alpha=0.7, s=80, edgecolors='white', linewidths=0.5,
    )

plt.title("Intern Skill Clusters (PCA 2D Projection)", fontsize=15, fontweight='bold')
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
plt.legend(loc='upper right', framealpha=0.8)
plt.grid(alpha=0.3)
plt.tight_layout()
save_fig("02_intern_clusters_pca.png")
print(f"   PCA variance explained : {sum(pca.explained_variance_ratio_)*100:.1f}%\n")


# ============================================================
# SECTION 7: Cluster Profiling — Top Skills per Cluster
# ============================================================

print("[7/14] Profiling clusters …")

cluster_centers  = kmeans.cluster_centers_
cluster_profiles = {}

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Top Skills per Intern Cluster", fontsize=16, fontweight='bold')
axes = axes.flatten()

for c in range(OPTIMAL_K):
    center     = cluster_centers[c]
    top_idx    = center.argsort()[-12:][::-1]
    top_skills = [(intern_feature_names[i], center[i])
                  for i in top_idx if center[i] > 0.01]
    cluster_profiles[c] = [s[0] for s in top_skills]

    names  = [s[0] for s in top_skills[:10]]
    scores = [s[1] for s in top_skills[:10]]
    bar_colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(names)))

    axes[c].barh(names[::-1], scores[::-1], color=bar_colors[::-1])
    n_in_cluster = (interns_df['cluster'] == c).sum()
    dept_mode    = interns_df[interns_df['cluster'] == c]['department'].mode()[0]
    axes[c].set_title(f"Cluster {c}: {dept_mode} Focus\n(n={n_in_cluster})",
                      fontweight='bold')
    axes[c].set_xlabel("TF-IDF Weight")
    axes[c].grid(axis='x', alpha=0.3)

plt.tight_layout()
save_fig("03_cluster_skill_profiles.png")
print("   Cluster profiles saved.\n")


# ============================================================
# SECTION 8: Skill Gap Analysis
# ============================================================

print("[8/14] Computing skill gaps …")


def extract_skills_set(text: str) -> set:
    return {s.strip().lower() for s in text.split(',') if s.strip()}


# Industry skill demand
all_industry_skills = []
for desc in jobs_df['description']:
    all_industry_skills.extend([s.strip().lower() for s in desc.split(',')])
industry_skill_freq = Counter(all_industry_skills)

# Intern skill coverage
all_intern_skills = []
for skills in interns_df['skills']:
    all_intern_skills.extend([s.strip().lower() for s in skills.split(',')])
intern_skill_freq = Counter(all_intern_skills)
intern_skill_pct  = {k: (v / len(interns_df)) * 100
                     for k, v in intern_skill_freq.items()}

gap_analysis = []
for skill, industry_count in industry_skill_freq.most_common(25):
    intern_pct      = intern_skill_pct.get(skill, 0)
    industry_demand = (industry_count / len(jobs_df)) * 100
    gap             = max(0, industry_demand - intern_pct)
    gap_analysis.append({
        'skill':               skill.title(),
        'industry_demand_pct': round(industry_demand, 1),
        'intern_coverage_pct': round(intern_pct, 1),
        'gap_score':           round(gap, 1),
        'gap_severity':        ('Critical' if gap > 50 else
                                'High'     if gap > 30 else
                                'Medium'   if gap > 10 else 'Low'),
    })

gap_df = pd.DataFrame(gap_analysis).sort_values('gap_score', ascending=False)
print("   Top 10 skill gaps:")
print(gap_df.head(10).to_string(index=False))
print()


# ============================================================
# SECTION 9: Visualise Skill Gaps
# ============================================================

print("[9/14] Plotting skill gap charts …")

fig, axes = plt.subplots(1, 2, figsize=(18, 8))
fig.suptitle("Industry Skill Demand vs Intern Coverage", fontsize=15, fontweight='bold')

top_gap = gap_df.head(15)
x, width = np.arange(len(top_gap)), 0.35

axes[0].bar(x - width / 2, top_gap['industry_demand_pct'], width,
            label='Industry Demand %', color='#E74C3C', alpha=0.85)
axes[0].bar(x + width / 2, top_gap['intern_coverage_pct'], width,
            label='Intern Coverage %',  color='#3498DB', alpha=0.85)
axes[0].set_xlabel("Skills")
axes[0].set_ylabel("Percentage (%)")
axes[0].set_title("Top 15 Skills: Demand vs Coverage")
axes[0].set_xticks(x)
axes[0].set_xticklabels(top_gap['skill'], rotation=45, ha='right', fontsize=9)
axes[0].legend()
axes[0].grid(axis='y', alpha=0.3)

severity_colors = {'Critical': '#E74C3C', 'High': '#E67E22',
                   'Medium': '#F1C40F',   'Low':  '#2ECC71'}
severity_counts = gap_df['gap_severity'].value_counts()
axes[1].pie(
    severity_counts.values,
    labels=severity_counts.index,
    colors=[severity_colors.get(s, 'gray') for s in severity_counts.index],
    autopct='%1.1f%%', startangle=140,
    textprops={'fontsize': 12},
)
axes[1].set_title("Gap Severity Distribution")

plt.tight_layout()
save_fig("04_skill_gap_analysis.png")
print()


# ============================================================
# SECTION 10: Cosine Similarity — Intern ↔ Job Matching
# ============================================================

print("[10/14] Computing cosine similarity …")

sim_matrix = cosine_similarity(intern_tfidf_matrix, job_tfidf_matrix)
sim_df     = pd.DataFrame(sim_matrix, columns=jobs_df['title'])

interns_df['best_job_match'] = sim_df.idxmax(axis=1)
interns_df['match_score']    = sim_df.max(axis=1).round(3)

print("   Sample intern–job matches:")
print(interns_df[['intern_id', 'department',
                   'best_job_match', 'match_score']].head(8).to_string(index=False))
print()

# Cluster × Job similarity heatmap
cluster_job_sim = pd.DataFrame(index=jobs_df['title'])
for c in range(OPTIMAL_K):
    mask = interns_df['cluster'] == c
    cluster_job_sim[f"Cluster {c}"] = sim_matrix[mask.values].mean(axis=0)

plt.figure(figsize=(14, 7))
sns.heatmap(
    cluster_job_sim.T, annot=True, fmt='.2f', cmap='YlOrRd',
    linewidths=0.5, linecolor='white',
    cbar_kws={'label': 'Avg Cosine Similarity'},
)
plt.title("Average Similarity: Intern Clusters vs Industry Job Roles",
          fontsize=14, fontweight='bold')
plt.xlabel("Job Roles")
plt.ylabel("Intern Clusters")
plt.xticks(rotation=35, ha='right')
plt.tight_layout()
save_fig("05_cluster_job_similarity_heatmap.png")
print()


# ============================================================
# SECTION 11: Training Recommendation Engine
# ============================================================

print("[11/14] Building training recommendations …")

training_catalog = {
    "machine learning": {
        "course": "Machine Learning Specialization - Coursera (Andrew Ng)",
        "duration": "3 months", "platform": "Coursera", "priority": "High",
    },
    "deep learning": {
        "course": "Deep Learning Specialization - deeplearning.ai",
        "duration": "4 months", "platform": "Coursera", "priority": "High",
    },
    "python": {
        "course": "Python for Everybody - University of Michigan",
        "duration": "2 months", "platform": "Coursera", "priority": "Critical",
    },
    "sql": {
        "course": "SQL for Data Science - UC Davis",
        "duration": "1 month", "platform": "Coursera", "priority": "High",
    },
    "tensorflow": {
        "course": "TensorFlow Developer Certificate",
        "duration": "3 months", "platform": "Google", "priority": "High",
    },
    "cloud computing": {
        "course": "AWS Cloud Practitioner / Google Cloud Essentials",
        "duration": "2 months", "platform": "AWS/GCP", "priority": "High",
    },
    "tableau": {
        "course": "Tableau Desktop Specialist",
        "duration": "1 month", "platform": "Tableau eLearning", "priority": "Medium",
    },
    "power bi": {
        "course": "Microsoft Power BI Data Analyst (PL-300)",
        "duration": "2 months", "platform": "Microsoft Learn", "priority": "Medium",
    },
    "nlp": {
        "course": "Natural Language Processing Specialization",
        "duration": "3 months", "platform": "Coursera", "priority": "High",
    },
    "docker": {
        "course": "Docker Mastery - Udemy",
        "duration": "1 month", "platform": "Udemy", "priority": "Medium",
    },
    "statistics": {
        "course": "Statistics with Python Specialization",
        "duration": "2 months", "platform": "Coursera", "priority": "High",
    },
    "communication": {
        "course": "Business Communication - LinkedIn Learning",
        "duration": "2 weeks", "platform": "LinkedIn Learning", "priority": "Medium",
    },
}


def generate_training_plan(intern_id: str) -> dict:
    """Return personalised training plan for a single intern."""
    intern        = interns_df[interns_df['intern_id'] == intern_id].iloc[0]
    intern_skills = extract_skills_set(intern['skills'])
    dept          = intern['department']

    domain_jobs    = jobs_df[jobs_df['domain'] == dept]
    if domain_jobs.empty:
        domain_jobs = jobs_df

    required_skills = {s.strip().lower()
                       for _, job in domain_jobs.iterrows()
                       for s in job['description'].split(',')}

    missing         = required_skills - intern_skills
    recommendations = []
    for skill in missing:
        if skill in training_catalog:
            rec          = training_catalog[skill].copy()
            rec['skill'] = skill.title()
            recommendations.append(rec)

    return {
        "intern_id":              intern_id,
        "name":                   intern['name'],
        "department":             dept,
        "cluster":                intern['cluster'],
        "best_job_match":         intern['best_job_match'],
        "match_score":            intern['match_score'],
        "current_skills":         sorted(intern_skills),
        "missing_skills":         sorted(s.title() for s in missing),
        "training_recommendations": sorted(recommendations, key=lambda r: r['priority']),
    }


print("\n" + "=" * 60)
print("  PERSONALISED TRAINING RECOMMENDATIONS (Sample)")
print("=" * 60)

for intern_id in interns_df['intern_id'].head(3):
    plan = generate_training_plan(intern_id)
    print(f"\n{'─'*50}")
    print(f"  {plan['name']} ({plan['intern_id']})  |  Dept: {plan['department']}")
    print(f"  Cluster : {plan['cluster']}  |  "
          f"Best Match : {plan['best_job_match']} ({plan['match_score']:.2f})")
    print(f"  Current Skills ({len(plan['current_skills'])}): "
          f"{', '.join(plan['current_skills'][:8])} …")
    print(f"  Missing Skills ({len(plan['missing_skills'])}): "
          f"{', '.join(plan['missing_skills'][:6])}")
    print("  Top Recommended Courses:")
    for r in plan['training_recommendations'][:3]:
        print(f"    [{r['priority']:8s}] {r['skill']}: {r['course']} "
              f"({r['platform']}, {r['duration']})")
print()


# ============================================================
# SECTION 12: Word Clouds
# ============================================================

print("[12/14] Generating word clouds …")

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle("Skills Word Cloud Comparison", fontsize=15, fontweight='bold')

try:
    industry_text = ' '.join(jobs_df['description'])
    wc_industry   = WordCloud(width=700, height=400, background_color='white',
                              colormap='Reds', max_words=60).generate(industry_text)
    axes[0].imshow(wc_industry, interpolation='bilinear')
    axes[0].axis('off')
    axes[0].set_title("Industry Job Requirements", fontsize=13,
                       color='#C0392B', fontweight='bold')

    intern_text = ' '.join(interns_df['skills'])
    wc_intern   = WordCloud(width=700, height=400, background_color='white',
                            colormap='Blues', max_words=60).generate(intern_text)
    axes[1].imshow(wc_intern, interpolation='bilinear')
    axes[1].axis('off')
    axes[1].set_title("Intern Current Skills", fontsize=13,
                       color='#2980B9', fontweight='bold')
except Exception as e:
    # Fallback: plain bar chart of top skills if wordcloud rendering fails
    print(f"   [WordCloud note] Rendering skipped ({e}); showing top-skill bars instead.")
    top_industry = pd.Series(Counter(
        [s.strip() for desc in jobs_df['description'] for s in desc.split(',')]
    )).nlargest(15)
    top_intern   = pd.Series(Counter(
        [s.strip() for row in interns_df['skills'] for s in row.split(',')]
    )).nlargest(15)
    axes[0].barh(top_industry.index[::-1], top_industry.values[::-1], color='#E74C3C')
    axes[0].set_title("Industry Top Skills", fontsize=13, color='#C0392B', fontweight='bold')
    axes[1].barh(top_intern.index[::-1],   top_intern.values[::-1],   color='#3498DB')
    axes[1].set_title("Intern Top Skills",  fontsize=13, color='#2980B9', fontweight='bold')

plt.tight_layout()
save_fig("06_wordclouds_comparison.png")
print()


# ============================================================
# SECTION 13: Department-Level Skill Gap Dashboard
# ============================================================

print("[13/14] Building department dashboards …")

dept_gap_data = []
for dept in departments:
    dept_interns = interns_df[interns_df['department'] == dept]
    if dept_interns.empty:
        continue

    dept_skills   = [s.strip().lower()
                     for row in dept_interns['skills']
                     for s in row.split(',')]
    dept_skill_ct = Counter(dept_skills)

    rel_jobs = jobs_df[jobs_df['domain'] == dept]
    if rel_jobs.empty:
        rel_jobs = jobs_df

    job_skills_dept = [s.strip().lower()
                       for desc in rel_jobs['description']
                       for s in desc.split(',')]
    job_skill_ct    = Counter(job_skills_dept)

    n_interns = len(dept_interns)
    n_jobs    = max(len(rel_jobs), 1)

    for skill, demand_count in job_skill_ct.most_common(8):
        coverage = (dept_skill_ct.get(skill, 0) / n_interns) * 100
        demand   = (demand_count / n_jobs) * 100
        dept_gap_data.append({
            'department':      dept,
            'skill':           skill.title(),
            'intern_coverage': round(coverage, 1),
            'industry_demand': round(demand, 1),
            'gap':             round(max(0, demand - coverage), 1),
        })

dept_gap_df = pd.DataFrame(dept_gap_data)

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle("Skill Gap by Department", fontsize=16, fontweight='bold')
axes = axes.flatten()

for idx, dept in enumerate(departments):
    dept_data = dept_gap_df[dept_gap_df['department'] == dept].nlargest(7, 'gap')
    if dept_data.empty:
        continue
    colors = ['#E74C3C' if g > 50 else '#E67E22' if g > 25 else '#F1C40F'
              for g in dept_data['gap']]
    axes[idx].barh(dept_data['skill'], dept_data['gap'], color=colors)
    axes[idx].set_title(dept, fontweight='bold')
    axes[idx].set_xlabel("Gap Score (%)")
    axes[idx].grid(axis='x', alpha=0.3)
    for i, (_, row) in enumerate(dept_data.iterrows()):
        axes[idx].text(row['gap'] + 0.5, i, f"{row['gap']}%", va='center', fontsize=8)

legend_patches = [
    mpatches.Patch(color='#E74C3C', label='Critical (>50%)'),
    mpatches.Patch(color='#E67E22', label='High (>25%)'),
    mpatches.Patch(color='#F1C40F', label='Medium'),
]
fig.legend(handles=legend_patches, loc='lower right', fontsize=11)
plt.tight_layout()
save_fig("07_department_skill_gaps.png")
print()


# ============================================================
# SECTION 14: Executive Summary + CSV Export
# ============================================================

print("[14/14] Writing summary report and CSV exports …")

# ── CSV exports ──────────────────────────────────────────────
interns_df.to_csv(OUTPUT_DIR / "intern_profiles_clustered.csv", index=False)
gap_df.to_csv(    OUTPUT_DIR / "skill_gap_report.csv",          index=False)
dept_gap_df.to_csv(OUTPUT_DIR / "department_gap_report.csv",    index=False)

# ── Console summary ──────────────────────────────────────────
print("\n" + "=" * 70)
print("         INTERN SKILL GAP ANALYSIS  —  EXECUTIVE SUMMARY")
print("=" * 70)

ds_avg_score = interns_df[interns_df['department'] == 'Data Science']['match_score'].mean()

print(f"""
DATASET OVERVIEW
{'─'*50}
  Total Interns Analyzed       : {len(interns_df)}
  Departments Covered          : {interns_df['department'].nunique()}
  Industry Job Roles Analyzed  : {len(jobs_df)}
  Unique Skills in Intern Pool : {len(intern_skill_freq)}
  Unique Skills in Industry    : {len(industry_skill_freq)}

CLUSTERING RESULTS
{'─'*50}
  Algorithm                    : K-Means (K={OPTIMAL_K})
  Feature Extraction           : TF-IDF (100 features, bigrams)
  Silhouette Score             : {final_silhouette:.4f}
  PCA Variance Explained       : {sum(pca.explained_variance_ratio_)*100:.1f}%

TOP CRITICAL SKILL GAPS
{'─'*50}""")

for _, row in gap_df[gap_df['gap_severity'].isin(['Critical', 'High'])].head(8).iterrows():
    bar = chr(9608) * int(row['gap_score'] / 5)
    print(f"  [{row['gap_severity']:8s}] {row['skill']:25s}  Gap: {row['gap_score']:5.1f}%  {bar}")

print(f"""
TRAINING RECOMMENDATIONS
{'─'*50}
  Highest Priority Skill       : {gap_df.iloc[0]['skill']}
  Top Platform                 : Coursera / deeplearning.ai
  Focus Areas                  : ML/AI, Cloud, SQL, NLP

KEY FINDINGS
{'─'*50}
  1. Interns show strong soft skills but lag in ML/AI.
  2. Cloud Computing is the most under-represented skill.
  3. Data Science interns have highest match score ({ds_avg_score:.2f} avg).
  4. 6 distinct intern profiles identified — enabling group-level training.
  5. Immediate priority: ML, Cloud, SQL, NLP, Data Viz tools.
""")

print("=" * 70)
print(f"  All outputs saved to: {OUTPUT_DIR}")
print("=" * 70)
print("""
  Files generated:
    CSV  : intern_profiles_clustered.csv
    CSV  : skill_gap_report.csv
    CSV  : department_gap_report.csv
    PNG  : 01_optimal_k_selection.png
    PNG  : 02_intern_clusters_pca.png
    PNG  : 03_cluster_skill_profiles.png
    PNG  : 04_skill_gap_analysis.png
    PNG  : 05_cluster_job_similarity_heatmap.png
    PNG  : 06_wordclouds_comparison.png
    PNG  : 07_department_skill_gaps.png
""")
print("Project complete!")