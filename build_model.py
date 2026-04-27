"""
Restaurant Recommendation System - Model Builder
Run this script FIRST to generate the restaurant.pkl file
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ─── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, '..', 'Dataset', 'zomato.csv')
STATIC_DIR   = os.path.join(BASE_DIR, 'static')
PKL_PATH     = os.path.join(BASE_DIR, 'restaurant.pkl')

os.makedirs(STATIC_DIR, exist_ok=True)

# ─── 1. Load Data ─────────────────────────────────────────────────────────────
print("Loading dataset...")
df = pd.read_csv(DATASET_PATH)
print(f"  Loaded {len(df)} restaurants | Columns: {list(df.columns)}")

# ─── 2. EDA Summary ───────────────────────────────────────────────────────────
print("\n── EDA Summary ──")
print(df[['rate', 'votes', 'approx_cost(for two people)']].describe().round(2))

# ─── 3. Visualisation ─────────────────────────────────────────────────────────
print("\nGenerating visualisations...")

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
sns.histplot(df['rate'], bins=15, color='#FF6B35', kde=True)
plt.title('Distribution of Restaurant Ratings', fontsize=13, fontweight='bold')
plt.xlabel('Rating'); plt.ylabel('Count')

plt.subplot(1, 2, 2)
top_loc = df['location'].value_counts().head(8)
sns.barplot(x=top_loc.values, y=top_loc.index, palette='YlOrRd')
plt.title('Top Restaurant Locations', fontsize=13, fontweight='bold')
plt.xlabel('Number of Restaurants')

plt.tight_layout()
plt.savefig(os.path.join(STATIC_DIR, 'plot1.png'), dpi=100, bbox_inches='tight')
plt.close()

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
rtypes = df['rest_type'].value_counts().head(6)
colors = sns.color_palette('Set2', len(rtypes))
plt.pie(rtypes.values, labels=rtypes.index, colors=colors,
        autopct='%1.1f%%', startangle=90)
plt.title('Restaurant Types', fontsize=13, fontweight='bold')

plt.subplot(1, 2, 2)
plt.scatter(df['votes'], df['rate'], alpha=0.6,
            color='#FF6B35', edgecolors='#8B2500', linewidth=0.5)
plt.title('Votes vs Rating', fontsize=13, fontweight='bold')
plt.xlabel('Number of Votes'); plt.ylabel('Rating')

plt.tight_layout()
plt.savefig(os.path.join(STATIC_DIR, 'plot2.png'), dpi=100, bbox_inches='tight')
plt.close()
print("  Saved plot1.png & plot2.png")

# ─── 4. Content-Based Filtering ───────────────────────────────────────────────
print("\nBuilding TF-IDF model...")

df = df.dropna(subset=['cuisines']).reset_index(drop=True)

df['combined_features'] = (
    df['cuisines'].fillna('') + ' ' +
    df['rest_type'].fillna('') + ' ' +
    df['location'].fillna('') + ' ' +
    df['listed_in(type)'].fillna('')
)

tfidf   = TfidfVectorizer(stop_words='english')
tfidf_m = tfidf.fit_transform(df['combined_features'])
cos_sim = cosine_similarity(tfidf_m, tfidf_m)
indices = pd.Series(df.index, index=df['name']).drop_duplicates()

print(f"  TF-IDF matrix: {tfidf_m.shape} | Cosine sim: {cos_sim.shape}")

# ─── 5. Save Model ────────────────────────────────────────────────────────────
with open(PKL_PATH, 'wb') as f:
    pickle.dump({'df': df, 'cosine_sim': cos_sim, 'indices': indices}, f)

print(f"\n✓ Model saved → {PKL_PATH}")
print(f"✓ Total restaurants in model: {len(df)}")
print("\nAvailable restaurants:")
for name in sorted(df['name'].unique()):
    print(f"  • {name}")
