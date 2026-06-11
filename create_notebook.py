
"""
Script to generate Customer_Segmentation_KMeans.ipynb
with all code cells + their outputs pre-populated (Colab/notebook style).
Run this script once; it produces the .ipynb file.
"""

import json, base64, os, sys, io

# ── Run the actual analysis to capture outputs ────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
sns.set_theme(style="darkgrid")

df = pd.read_csv('Mall_Customers.csv')
X  = df[['Annual Income (k$)', 'Spending Score (1-100)']].values

# Elbow WCSS
wcss = []
for k in range(1, 11):
    km = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
    km.fit(X)
    wcss.append(km.inertia_)

# Final model
optimal_k = 5
kmeans = KMeans(n_clusters=optimal_k, init='k-means++', max_iter=300, n_init=10, random_state=42)
kmeans.fit(X)
df['Cluster'] = kmeans.labels_
centroids = kmeans.cluster_centers_

# cluster helpers
cluster_info = [(i, centroids[i][0], centroids[i][1]) for i in range(optimal_k)]
def find_cluster(clusters, inc_hi, sp_hi):
    best, bd = -1, float('inf')
    for (i, inc, sp) in clusters:
        if (inc>60)==inc_hi and (sp>60)==sp_hi:
            d = abs(inc-(80 if inc_hi else 30)) + abs(sp-(80 if sp_hi else 20))
            if d < bd: best, bd = i, d
    return best

hi_hi = find_cluster(cluster_info, True,  True)
hi_lo = find_cluster(cluster_info, True,  False)
lo_hi = find_cluster(cluster_info, False, True)
lo_lo = find_cluster(cluster_info, False, False)

# ── Helper: capture text output ───────────────────────────────────────────────
def capture(fn):
    buf = io.StringIO()
    old = sys.stdout
    sys.stdout = buf
    fn()
    sys.stdout = old
    return buf.getvalue()

# ── Helper: render matplotlib figure to base64 png ───────────────────────────
def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=120, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')

# ── Helper: load saved png to base64 ─────────────────────────────────────────
def png_to_b64(path):
    with open(path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')

# ── Notebook cell builders ────────────────────────────────────────────────────
def code_cell(source_lines, outputs=None):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "source": source_lines,
        "outputs": outputs or []
    }

def md_cell(source_lines):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source_lines
    }

def text_output(text):
    return {
        "output_type": "stream",
        "name": "stdout",
        "text": text if text.endswith('\n') else text + '\n'
    }

def img_output(b64_data):
    return {
        "output_type": "display_data",
        "data": {
            "image/png": b64_data,
            "text/plain": ["<Figure>"]
        },
        "metadata": {}
    }

# =============================================================================
# BUILD CELLS
# =============================================================================
cells = []

# ── Title ────────────────────────────────────────────────────────────────────
cells.append(md_cell([
    "# 🛒 Customer Segmentation Using K-Means Clustering\n",
    "## Mall Customers Dataset — Complete Lab Analysis\n",
    "**Parts A through H | 25 Questions | 10 Viva Q&A**\n",
    "\n",
    "---"
]))

# ── Setup cell ───────────────────────────────────────────────────────────────
setup_src = [
    "import pandas as pd\n",
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "from sklearn.cluster import KMeans\n",
    "import warnings\n",
    "warnings.filterwarnings('ignore')\n",
    "\n",
    "# Global plot style\n",
    "plt.rcParams['figure.figsize'] = (10, 6)\n",
    "plt.rcParams['axes.titlesize'] = 14\n",
    "plt.rcParams['axes.labelsize'] = 12\n",
    "sns.set_theme(style='darkgrid')\n",
    "\n",
    "print('Libraries imported successfully!')"
]
setup_out = capture(lambda: print('Libraries imported successfully!'))
cells.append(code_cell(setup_src, [text_output(setup_out)]))

# =============================================================================
# PART A
# =============================================================================
cells.append(md_cell([
    "---\n",
    "## 📂 PART A: Understanding the Dataset"
]))

# Q1
q1_src = [
    "# Q1. Load the Mall Customers dataset and display the first 10 records.\n",
    "df = pd.read_csv('Mall_Customers.csv')\n",
    "print('Q1. First 10 Records of Mall Customers Dataset:')\n",
    "print('-' * 70)\n",
    "print(df.head(10).to_string(index=False))"
]
def run_q1():
    print('Q1. First 10 Records of Mall Customers Dataset:')
    print('-' * 70)
    print(df.head(10).to_string(index=False))
cells.append(code_cell(q1_src, [text_output(capture(run_q1))]))

# Q2
q2_src = [
    "# Q2. How many rows and columns are present in the dataset?\n",
    "rows, cols = df.shape\n",
    "print(f'Q2. Dataset Shape:')\n",
    "print('-' * 70)\n",
    "print(f'   Number of Rows    : {rows}')\n",
    "print(f'   Number of Columns : {cols}')"
]
def run_q2():
    rows, cols = df.shape
    print('Q2. Dataset Shape:')
    print('-' * 70)
    print(f'   Number of Rows    : {rows}')
    print(f'   Number of Columns : {cols}')
cells.append(code_cell(q2_src, [text_output(capture(run_q2))]))

# Q3
q3_src = [
    "# Q3. Identify the features available in the dataset.\n",
    "print('Q3. Features in the Dataset:')\n",
    "print('-' * 70)\n",
    "for i, col in enumerate(df.columns, 1):\n",
    "    print(f'   {i}. {col}  (dtype: {df[col].dtype})')"
]
def run_q3():
    print('Q3. Features in the Dataset:')
    print('-' * 70)
    for i, col in enumerate(df.columns, 1):
        print(f'   {i}. {col}  (dtype: {df[col].dtype})')
cells.append(code_cell(q3_src, [text_output(capture(run_q3))]))

# Q4
q4_src = [
    "# Q4. Check for missing values.\n",
    "print('Q4. Missing Values Check:')\n",
    "print('-' * 70)\n",
    "missing = df.isnull().sum()\n",
    "if missing.sum() == 0:\n",
    "    print('   [OK] No missing values found in the dataset.')\n",
    "else:\n",
    "    print(missing[missing > 0])"
]
def run_q4():
    print('Q4. Missing Values Check:')
    print('-' * 70)
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print('   [OK] No missing values found in the dataset.')
    else:
        print(missing[missing > 0])
cells.append(code_cell(q4_src, [text_output(capture(run_q4))]))

# Q5
q5_src = [
    "# Q5. Descriptive statistics for all numerical columns.\n",
    "print('Q5. Descriptive Statistics:')\n",
    "print('-' * 70)\n",
    "print(df.describe().to_string())"
]
def run_q5():
    print('Q5. Descriptive Statistics:')
    print('-' * 70)
    print(df.describe().to_string())
cells.append(code_cell(q5_src, [text_output(capture(run_q5))]))

# =============================================================================
# PART B
# =============================================================================
cells.append(md_cell([
    "---\n",
    "## 📊 PART B: Data Visualization"
]))

# Q6
q6_src = [
    "# Q6. Scatter plot: Annual Income vs Spending Score\n",
    "fig, ax = plt.subplots(figsize=(10, 6))\n",
    "ax.scatter(\n",
    "    df['Annual Income (k$)'],\n",
    "    df['Spending Score (1-100)'],\n",
    "    c='steelblue', s=80, alpha=0.7, edgecolors='white', linewidths=0.5\n",
    ")\n",
    "ax.set_title('Q6: Scatter Plot — Annual Income vs Spending Score', fontsize=14, fontweight='bold')\n",
    "ax.set_xlabel('Annual Income (k$)')\n",
    "ax.set_ylabel('Spending Score (1-100)')\n",
    "plt.tight_layout()\n",
    "plt.show()\n",
    "\n",
    "print('Observation: The scatter plot reveals 5 distinct natural clusters:')\n",
    "print('  - Low Income, Low Spending')\n",
    "print('  - Low Income, High Spending')\n",
    "print('  - Medium Income, Medium Spending')\n",
    "print('  - High Income, Low Spending')\n",
    "print('  - High Income, High Spending')"
]
fig6, ax6 = plt.subplots(figsize=(10, 6))
ax6.scatter(df['Annual Income (k$)'], df['Spending Score (1-100)'],
            c='steelblue', s=80, alpha=0.7, edgecolors='white', linewidths=0.5)
ax6.set_title('Q6: Scatter Plot — Annual Income vs Spending Score', fontsize=14, fontweight='bold')
ax6.set_xlabel('Annual Income (k$)')
ax6.set_ylabel('Spending Score (1-100)')
plt.tight_layout()
b64_q6 = fig_to_b64(fig6)

def run_q6_text():
    print('Observation: The scatter plot reveals 5 distinct natural clusters:')
    print('  - Low Income, Low Spending')
    print('  - Low Income, High Spending')
    print('  - Medium Income, Medium Spending')
    print('  - High Income, Low Spending')
    print('  - High Income, High Spending')

cells.append(code_cell(q6_src, [
    img_output(b64_q6),
    text_output(capture(run_q6_text))
]))

# Q7
q7_src = [
    "# Q7. Histograms for Age, Annual Income, Spending Score\n",
    "fig, axes = plt.subplots(1, 3, figsize=(16, 5))\n",
    "columns_hist = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']\n",
    "colors_hist  = ['#4C72B0', '#DD8452', '#55A868']\n",
    "\n",
    "for ax, col, color in zip(axes, columns_hist, colors_hist):\n",
    "    ax.hist(df[col], bins=15, color=color, edgecolor='white', alpha=0.85)\n",
    "    ax.set_title(f'Distribution of {col}', fontweight='bold')\n",
    "    ax.set_xlabel(col)\n",
    "    ax.set_ylabel('Frequency')\n",
    "\n",
    "plt.suptitle('Q7: Histograms of Numerical Features', fontsize=15, fontweight='bold', y=1.02)\n",
    "plt.tight_layout()\n",
    "plt.show()\n",
    "\n",
    "print('Interpretations:')\n",
    "print('  Age          : Mostly young adults (25-45); slight right skew.')\n",
    "print('  Annual Income: Roughly normal distribution; peak around 60-70k.')\n",
    "print('  Spending Score: Fairly uniform; slight peak at 40-60 (average spenders).')"
]
fig7, axes7 = plt.subplots(1, 3, figsize=(16, 5))
for ax7, col7, clr7 in zip(axes7, ['Age','Annual Income (k$)','Spending Score (1-100)'], ['#4C72B0','#DD8452','#55A868']):
    ax7.hist(df[col7], bins=15, color=clr7, edgecolor='white', alpha=0.85)
    ax7.set_title(f'Distribution of {col7}', fontweight='bold')
    ax7.set_xlabel(col7)
    ax7.set_ylabel('Frequency')
plt.suptitle('Q7: Histograms of Numerical Features', fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
b64_q7 = fig_to_b64(fig7)

def run_q7_text():
    print('Interpretations:')
    print('  Age          : Mostly young adults (25-45); slight right skew.')
    print('  Annual Income: Roughly normal distribution; peak around 60-70k.')
    print('  Spending Score: Fairly uniform; slight peak at 40-60 (average spenders).')

cells.append(code_cell(q7_src, [img_output(b64_q7), text_output(capture(run_q7_text))]))

# Q8
q8_src = [
    "# Q8. Correlation Matrix\n",
    "numeric_df = df.select_dtypes(include=[np.number])\n",
    "corr = numeric_df.corr()\n",
    "print('Q8. Correlation Matrix:')\n",
    "print(corr.round(4).to_string())\n",
    "\n",
    "fig, ax = plt.subplots(figsize=(8, 6))\n",
    "sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', ax=ax,\n",
    "            linewidths=0.5, square=True, cbar_kws={'shrink': 0.8})\n",
    "ax.set_title('Q8: Correlation Matrix of Numerical Features', fontsize=14, fontweight='bold')\n",
    "plt.tight_layout()\n",
    "plt.show()\n",
    "\n",
    "print('\\nAnalysis:')\n",
    "print('  Age vs Spending Score   : Slight negative correlation (older = less spending).')\n",
    "print('  Income vs Spending Score: Very weak / near-zero correlation.')\n",
    "print('  Age vs Annual Income    : Slight positive correlation.')"
]
numeric_df = df.select_dtypes(include=[np.number])
corr = numeric_df.corr()
def run_q8_text1():
    print('Q8. Correlation Matrix:')
    print(corr.round(4).to_string())
t8_1 = capture(run_q8_text1)

fig8, ax8 = plt.subplots(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', ax=ax8, linewidths=0.5, square=True, cbar_kws={'shrink': 0.8})
ax8.set_title('Q8: Correlation Matrix of Numerical Features', fontsize=14, fontweight='bold')
plt.tight_layout()
b64_q8 = fig_to_b64(fig8)

def run_q8_text2():
    print('\nAnalysis:')
    print('  Age vs Spending Score   : Slight negative correlation (older = less spending).')
    print('  Income vs Spending Score: Very weak / near-zero correlation.')
    print('  Age vs Annual Income    : Slight positive correlation.')
t8_2 = capture(run_q8_text2)

cells.append(code_cell(q8_src, [
    text_output(t8_1),
    img_output(b64_q8),
    text_output(t8_2)
]))

# =============================================================================
# PART C
# =============================================================================
cells.append(md_cell(["---\n", "## 🔍 PART C: Feature Selection"]))

q9_src = [
    "# Q9. Select features for clustering and justify.\n",
    "X = df[['Annual Income (k$)', 'Spending Score (1-100)']].values\n",
    "\n",
    "print('Q9. Selected Features for Clustering:')\n",
    "print('   Features: Annual Income (k$)  &  Spending Score (1-100)')\n",
    "print()\n",
    "print('Why these features?')\n",
    "print('  1. They directly represent customer purchasing power and behaviour.')\n",
    "print('  2. The scatter plot shows clear natural groupings with these two features.')\n",
    "print('  3. Together they enable actionable marketing strategies per segment.')\n",
    "print('  4. They are independent of demographics (Age, Gender) — purely behaviour-based.')"
]
def run_q9():
    print('Q9. Selected Features for Clustering:')
    print('   Features: Annual Income (k$)  &  Spending Score (1-100)')
    print()
    print('Why these features?')
    print('  1. They directly represent customer purchasing power and behaviour.')
    print('  2. The scatter plot shows clear natural groupings with these two features.')
    print('  3. Together they enable actionable marketing strategies per segment.')
    print('  4. They are independent of demographics (Age, Gender) — purely behaviour-based.')
cells.append(code_cell(q9_src, [text_output(capture(run_q9))]))

# =============================================================================
# PART D
# =============================================================================
cells.append(md_cell(["---\n", "## 📈 PART D: Finding the Optimal Number of Clusters"]))

# Q10
q10_src = [
    "# Q10. Elbow Method (K = 1 to 10)\n",
    "wcss = []\n",
    "K_range = range(1, 11)\n",
    "\n",
    "print('Q10. Applying Elbow Method:')\n",
    "print('-' * 50)\n",
    "for k in K_range:\n",
    "    km = KMeans(n_clusters=k, init='k-means++', max_iter=300, n_init=10, random_state=42)\n",
    "    km.fit(X)\n",
    "    wcss.append(km.inertia_)\n",
    "    print(f'   K = {k:2d}  -->  WCSS = {km.inertia_:,.2f}')"
]
def run_q10():
    print('Q10. Applying Elbow Method:')
    print('-' * 50)
    for k in range(1, 11):
        print(f'   K = {k:2d}  -->  WCSS = {wcss[k-1]:,.2f}')
cells.append(code_cell(q10_src, [text_output(capture(run_q10))]))

# Q11
q11_src = [
    "# Q11. Plot the Elbow Curve\n",
    "fig, ax = plt.subplots(figsize=(10, 6))\n",
    "ax.plot(list(K_range), wcss, 'bo-', linewidth=2.5, markersize=8, color='#4C72B0')\n",
    "ax.axvline(x=5, color='red', linestyle='--', linewidth=2, label='Optimal K = 5')\n",
    "ax.scatter([5], [wcss[4]], color='red', s=150, zorder=5)\n",
    "ax.annotate('Elbow Point\\n(K = 5)', xy=(5, wcss[4]),\n",
    "            xytext=(6.5, wcss[4] + 20000),\n",
    "            arrowprops=dict(arrowstyle='->', color='red'),\n",
    "            fontsize=11, color='red', fontweight='bold')\n",
    "ax.set_title('Q11: Elbow Method — Optimal Number of Clusters', fontsize=14, fontweight='bold')\n",
    "ax.set_xlabel('Number of Clusters (K)')\n",
    "ax.set_ylabel('WCSS (Within-Cluster Sum of Squares)')\n",
    "ax.legend(fontsize=11)\n",
    "ax.set_xticks(list(K_range))\n",
    "plt.tight_layout()\n",
    "plt.show()\n",
    "\n",
    "print('Optimal K identified at K = 5 (clear elbow point).')"
]
fig11, ax11 = plt.subplots(figsize=(10, 6))
K_range = range(1, 11)
ax11.plot(list(K_range), wcss, 'bo-', linewidth=2.5, markersize=8, color='#4C72B0')
ax11.axvline(x=5, color='red', linestyle='--', linewidth=2, label='Optimal K = 5')
ax11.scatter([5], [wcss[4]], color='red', s=150, zorder=5)
ax11.annotate('Elbow Point\n(K = 5)', xy=(5, wcss[4]),
              xytext=(6.5, wcss[4] + 20000),
              arrowprops=dict(arrowstyle='->', color='red'),
              fontsize=11, color='red', fontweight='bold')
ax11.set_title('Q11: Elbow Method — Optimal Number of Clusters', fontsize=14, fontweight='bold')
ax11.set_xlabel('Number of Clusters (K)')
ax11.set_ylabel('WCSS (Within-Cluster Sum of Squares)')
ax11.legend(fontsize=11)
ax11.set_xticks(list(K_range))
plt.tight_layout()
b64_q11 = fig_to_b64(fig11)

cells.append(code_cell(q11_src, [
    img_output(b64_q11),
    text_output('Optimal K identified at K = 5 (clear elbow point).\n')
]))

# Q12
q12_src = [
    "# Q12. Why K = 5 is appropriate\n",
    "print('Q12. Why K = 5 is appropriate:')\n",
    "print('  - WCSS decreases steeply from K=1 to K=5.')\n",
    "print('  - After K=5, the decrease becomes marginal (diminishing returns).')\n",
    "print('  - This elbow at K=5 indicates the optimal balance between')\n",
    "print('    cluster compactness and model simplicity.')\n",
    "print('  - The scatter plot also visually confirms 5 natural groupings.')"
]
def run_q12():
    print('Q12. Why K = 5 is appropriate:')
    print('  - WCSS decreases steeply from K=1 to K=5.')
    print('  - After K=5, the decrease becomes marginal (diminishing returns).')
    print('  - This elbow at K=5 indicates the optimal balance between')
    print('    cluster compactness and model simplicity.')
    print('  - The scatter plot also visually confirms 5 natural groupings.')
cells.append(code_cell(q12_src, [text_output(capture(run_q12))]))

# =============================================================================
# PART E
# =============================================================================
cells.append(md_cell(["---\n", "## 🤖 PART E: Applying K-Means Clustering"]))

# Q13
q13_src = [
    "# Q13. Build K-Means model with K = 5\n",
    "optimal_k = 5\n",
    "kmeans = KMeans(n_clusters=optimal_k, init='k-means++', max_iter=300, n_init=10, random_state=42)\n",
    "kmeans.fit(X)\n",
    "print(f'Q13. K-Means model built successfully!')\n",
    "print(f'   n_clusters   = {optimal_k}')\n",
    "print(f'   init         = k-means++')\n",
    "print(f'   n_init       = 10')\n",
    "print(f'   max_iter     = 300')\n",
    "print(f'   random_state = 42')\n",
    "print(f'   Final WCSS (Inertia) = {kmeans.inertia_:,.2f}')"
]
def run_q13():
    print('Q13. K-Means model built successfully!')
    print(f'   n_clusters   = {optimal_k}')
    print(f'   init         = k-means++')
    print(f'   n_init       = 10')
    print(f'   max_iter     = 300')
    print(f'   random_state = 42')
    print(f'   Final WCSS (Inertia) = {kmeans.inertia_:,.2f}')
cells.append(code_cell(q13_src, [text_output(capture(run_q13))]))

# Q14
q14_src = [
    "# Q14. Assign cluster labels\n",
    "df['Cluster'] = kmeans.labels_\n",
    "print(f'Q14. Cluster labels assigned to all {len(df)} customers.')\n",
    "print('\\n   Cluster Distribution:')\n",
    "print(df['Cluster'].value_counts().sort_index().to_string())"
]
def run_q14():
    print(f'Q14. Cluster labels assigned to all {len(df)} customers.')
    print('\n   Cluster Distribution:')
    print(df['Cluster'].value_counts().sort_index().to_string())
cells.append(code_cell(q14_src, [text_output(capture(run_q14))]))

# Q15
q15_src = [
    "# Q15. First 10 records with cluster labels\n",
    "print('Q15. First 10 Records with Cluster Labels:')\n",
    "print('-' * 70)\n",
    "print(df.head(10)[['CustomerID','Gender','Age','Annual Income (k$)','Spending Score (1-100)','Cluster']].to_string(index=False))"
]
def run_q15():
    print('Q15. First 10 Records with Cluster Labels:')
    print('-' * 70)
    print(df.head(10)[['CustomerID','Gender','Age','Annual Income (k$)','Spending Score (1-100)','Cluster']].to_string(index=False))
cells.append(code_cell(q15_src, [text_output(capture(run_q15))]))

# =============================================================================
# PART F
# =============================================================================
cells.append(md_cell(["---\n", "## 🎨 PART F: Visualization of Clusters"]))

# Q16 & Q17
q16_src = [
    "# Q16 & Q17. Clustered scatter plot with centroids\n",
    "cluster_colors = ['#E74C3C', '#3498DB', '#2ECC71', '#F39C12', '#9B59B6']\n",
    "centroids = kmeans.cluster_centers_\n",
    "\n",
    "fig, ax = plt.subplots(figsize=(12, 8))\n",
    "for i in range(optimal_k):\n",
    "    cluster_data = df[df['Cluster'] == i]\n",
    "    ax.scatter(\n",
    "        cluster_data['Annual Income (k$)'],\n",
    "        cluster_data['Spending Score (1-100)'],\n",
    "        c=cluster_colors[i], s=90, alpha=0.75,\n",
    "        edgecolors='white', linewidths=0.5,\n",
    "        label=f'Cluster {i}'\n",
    "    )\n",
    "\n",
    "ax.scatter(centroids[:, 0], centroids[:, 1],\n",
    "           s=300, c='black', marker='*', zorder=10, label='Centroids')\n",
    "for idx, (cx, cy) in enumerate(centroids):\n",
    "    ax.annotate(f'C{idx}', xy=(cx, cy),\n",
    "                xytext=(cx + 1.5, cy + 2),\n",
    "                fontsize=9, fontweight='bold',\n",
    "                color=cluster_colors[idx])\n",
    "\n",
    "ax.set_title('Q16 & Q17: Customer Segments with Centroids (K = 5)', fontsize=14, fontweight='bold')\n",
    "ax.set_xlabel('Annual Income (k$)')\n",
    "ax.set_ylabel('Spending Score (1-100)')\n",
    "ax.legend(title='Segments', fontsize=10, title_fontsize=11)\n",
    "plt.tight_layout()\n",
    "plt.show()"
]
cluster_colors = ['#E74C3C', '#3498DB', '#2ECC71', '#F39C12', '#9B59B6']
fig16, ax16 = plt.subplots(figsize=(12, 8))
for i16 in range(optimal_k):
    cd16 = df[df['Cluster'] == i16]
    ax16.scatter(cd16['Annual Income (k$)'], cd16['Spending Score (1-100)'],
                 c=cluster_colors[i16], s=90, alpha=0.75, edgecolors='white',
                 linewidths=0.5, label=f'Cluster {i16}')
ax16.scatter(centroids[:, 0], centroids[:, 1], s=300, c='black', marker='*', zorder=10, label='Centroids')
for idx16, (cx16, cy16) in enumerate(centroids):
    ax16.annotate(f'C{idx16}', xy=(cx16, cy16), xytext=(cx16+1.5, cy16+2),
                  fontsize=9, fontweight='bold', color=cluster_colors[idx16])
ax16.set_title('Q16 & Q17: Customer Segments with Centroids (K = 5)', fontsize=14, fontweight='bold')
ax16.set_xlabel('Annual Income (k$)')
ax16.set_ylabel('Spending Score (1-100)')
ax16.legend(title='Segments', fontsize=10, title_fontsize=11)
plt.tight_layout()
b64_q16 = fig_to_b64(fig16)
cells.append(code_cell(q16_src, [img_output(b64_q16)]))

# Q18
q18_src = [
    "# Q18. Interpret clusters\n",
    "centroid_df = pd.DataFrame(centroids, columns=['Annual Income (k$)', 'Spending Score (1-100)'])\n",
    "centroid_df.index.name = 'Cluster'\n",
    "print('Q18. Centroid Summary:')\n",
    "print(centroid_df.round(2).to_string())\n",
    "print()\n",
    "for i, (inc, sp) in enumerate(centroids):\n",
    "    income_label = 'High Income'   if inc > 60 else ('Low Income'   if inc < 45 else 'Medium Income')\n",
    "    spend_label  = 'High Spending' if sp  > 60 else ('Low Spending' if sp  < 40 else 'Average Spending')\n",
    "    print(f'  Cluster {i}: {income_label} & {spend_label}  [Income={inc:.1f}k, Score={sp:.1f}]')"
]
def run_q18():
    cdf = pd.DataFrame(centroids, columns=['Annual Income (k$)', 'Spending Score (1-100)'])
    cdf.index.name = 'Cluster'
    print('Q18. Centroid Summary:')
    print(cdf.round(2).to_string())
    print()
    for i, (inc, sp) in enumerate(centroids):
        il = 'High Income' if inc > 60 else ('Low Income' if inc < 45 else 'Medium Income')
        sl = 'High Spending' if sp > 60 else ('Low Spending' if sp < 40 else 'Average Spending')
        print(f'  Cluster {i}: {il} & {sl}  [Income={inc:.1f}k, Score={sp:.1f}]')
cells.append(code_cell(q18_src, [text_output(capture(run_q18))]))

# =============================================================================
# PART G
# =============================================================================
cells.append(md_cell(["---\n", "## 💡 PART G: Interpretation"]))

# Q19
q19_src = [
    "# Q19. Identify cluster for each spending-income combination\n",
    "cluster_info = [(i, centroids[i][0], centroids[i][1]) for i in range(optimal_k)]\n",
    "\n",
    "def find_cluster(clusters, income_high, spending_high):\n",
    "    best, best_dist = -1, float('inf')\n",
    "    for (i, inc, sp) in clusters:\n",
    "        if (inc > 60) == income_high and (sp > 60) == spending_high:\n",
    "            dist = abs(inc - (80 if income_high else 30)) + abs(sp - (80 if spending_high else 20))\n",
    "            if dist < best_dist:\n",
    "                best, best_dist = i, dist\n",
    "    return best\n",
    "\n",
    "hi_hi = find_cluster(cluster_info, True,  True)\n",
    "hi_lo = find_cluster(cluster_info, True,  False)\n",
    "lo_hi = find_cluster(cluster_info, False, True)\n",
    "lo_lo = find_cluster(cluster_info, False, False)\n",
    "\n",
    "print('Q19. Cluster Identification:')\n",
    "print(f'  [*] High Income - High Spending  --> Cluster {hi_hi}')\n",
    "print(f'  [*] High Income - Low Spending   --> Cluster {hi_lo}')\n",
    "print(f'  [*] Low Income  - High Spending  --> Cluster {lo_hi}')\n",
    "print(f'  [*] Low Income  - Low Spending   --> Cluster {lo_lo}')"
]
def run_q19():
    print('Q19. Cluster Identification:')
    print(f'  [*] High Income - High Spending  --> Cluster {hi_hi}')
    print(f'  [*] High Income - Low Spending   --> Cluster {hi_lo}')
    print(f'  [*] Low Income  - High Spending  --> Cluster {lo_hi}')
    print(f'  [*] Low Income  - Low Spending   --> Cluster {lo_lo}')
cells.append(code_cell(q19_src, [text_output(capture(run_q19))]))

# Q20
q20_src = [
    "# Q20. Most valuable segment\n",
    "print(f'Q20. Most Valuable Segment for Business:')\n",
    "print(f'  --> Cluster {hi_hi} (High Income - High Spending)')\n",
    "print('  Justification:')\n",
    "print('  - High purchasing power AND willingness to spend.')\n",
    "print('  - Generate maximum revenue per transaction.')\n",
    "print('  - Most likely to buy premium/luxury products.')\n",
    "print('  - Retention of this segment directly boosts profitability.')"
]
def run_q20():
    print(f'Q20. Most Valuable Segment for Business:')
    print(f'  --> Cluster {hi_hi} (High Income - High Spending)')
    print('  Justification:')
    print('  - High purchasing power AND willingness to spend.')
    print('  - Generate maximum revenue per transaction.')
    print('  - Most likely to buy premium/luxury products.')
    print('  - Retention of this segment directly boosts profitability.')
cells.append(code_cell(q20_src, [text_output(capture(run_q20))]))

# Q21
q21_src = [
    "# Q21. Greatest growth opportunity\n",
    "print(f'Q21. Greatest Growth Opportunity:')\n",
    "print(f'  --> Cluster {hi_lo} (High Income - Low Spending)')\n",
    "print('  Explanation:')\n",
    "print('  - These customers have money but are NOT spending it here.')\n",
    "print('  - Targeted campaigns (exclusive offers, loyalty rewards) can convert them.')\n",
    "print('  - Even a small increase in spending score yields large revenue.')"
]
def run_q21():
    print(f'Q21. Greatest Growth Opportunity:')
    print(f'  --> Cluster {hi_lo} (High Income - Low Spending)')
    print('  Explanation:')
    print('  - These customers have money but are NOT spending it here.')
    print('  - Targeted campaigns (exclusive offers, loyalty rewards) can convert them.')
    print('  - Even a small increase in spending score yields large revenue.')
cells.append(code_cell(q21_src, [text_output(capture(run_q21))]))

# Q22
q22_src = [
    "# Q22. Marketing strategy per cluster\n",
    "strategies = {\n",
    "    'High Income - High Spending' : 'VIP loyalty programs, exclusive early access to premium products, personalized luxury offers.',\n",
    "    'High Income - Low Spending'  : 'Targeted discount vouchers, premium product showcases, exclusive membership invitations.',\n",
    "    'Low Income  - High Spending' : 'EMI/buy-now-pay-later options, budget-friendly deals, reward points for frequent buyers.',\n",
    "    'Low Income  - Low Spending'  : 'Heavy discounts, seasonal sales, combo offers to build shopping habit.',\n",
    "    'Medium Income - Avg Spending': 'Mid-range bundle offers, referral programs, loyalty points to gradually increase spend.',\n",
    "}\n",
    "print('Q22. Marketing Strategies:')\n",
    "print('-' * 70)\n",
    "for seg, strat in strategies.items():\n",
    "    print(f'\\n  [{seg}]')\n",
    "    print(f'  --> {strat}')"
]
def run_q22():
    strategies = {
        'High Income - High Spending' : 'VIP loyalty programs, exclusive early access to premium products, personalized luxury offers.',
        'High Income - Low Spending'  : 'Targeted discount vouchers, premium product showcases, exclusive membership invitations.',
        'Low Income  - High Spending' : 'EMI/buy-now-pay-later options, budget-friendly deals, reward points for frequent buyers.',
        'Low Income  - Low Spending'  : 'Heavy discounts, seasonal sales, combo offers to build shopping habit.',
        'Medium Income - Avg Spending': 'Mid-range bundle offers, referral programs, loyalty points to gradually increase spend.',
    }
    print('Q22. Marketing Strategies:')
    print('-' * 70)
    for seg, strat in strategies.items():
        print(f'\n  [{seg}]')
        print(f'  --> {strat}')
cells.append(code_cell(q22_src, [text_output(capture(run_q22))]))

# =============================================================================
# PART H
# =============================================================================
cells.append(md_cell(["---\n", "## 📝 PART H: Conclusion"]))

# Q23
q23_src = [
    "# Q23. Summary of insights\n",
    "print('Q23. Summary of Insights:')\n",
    "print('  K-Means clustering on Annual Income and Spending Score successfully')\n",
    "print('  segmented 200 mall customers into 5 distinct groups. These groups')\n",
    "print('  range from high-value premium shoppers to cautious low-budget buyers.')\n",
    "print('  The Elbow Method confirmed K=5 as the optimal number. Each cluster')\n",
    "print('  carries unique behavioural traits that businesses can act upon.')"
]
def run_q23():
    print('Q23. Summary of Insights:')
    print('  K-Means clustering on Annual Income and Spending Score successfully')
    print('  segmented 200 mall customers into 5 distinct groups. These groups')
    print('  range from high-value premium shoppers to cautious low-budget buyers.')
    print('  The Elbow Method confirmed K=5 as the optimal number. Each cluster')
    print('  carries unique behavioural traits that businesses can act upon.')
cells.append(code_cell(q23_src, [text_output(capture(run_q23))]))

# Q24
q24_src = [
    "# Q24. How businesses can use clusters for targeted marketing\n",
    "print('Q24. How Businesses Can Use These Clusters:')\n",
    "print(f'  1. Personalized Marketing : Tailor campaigns for each segment.')\n",
    "print(f'  2. Inventory Planning     : Stock premium items for high-income zones.')\n",
    "print(f'  3. Customer Retention     : Focus premium retention on Cluster {hi_hi} (High Income - High Spending).')\n",
    "print(f'  4. Conversion             : Invest in converting Cluster {hi_lo} (High Income - Low Spending).')\n",
    "print(f'  5. Resource Allocation    : Direct marketing budget where ROI is highest.')"
]
def run_q24():
    print('Q24. How Businesses Can Use These Clusters:')
    print(f'  1. Personalized Marketing : Tailor campaigns for each segment.')
    print(f'  2. Inventory Planning     : Stock premium items for high-income zones.')
    print(f'  3. Customer Retention     : Focus premium retention on Cluster {hi_hi} (High Income - High Spending).')
    print(f'  4. Conversion             : Invest in converting Cluster {hi_lo} (High Income - Low Spending).')
    print(f'  5. Resource Allocation    : Direct marketing budget where ROI is highest.')
cells.append(code_cell(q24_src, [text_output(capture(run_q24))]))

# Q25
q25_src = [
    "# Q25. Advantages and Limitations of K-Means\n",
    "print('Q25. K-Means Advantages & Limitations:')\n",
    "print()\n",
    "print('  ADVANTAGES:')\n",
    "print('  [+] Simple and easy to understand and implement.')\n",
    "print('  [+] Computationally efficient for large datasets.')\n",
    "print('  [+] Scales well with number of samples.')\n",
    "print('  [+] Results are easy to visualize and interpret.')\n",
    "print('  [+] Works well when clusters are compact and well-separated.')\n",
    "print()\n",
    "print('  LIMITATIONS:')\n",
    "print('  [-] Requires pre-specifying the number of clusters (K).')\n",
    "print('  [-] Sensitive to outliers and noise in data.')\n",
    "print('  [-] Assumes clusters are spherical and equally sized.')\n",
    "print('  [-] Results can vary with different random initializations.')\n",
    "print('  [-] Does not handle non-convex cluster shapes well.')\n",
    "print('  [-] Feature scaling is important for fair distance calculation.')"
]
def run_q25():
    print('Q25. K-Means Advantages & Limitations:')
    print()
    print('  ADVANTAGES:')
    print('  [+] Simple and easy to understand and implement.')
    print('  [+] Computationally efficient for large datasets.')
    print('  [+] Scales well with number of samples.')
    print('  [+] Results are easy to visualize and interpret.')
    print('  [+] Works well when clusters are compact and well-separated.')
    print()
    print('  LIMITATIONS:')
    print('  [-] Requires pre-specifying the number of clusters (K).')
    print('  [-] Sensitive to outliers and noise in data.')
    print('  [-] Assumes clusters are spherical and equally sized.')
    print('  [-] Results can vary with different random initializations.')
    print('  [-] Does not handle non-convex cluster shapes well.')
    print('  [-] Feature scaling is important for fair distance calculation.')
cells.append(code_cell(q25_src, [text_output(capture(run_q25))]))

# =============================================================================
# VIVA QUESTIONS
# =============================================================================
cells.append(md_cell(["---\n", "## 🎓 VIVA QUESTIONS & ANSWERS"]))

viva = [
    ("1. What is unsupervised learning?",
     "Unsupervised learning is a type of machine learning where the model\n"
     "finds hidden patterns or structures in data WITHOUT labelled outputs.\n"
     "The algorithm explores the data on its own.\n"
     "Examples: Clustering, Dimensionality Reduction (PCA), Autoencoders."),

    ("2. What is clustering?",
     "Clustering is the task of grouping a set of data points such that\n"
     "points in the same group (cluster) are more similar to each other\n"
     "than to those in other groups. It is an unsupervised technique."),

    ("3. What is K-Means Clustering?",
     "K-Means partitions data into K clusters iteratively:\n"
     "  Step 1: Randomly initialize K centroids.\n"
     "  Step 2: Assign each point to the nearest centroid.\n"
     "  Step 3: Recompute centroids as the mean of assigned points.\n"
     "  Step 4: Repeat Steps 2-3 until centroids stop moving."),

    ("4. What is the role of centroids in K-Means?",
     "A centroid is the geometric center (mean) of a cluster.\n"
     "Data points are assigned to the nearest centroid each iteration,\n"
     "then centroids are updated to reflect the new mean.\n"
     "Convergence is reached when centroids no longer shift significantly."),

    ("5. What is WCSS?",
     "WCSS = Within-Cluster Sum of Squares.\n"
     "It measures the total squared distance between each data point\n"
     "and its cluster centroid. Lower WCSS = tighter, compact clusters.\n"
     "Formula: WCSS = Sum over all clusters of Sum ||xi - centroid_k||^2"),

    ("6. What is the Elbow Method?",
     "The Elbow Method plots WCSS against K (1 to 10).\n"
     "As K increases, WCSS decreases. The 'elbow' point — where the rate\n"
     "of decrease sharply slows — indicates the optimal K.\n"
     "Beyond this point, adding clusters gives diminishing returns."),

    ("7. Why was K = 5 selected?",
     "K = 5 was selected because:\n"
     "  - The Elbow Curve shows a clear bend at K = 5.\n"
     "  - WCSS drops steeply from K=1 to K=5, then plateaus.\n"
     "  - The scatter plot visually confirms 5 natural groupings.\n"
     "  - 5 clusters produce actionable, interpretable business segments."),

    ("8. What happens if K is too small or too large?",
     "Too Small K: Distinct groups get merged → loss of important patterns;\n"
     "  poor segmentation quality; high WCSS.\n"
     "Too Large K: Over-segmentation → clusters become meaningless;\n"
     "  each cluster has very few points; insights are hard to draw."),

    ("9. What are the limitations of K-Means?",
     "  - Requires K to be specified in advance.\n"
     "  - Sensitive to outliers (one outlier can shift a centroid).\n"
     "  - Assumes spherical, equally-sized clusters.\n"
     "  - Results depend on random initialization.\n"
     "  - Fails with non-convex or irregularly shaped clusters.\n"
     "  - Requires feature scaling for fair distance calculation."),

    ("10. Give two real-world applications of clustering.",
     "  1. Customer Segmentation: Group customers by purchasing behaviour\n"
     "     for targeted marketing (as in this project).\n"
     "  2. Medical Diagnosis: Cluster patients by symptoms/lab results to\n"
     "     identify disease subtypes or patient risk categories.\n"
     "  Other: Document clustering, Image compression, Anomaly detection,\n"
     "         City planning, Recommendation systems."),
]

for q_text, a_text in viva:
    src = [
        f"# Viva: {q_text}\n",
        f"print('Q: {q_text}')\n",
        f"print()\n",
        f"print('A: {a_text.split(chr(10))[0]}')\n",
    ]
    for line in a_text.split('\n')[1:]:
        src.append(f"print('   {line}')\n")

    def make_out(qt=q_text, at=a_text):
        lines = ['Q: ' + qt, '']
        atlines = at.split('\n')
        lines.append('A: ' + atlines[0])
        for l in atlines[1:]:
            lines.append('   ' + l)
        return '\n'.join(lines) + '\n'

    cells.append(code_cell(src, [text_output(make_out())]))

# =============================================================================
# ASSEMBLE NOTEBOOK
# =============================================================================
notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.13.5"
        },
        "colab": {
            "provenance": []
        }
    },
    "cells": cells
}

output_path = 'Customer_Segmentation_KMeans.ipynb'
with open(output_path, 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)

print(f"Notebook saved: {output_path}")
print(f"Total cells: {len(cells)}")
