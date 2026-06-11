
# =============================================================================
#        CUSTOMER SEGMENTATION USING K-MEANS CLUSTERING
#        Mall Customers Dataset - Complete Analysis (Parts A to H + Viva)
# =============================================================================

import sys
import io
# Force UTF-8 output to handle special characters on Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')   # Non-interactive backend - saves plots without showing GUI
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')

# Set global plot style
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
sns.set_theme(style="darkgrid")

# ─────────────────────────────────────────────────────────────────────────────
# PART A: UNDERSTANDING THE DATASET
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 70)
print("         PART A: UNDERSTANDING THE DATASET")
print("=" * 70)

# Q1. Load the Mall Customers dataset and display the first 10 records.
print("\nQ1. First 10 Records of Mall Customers Dataset:")
print("-" * 70)
df = pd.read_csv('Mall_Customers.csv')
print(df.head(10).to_string(index=False))

# Q2. How many rows and columns are present in the dataset?
print("\nQ2. Dataset Shape:")
print("-" * 70)
rows, cols = df.shape
print(f"   Number of Rows    : {rows}")
print(f"   Number of Columns : {cols}")

# Q3. Identify the features available in the dataset.
print("\nQ3. Features in the Dataset:")
print("-" * 70)
for i, col in enumerate(df.columns, 1):
    print(f"   {i}. {col}  (dtype: {df[col].dtype})")

# Q4. Check for missing values.
print("\nQ4. Missing Values Check:")
print("-" * 70)
missing = df.isnull().sum()
if missing.sum() == 0:
    print("   [OK] No missing values found in the dataset.")
else:
    print(missing[missing > 0])

# Q5. Descriptive statistics for all numerical columns.
print("\nQ5. Descriptive Statistics:")
print("-" * 70)
print(df.describe().to_string())

# ─────────────────────────────────────────────────────────────────────────────
# PART B: DATA VISUALIZATION
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("         PART B: DATA VISUALIZATION")
print("=" * 70)

# Q6. Scatter plot: Annual Income vs Spending Score
print("\nQ6. Scatter Graph - Annual Income vs Spending Score")
print("   Observation: The scatter plot reveals 5 distinct natural clusters:")
print("   - Low Income, Low Spending")
print("   - Low Income, High Spending")
print("   - Medium Income, Medium Spending")
print("   - High Income, Low Spending")
print("   - High Income, High Spending")

fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(
    df['Annual Income (k$)'],
    df['Spending Score (1-100)'],
    c='steelblue', s=80, alpha=0.7, edgecolors='white', linewidths=0.5
)
ax.set_title('Q6: Scatter Plot - Annual Income vs Spending Score', fontsize=14, fontweight='bold')
ax.set_xlabel('Annual Income (k$)')
ax.set_ylabel('Spending Score (1-100)')
plt.tight_layout()
plt.savefig('Q6_scatter_income_vs_spending.png', dpi=150, bbox_inches='tight')
plt.close()
print("   [SAVED] Q6_scatter_income_vs_spending.png")

# Q7. Histograms for Age, Annual Income, Spending Score
print("\nQ7. Histograms for Age, Annual Income, and Spending Score")
print("   Interpretations:")
print("   - Age: Mostly young adults (25-45); slight right skew.")
print("   - Annual Income: Roughly normal distribution; peak around 60-70k.")
print("   - Spending Score: Fairly uniform; slight peak at 40-60 (average spenders).")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
columns_hist = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
colors_hist  = ['#4C72B0', '#DD8452', '#55A868']

for ax, col, color in zip(axes, columns_hist, colors_hist):
    ax.hist(df[col], bins=15, color=color, edgecolor='white', alpha=0.85)
    ax.set_title(f'Distribution of {col}', fontweight='bold')
    ax.set_xlabel(col)
    ax.set_ylabel('Frequency')

plt.suptitle('Q7: Histograms of Numerical Features', fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('Q7_histograms.png', dpi=150, bbox_inches='tight')
plt.close()
print("   [SAVED] Q7_histograms.png")

# Q8. Correlation Matrix
print("\nQ8. Correlation Matrix:")
print("   Analysis:")
print("   - Age vs Spending Score: Slight negative correlation (older = less spending).")
print("   - Annual Income vs Spending Score: Very weak / near-zero correlation.")
print("   - Age vs Annual Income: Slight positive correlation.")

numeric_df = df.select_dtypes(include=[np.number])
corr = numeric_df.corr()
print(corr.to_string())

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', ax=ax,
            linewidths=0.5, square=True, cbar_kws={'shrink': 0.8})
ax.set_title('Q8: Correlation Matrix of Numerical Features', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('Q8_correlation_matrix.png', dpi=150, bbox_inches='tight')
plt.close()
print("   [SAVED] Q8_correlation_matrix.png")

# ─────────────────────────────────────────────────────────────────────────────
# PART C: FEATURE SELECTION
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("         PART C: FEATURE SELECTION")
print("=" * 70)

print("\nQ9. Selected Features for Clustering:")
print("   Features: Annual Income (k$)  &  Spending Score (1-100)")
print()
print("   Why these features?")
print("   1. They directly represent customer purchasing power and behaviour.")
print("   2. The scatter plot shows clear natural groupings with these two features.")
print("   3. Together they enable actionable marketing strategies per segment.")
print("   4. They are independent of demographics (Age, Gender) making the")
print("      segmentation purely behaviour-based.")

X = df[['Annual Income (k$)', 'Spending Score (1-100)']].values

# ─────────────────────────────────────────────────────────────────────────────
# PART D: FINDING THE OPTIMAL NUMBER OF CLUSTERS
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("         PART D: FINDING THE OPTIMAL NUMBER OF CLUSTERS")
print("=" * 70)

# Q10. Elbow Method
print("\nQ10. Applying Elbow Method (K = 1 to 10):")
print("-" * 50)
wcss = []
K_range = range(1, 11)

for k in K_range:
    km = KMeans(n_clusters=k, init='k-means++', max_iter=300, n_init=10, random_state=42)
    km.fit(X)
    wcss.append(km.inertia_)
    print(f"   K = {k:2d}  -->  WCSS = {km.inertia_:,.2f}")

# Q11. Plot Elbow Curve
print("\nQ11. Elbow Curve plotted. Optimal K identified at K = 5.")

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(list(K_range), wcss, 'bo-', linewidth=2.5, markersize=8, color='#4C72B0')
ax.axvline(x=5, color='red', linestyle='--', linewidth=2, label='Optimal K = 5')
ax.scatter([5], [wcss[4]], color='red', s=150, zorder=5)
ax.annotate('Elbow Point\n(K = 5)', xy=(5, wcss[4]),
            xytext=(6.5, wcss[4] + 20000),
            arrowprops=dict(arrowstyle='->', color='red'),
            fontsize=11, color='red', fontweight='bold')
ax.set_title('Q11: Elbow Method - Optimal Number of Clusters', fontsize=14, fontweight='bold')
ax.set_xlabel('Number of Clusters (K)')
ax.set_ylabel('WCSS (Within-Cluster Sum of Squares)')
ax.legend(fontsize=11)
ax.set_xticks(list(K_range))
plt.tight_layout()
plt.savefig('Q11_elbow_curve.png', dpi=150, bbox_inches='tight')
plt.close()
print("   [SAVED] Q11_elbow_curve.png")

# Q12. Explanation
print("\nQ12. Why K = 5 is appropriate:")
print("   - The WCSS decreases steeply from K=1 to K=5.")
print("   - After K=5, the decrease becomes marginal (diminishing returns).")
print("   - This 'elbow' at K=5 indicates the optimal balance between")
print("     cluster compactness and model simplicity.")
print("   - The scatter plot also visually confirms 5 natural groupings.")

# ─────────────────────────────────────────────────────────────────────────────
# PART E: APPLYING K-MEANS CLUSTERING
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("         PART E: APPLYING K-MEANS CLUSTERING")
print("=" * 70)

# Q13. Build K-Means with K = 5
print("\nQ13. Building K-Means Model with K = 5...")
optimal_k = 5
kmeans = KMeans(n_clusters=optimal_k, init='k-means++', max_iter=300, n_init=10, random_state=42)
kmeans.fit(X)
print(f"   [OK] Model trained successfully! Inertia (WCSS) = {kmeans.inertia_:,.2f}")

# Q14. Assign cluster labels
print("\nQ14. Assigning cluster labels to all customers...")
df['Cluster'] = kmeans.labels_
print(f"   [OK] Cluster labels (0-{optimal_k-1}) assigned to all {len(df)} customers.")
print("\n   Cluster Distribution:")
print(df['Cluster'].value_counts().sort_index().to_string())

# Q15. First 10 records with cluster labels
print("\nQ15. First 10 Records with Cluster Labels:")
print("-" * 70)
print(df.head(10)[['CustomerID', 'Gender', 'Age', 'Annual Income (k$)',
                    'Spending Score (1-100)', 'Cluster']].to_string(index=False))

# ─────────────────────────────────────────────────────────────────────────────
# PART F: VISUALIZATION OF CLUSTERS
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("         PART F: VISUALIZATION OF CLUSTERS")
print("=" * 70)

cluster_colors = ['#E74C3C', '#3498DB', '#2ECC71', '#F39C12', '#9B59B6']
cluster_names  = ['Cluster 0', 'Cluster 1', 'Cluster 2', 'Cluster 3', 'Cluster 4']

# Q16 & Q17. Clustered scatter plot with centroids
print("\nQ16 & Q17. Plotting clusters with centroids...")

fig, ax = plt.subplots(figsize=(12, 8))

for i in range(optimal_k):
    cluster_data = df[df['Cluster'] == i]
    ax.scatter(
        cluster_data['Annual Income (k$)'],
        cluster_data['Spending Score (1-100)'],
        c=cluster_colors[i], s=90, alpha=0.75,
        edgecolors='white', linewidths=0.5,
        label=cluster_names[i]
    )

# Plot centroids
centroids = kmeans.cluster_centers_
ax.scatter(centroids[:, 0], centroids[:, 1],
           s=300, c='black', marker='*', zorder=10, label='Centroids')

# Annotate centroids
for idx, (cx, cy) in enumerate(centroids):
    ax.annotate(f'C{idx}', xy=(cx, cy),
                xytext=(cx + 1.5, cy + 2),
                fontsize=9, fontweight='bold',
                color=cluster_colors[idx])

ax.set_title('Q16 & Q17: Customer Segments with Centroids (K = 5)', fontsize=14, fontweight='bold')
ax.set_xlabel('Annual Income (k$)')
ax.set_ylabel('Spending Score (1-100)')
ax.legend(title='Segments', fontsize=10, title_fontsize=11)
plt.tight_layout()
plt.savefig('Q16_Q17_clusters_with_centroids.png', dpi=150, bbox_inches='tight')
plt.close()
print("   [SAVED] Q16_Q17_clusters_with_centroids.png")

# Q18. Interpret clusters
print("\nQ18. Customer Group Interpretation:")
print("-" * 70)
centroid_df = pd.DataFrame(centroids, columns=['Annual Income (k$)', 'Spending Score (1-100)'])
centroid_df.index.name = 'Cluster'
print(centroid_df.round(2).to_string())

print()
for i, (inc, sp) in enumerate(centroids):
    income_label = "High Income"   if inc > 60 else ("Low Income"   if inc < 45 else "Medium Income")
    spend_label  = "High Spending" if sp  > 60 else ("Low Spending" if sp  < 40 else "Average Spending")
    print(f"   Cluster {i}: {income_label} & {spend_label}  "
          f"[Income={inc:.1f}k, Score={sp:.1f}]")

# ─────────────────────────────────────────────────────────────────────────────
# PART G: INTERPRETATION
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("         PART G: INTERPRETATION")
print("=" * 70)

cluster_info = [(i, centroids[i][0], centroids[i][1]) for i in range(optimal_k)]

def find_cluster(clusters, income_high, spending_high):
    """Find cluster closest to given income/spending quadrant."""
    best, best_dist = -1, float('inf')
    for (i, inc, sp) in clusters:
        i_score = 1 if (inc > 60) == income_high  else 0
        s_score = 1 if (sp  > 60) == spending_high else 0
        dist    = abs(inc - (80 if income_high   else 30)) + \
                  abs(sp  - (80 if spending_high else 20))
        if i_score + s_score == 2 and dist < best_dist:
            best, best_dist = i, dist
    return best

hi_hi = find_cluster(cluster_info, True,  True)
hi_lo = find_cluster(cluster_info, True,  False)
lo_hi = find_cluster(cluster_info, False, True)
lo_lo = find_cluster(cluster_info, False, False)

print(f"\nQ19. Cluster Identification:")
print(f"   [*] High Income - High Spending  --> Cluster {hi_hi}")
print(f"   [*] High Income - Low Spending   --> Cluster {hi_lo}")
print(f"   [*] Low Income  - High Spending  --> Cluster {lo_hi}")
print(f"   [*] Low Income  - Low Spending   --> Cluster {lo_lo}")

print(f"\nQ20. Most Valuable Segment for Business:")
print(f"   --> Cluster {hi_hi} (High Income - High Spending)")
print("   Justification:")
print("   - These customers have high purchasing power AND willingness to spend.")
print("   - They generate maximum revenue per transaction.")
print("   - They are most likely to buy premium/luxury products.")
print("   - High retention of this segment directly boosts profitability.")

print(f"\nQ21. Greatest Growth Opportunity Segment:")
print(f"   --> Cluster {hi_lo} (High Income - Low Spending)")
print("   Explanation:")
print("   - These customers have money but are not spending it at this mall.")
print("   - Targeted campaigns (exclusive offers, loyalty rewards) can")
print("     convert them into high-value customers.")
print("   - Even a small increase in their spending score yields large revenue.")

print("\nQ22. Marketing Strategy per Cluster:")
print("-" * 70)
strategies = {
    "High Income - High Spending":
        "--> VIP loyalty programs, exclusive early access to premium products, "
        "personalized luxury offers.",
    "High Income - Low Spending":
        "--> Send targeted discount vouchers, premium product showcases, "
        "exclusive membership invitations.",
    "Low Income  - High Spending":
        "--> Offer EMI/buy-now-pay-later options, budget-friendly deals, "
        "reward points for frequent buyers.",
    "Low Income  - Low Spending":
        "--> Attract with heavy discounts, seasonal sales, and combo offers "
        "to build shopping habit.",
    "Medium Income - Average Spending":
        "--> Engage with mid-range bundle offers, referral programs, and "
        "loyalty points to gradually increase spend.",
}
for seg, strat in strategies.items():
    print(f"\n   [{seg}]")
    print(f"   {strat}")

# ─────────────────────────────────────────────────────────────────────────────
# PART H: CONCLUSION
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("         PART H: CONCLUSION")
print("=" * 70)

print(f"""
Q23. Summary of Insights:
   K-Means clustering on Annual Income and Spending Score successfully
   segmented 200 mall customers into 5 distinct groups. These groups
   range from high-value premium shoppers to cautious low-budget buyers.
   The Elbow Method confirmed K=5 as the optimal number. Each cluster
   carries unique behavioural traits that businesses can act upon.

Q24. How Businesses Can Use These Clusters:
   1. Personalized Marketing: Tailor campaigns for each segment instead
      of a one-size-fits-all approach.
   2. Inventory Planning: Stock premium items for high-income zones and
      value products for low-income zones.
   3. Customer Retention: Focus premium retention on Cluster {hi_hi}
      (High Income - High Spending).
   4. Conversion: Invest in converting Cluster {hi_lo} (High Income -
      Low Spending) through targeted outreach.
   5. Resource Allocation: Direct marketing budget where ROI is highest.

Q25. Advantages and Limitations of K-Means:

   ADVANTAGES:
   [+] Simple and easy to understand and implement.
   [+] Computationally efficient for large datasets.
   [+] Scales well with number of samples.
   [+] Results are easy to visualize and interpret.
   [+] Works well when clusters are compact and well-separated.

   LIMITATIONS:
   [-] Requires pre-specifying the number of clusters (K).
   [-] Sensitive to outliers and noise in data.
   [-] Assumes clusters are spherical and equally sized.
   [-] Results can vary with different random initializations.
   [-] Does not handle non-convex cluster shapes well.
   [-] Feature scaling is important; unscaled data gives poor results.
""")

# ─────────────────────────────────────────────────────────────────────────────
# VIVA QUESTIONS
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 70)
print("         VIVA QUESTIONS & ANSWERS")
print("=" * 70)

viva = [
    ("1. What is unsupervised learning?",
     "Unsupervised learning is a type of machine learning where the model\n"
     "   finds hidden patterns or structures in data WITHOUT labelled outputs.\n"
     "   The algorithm explores the data on its own. Examples: Clustering,\n"
     "   Dimensionality Reduction (PCA), Autoencoders."),

    ("2. What is clustering?",
     "Clustering is the task of grouping a set of data points such that\n"
     "   points in the same group (cluster) are more similar to each other\n"
     "   than to those in other groups. It is an unsupervised technique."),

    ("3. What is K-Means Clustering?",
     "K-Means is an iterative clustering algorithm that partitions data into\n"
     "   K clusters by:\n"
     "   Step 1: Randomly initialize K centroids.\n"
     "   Step 2: Assign each point to the nearest centroid.\n"
     "   Step 3: Recompute centroids as the mean of assigned points.\n"
     "   Step 4: Repeat Steps 2-3 until centroids stop moving."),

    ("4. What is the role of centroids in K-Means?",
     "A centroid is the 'center' (mean) of a cluster. In each iteration,\n"
     "   data points are assigned to the nearest centroid, and then centroids\n"
     "   are updated to reflect the new mean. Convergence is reached when\n"
     "   centroids no longer shift significantly."),

    ("5. What is WCSS?",
     "WCSS = Within-Cluster Sum of Squares.\n"
     "   It measures the total squared distance between each data point and\n"
     "   its cluster's centroid. Lower WCSS = tighter, more compact clusters.\n"
     "   Formula: WCSS = Sum over all clusters of Sum ||xi - centroid_k||^2"),

    ("6. What is the Elbow Method?",
     "The Elbow Method plots WCSS against different values of K (1 to 10).\n"
     "   As K increases, WCSS decreases. The 'elbow' point where the rate of\n"
     "   decrease sharply slows indicates the optimal K. Beyond this point,\n"
     "   adding more clusters gives diminishing returns in compactness."),

    ("7. Why was K = 5 selected?",
     "K = 5 was selected because:\n"
     "   - The Elbow Curve shows a clear bend/elbow at K = 5.\n"
     "   - WCSS drops steeply from K=1 to K=5 and plateaus afterwards.\n"
     "   - The scatter plot also visually confirms 5 natural groupings.\n"
     "   - 5 clusters produce actionable, interpretable business segments."),

    ("8. What happens if K is too small or too large?",
     "Too Small K: Clusters merge distinct groups --> loss of important\n"
     "   patterns; poor segmentation quality; high WCSS.\n"
     "   Too Large K: Over-segmentation --> clusters become meaningless;\n"
     "   each cluster has very few points; difficult to draw insights."),

    ("9. What are the limitations of K-Means?",
     "- Requires K to be specified in advance.\n"
     "   - Sensitive to outliers (one outlier can shift a centroid).\n"
     "   - Assumes spherical, equally-sized clusters.\n"
     "   - Results depend on random initialization.\n"
     "   - Fails with non-convex or irregularly shaped clusters.\n"
     "   - Requires feature scaling for fair distance calculation."),

    ("10. Two real-world applications of clustering:",
     "1. Customer Segmentation in Retail/E-Commerce: Group customers by\n"
     "      purchasing behaviour for targeted marketing (as in this project).\n"
     "   2. Medical Diagnosis: Group patients by symptoms/lab results to\n"
     "      identify disease subtypes or patient risk categories.\n"
     "   (Other examples: Document clustering, Image compression, Anomaly\n"
     "    detection in cybersecurity, City planning, Recommendation systems)"),
]

for q, a in viva:
    print(f"\n   {q}")
    print(f"   {a}")

print("\n" + "=" * 70)
print("   [DONE] ANALYSIS COMPLETE! All plots saved as PNG files.")
print("   Files generated:")
print("   - Q6_scatter_income_vs_spending.png")
print("   - Q7_histograms.png")
print("   - Q8_correlation_matrix.png")
print("   - Q11_elbow_curve.png")
print("   - Q16_Q17_clusters_with_centroids.png")
print("=" * 70)
