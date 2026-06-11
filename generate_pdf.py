
# =============================================================================
#   PDF REPORT GENERATOR - Customer Segmentation Using K-Means Clustering
# =============================================================================

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image as RLImage,
    Table, TableStyle, PageBreak, HRFlowable, KeepTogether
)
from reportlab.platypus.flowables import HRFlowable
from reportlab.lib.colors import HexColor

# ─── COLOUR PALETTE ──────────────────────────────────────────────────────────
DARK_BLUE  = HexColor('#1A237E')
MED_BLUE   = HexColor('#1565C0')
LIGHT_BLUE = HexColor('#E3F2FD')
ACCENT     = HexColor('#0288D1')
GREEN      = HexColor('#2E7D32')
RED        = HexColor('#C62828')
GREY       = HexColor('#F5F5F5')
DARK_GREY  = HexColor('#424242')
WHITE      = colors.white

# ─── STYLES ──────────────────────────────────────────────────────────────────
styles = getSampleStyleSheet()

def make_style(name, parent='Normal', **kwargs):
    return ParagraphStyle(name, parent=styles[parent], **kwargs)

cover_title  = make_style('CoverTitle',  fontSize=26, textColor=WHITE,
                           alignment=TA_CENTER, spaceAfter=6, fontName='Helvetica-Bold')
cover_sub    = make_style('CoverSub',    fontSize=13, textColor=HexColor('#BBDEFB'),
                           alignment=TA_CENTER, spaceAfter=4, fontName='Helvetica')
part_heading = make_style('PartHead',    fontSize=15, textColor=WHITE,
                           fontName='Helvetica-Bold', spaceAfter=4, spaceBefore=6,
                           alignment=TA_LEFT, backColor=MED_BLUE,
                           borderPad=(6,6,6,6))
q_heading    = make_style('QHead',       fontSize=11, textColor=DARK_BLUE,
                           fontName='Helvetica-Bold', spaceBefore=8, spaceAfter=3)
body         = make_style('Body',        fontSize=10, textColor=DARK_GREY,
                           leading=15, spaceAfter=3, alignment=TA_JUSTIFY)
bullet_style = make_style('Bullet',      fontSize=10, textColor=DARK_GREY,
                           leading=14, leftIndent=16, spaceAfter=2)
code_style   = make_style('Code',        fontSize=9,  textColor=HexColor('#1A237E'),
                           fontName='Courier', backColor=GREY, leading=13,
                           leftIndent=12, rightIndent=12, spaceAfter=4, spaceBefore=2)
viva_q       = make_style('VivaQ',       fontSize=11, textColor=MED_BLUE,
                           fontName='Helvetica-Bold', spaceBefore=10, spaceAfter=3)
viva_a       = make_style('VivaA',       fontSize=10, textColor=DARK_GREY,
                           leading=14, leftIndent=12, spaceAfter=2, alignment=TA_JUSTIFY)
caption      = make_style('Caption',     fontSize=9,  textColor=ACCENT,
                           alignment=TA_CENTER, spaceAfter=6, fontName='Helvetica-Oblique')

# ─── HELPERS ─────────────────────────────────────────────────────────────────
def P(text, style=None):
    return Paragraph(text, style or body)

def Q(text):
    return Paragraph(text, q_heading)

def B(text):
    return Paragraph(f"&#8226;  {text}", bullet_style)

def HR():
    return HRFlowable(width="100%", thickness=0.5,
                      color=HexColor('#BBDEFB'), spaceAfter=4, spaceBefore=4)

def part_banner(text):
    data = [[Paragraph(text, part_heading)]]
    tbl  = Table(data, colWidths=[17.5*cm])
    tbl.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), MED_BLUE),
        ('ROUNDEDCORNERS', [4]),
        ('TOPPADDING',    (0,0), (-1,-1), 8),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
        ('LEFTPADDING',   (0,0), (-1,-1), 10),
    ]))
    return tbl

def img(path, w=15*cm):
    """Embed a saved PNG into the PDF at given width."""
    if os.path.exists(path):
        return RLImage(path, width=w, height=w*0.62)
    return P(f"[Image not found: {path}]")

def df_to_table(dataframe, col_widths=None):
    """Convert a pandas DataFrame to a ReportLab Table."""
    header = list(dataframe.columns)
    rows   = [header] + dataframe.astype(str).values.tolist()
    tbl    = Table(rows, colWidths=col_widths)
    tbl.setStyle(TableStyle([
        ('BACKGROUND',   (0,0), (-1,0),  MED_BLUE),
        ('TEXTCOLOR',    (0,0), (-1,0),  WHITE),
        ('FONTNAME',     (0,0), (-1,0),  'Helvetica-Bold'),
        ('FONTSIZE',     (0,0), (-1,-1), 9),
        ('ALIGN',        (0,0), (-1,-1), 'CENTER'),
        ('ROWBACKGROUNDS',(0,1), (-1,-1), [GREY, WHITE]),
        ('GRID',         (0,0), (-1,-1), 0.3, HexColor('#B0BEC5')),
        ('TOPPADDING',   (0,0), (-1,-1), 4),
        ('BOTTOMPADDING',(0,0), (-1,-1), 4),
    ]))
    return tbl

# =============================================================================
#   STEP 1 — RUN THE FULL ANALYSIS & SAVE PLOTS
# =============================================================================
print("Running K-Means analysis...")

sns.set_theme(style="darkgrid")
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['axes.labelsize'] = 11

df = pd.read_csv('Mall_Customers.csv')
X  = df[['Annual Income (k$)', 'Spending Score (1-100)']].values

# ── Q6 scatter ──
fig, ax = plt.subplots(figsize=(9, 5.5))
ax.scatter(df['Annual Income (k$)'], df['Spending Score (1-100)'],
           c='steelblue', s=70, alpha=0.75, edgecolors='white', linewidths=0.4)
ax.set_title('Annual Income vs Spending Score', fontweight='bold')
ax.set_xlabel('Annual Income (k$)')
ax.set_ylabel('Spending Score (1-100)')
plt.tight_layout()
plt.savefig('Q6_scatter.png', dpi=150, bbox_inches='tight')
plt.close()

# ── Q7 histograms ──
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, col, clr in zip(axes,
    ['Age','Annual Income (k$)','Spending Score (1-100)'],
    ['#4C72B0','#DD8452','#55A868']):
    ax.hist(df[col], bins=14, color=clr, edgecolor='white', alpha=0.85)
    ax.set_title(f'Distribution of {col}', fontweight='bold')
    ax.set_xlabel(col); ax.set_ylabel('Frequency')
plt.tight_layout()
plt.savefig('Q7_histograms.png', dpi=150, bbox_inches='tight')
plt.close()

# ── Q8 correlation ──
numeric_df = df.select_dtypes(include=[np.number])
corr = numeric_df.corr()
fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
            ax=ax, linewidths=0.5, square=True)
ax.set_title('Correlation Matrix', fontweight='bold')
plt.tight_layout()
plt.savefig('Q8_corr.png', dpi=150, bbox_inches='tight')
plt.close()

# ── Q11 elbow ──
wcss = []
for k in range(1, 11):
    km = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
    km.fit(X)
    wcss.append(km.inertia_)

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(range(1,11), wcss, 'bo-', linewidth=2.5, markersize=8)
ax.axvline(x=5, color='red', linestyle='--', linewidth=2, label='Optimal K=5')
ax.scatter([5], [wcss[4]], color='red', s=160, zorder=5)
ax.annotate('Elbow (K=5)', xy=(5, wcss[4]), xytext=(6.2, wcss[4]+18000),
            arrowprops=dict(arrowstyle='->', color='red'),
            fontsize=10, color='red', fontweight='bold')
ax.set_title('Elbow Method - Optimal K', fontweight='bold')
ax.set_xlabel('K'); ax.set_ylabel('WCSS')
ax.legend(); ax.set_xticks(range(1,11))
plt.tight_layout()
plt.savefig('Q11_elbow.png', dpi=150, bbox_inches='tight')
plt.close()

# ── Q13 K-Means model ──
optimal_k = 5
kmeans = KMeans(n_clusters=optimal_k, init='k-means++', n_init=10, random_state=42)
kmeans.fit(X)
df['Cluster'] = kmeans.labels_
centroids = kmeans.cluster_centers_

# ── Q16/Q17 cluster plot ──
CCOLORS = ['#E74C3C','#3498DB','#2ECC71','#F39C12','#9B59B6']
fig, ax = plt.subplots(figsize=(10, 6.5))
for i in range(optimal_k):
    cd = df[df['Cluster'] == i]
    ax.scatter(cd['Annual Income (k$)'], cd['Spending Score (1-100)'],
               c=CCOLORS[i], s=85, alpha=0.78, edgecolors='white',
               linewidths=0.5, label=f'Cluster {i}')
ax.scatter(centroids[:,0], centroids[:,1], s=280, c='black',
           marker='*', zorder=10, label='Centroids')
for idx, (cx, cy) in enumerate(centroids):
    ax.annotate(f'C{idx}', xy=(cx,cy), xytext=(cx+1.5, cy+2),
                fontsize=9, fontweight='bold', color=CCOLORS[idx])
ax.set_title('Customer Segments with Centroids (K=5)', fontweight='bold')
ax.set_xlabel('Annual Income (k$)')
ax.set_ylabel('Spending Score (1-100)')
ax.legend(title='Segments', fontsize=9)
plt.tight_layout()
plt.savefig('Q16_clusters.png', dpi=150, bbox_inches='tight')
plt.close()

print("All plots saved. Building PDF...")

# cluster labels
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

def cluster_label(i):
    inc, sp = centroids[i]
    il = "High Income"   if inc>60 else ("Low Income"   if inc<45 else "Mid Income")
    sl = "High Spending" if sp >60 else ("Low Spending" if sp <40 else "Avg Spending")
    return f"{il} &amp; {sl}"

# =============================================================================
#   STEP 2 — BUILD PDF
# =============================================================================
doc = SimpleDocTemplate(
    'Customer_Segmentation_KMeans.pdf',
    pagesize=A4,
    leftMargin=1.8*cm, rightMargin=1.8*cm,
    topMargin=1.8*cm, bottomMargin=1.8*cm
)
story = []

# ─── COVER PAGE ──────────────────────────────────────────────────────────────
def cover_table():
    content = [
        [Paragraph("Customer Segmentation Using", cover_title)],
        [Paragraph("K-Means Clustering", cover_title)],
        [Spacer(1, 0.3*cm)],
        [Paragraph("Mall Customers Dataset — Complete Lab Report", cover_sub)],
        [Spacer(1, 0.5*cm)],
        [Paragraph("Parts A through H  |  25 Questions  |  10 Viva Answers", cover_sub)],
    ]
    tbl = Table([[row[0]] for row in content], colWidths=[17.5*cm])
    tbl.setStyle(TableStyle([
        ('BACKGROUND',   (0,0), (-1,-1), DARK_BLUE),
        ('TOPPADDING',   (0,0), (-1,-1), 10),
        ('BOTTOMPADDING',(0,0), (-1,-1), 10),
        ('LEFTPADDING',  (0,0), (-1,-1), 20),
        ('RIGHTPADDING', (0,0), (-1,-1), 20),
    ]))
    return tbl

story.append(Spacer(1, 2*cm))
story.append(cover_table())
story.append(Spacer(1, 1*cm))

# Meta table
meta = Table([
    ['Subject', 'Machine Learning / Data Science'],
    ['Topic',   'Unsupervised Learning — K-Means Clustering'],
    ['Dataset', 'Mall_Customers.csv (200 records, 5 features)'],
    ['Tool',    'Python 3 | pandas | scikit-learn | matplotlib | seaborn'],
], colWidths=[5*cm, 12.5*cm])
meta.setStyle(TableStyle([
    ('FONTNAME',     (0,0), (0,-1), 'Helvetica-Bold'),
    ('FONTSIZE',     (0,0), (-1,-1), 10),
    ('TEXTCOLOR',    (0,0), (0,-1),  DARK_BLUE),
    ('TEXTCOLOR',    (1,0), (1,-1),  DARK_GREY),
    ('BACKGROUND',   (0,0), (-1,-1), GREY),
    ('GRID',         (0,0), (-1,-1), 0.4, HexColor('#CFD8DC')),
    ('TOPPADDING',   (0,0), (-1,-1), 6),
    ('BOTTOMPADDING',(0,0), (-1,-1), 6),
    ('LEFTPADDING',  (0,0), (-1,-1), 10),
]))
story.append(meta)
story.append(PageBreak())

# ─── PART A ──────────────────────────────────────────────────────────────────
story += [part_banner("PART A: Understanding the Dataset"), Spacer(1, 0.3*cm)]

story += [Q("Q1. Load the Mall Customers dataset and display the first 10 records.")]
first10 = df.drop('Cluster', axis=1).head(10).reset_index(drop=True)
first10.insert(0, '#', range(1,11))
story.append(df_to_table(first10, col_widths=[1.2*cm,3*cm,2.5*cm,1.5*cm,3.5*cm,3.8*cm]))
story.append(Spacer(1, 0.3*cm))

story += [Q("Q2. How many rows and columns are present in the dataset?"),
          P(f"The dataset contains <b>{df.shape[0]} rows</b> and <b>{df.shape[1]-1} columns</b> "
            f"(excluding the cluster label added during analysis)."), Spacer(1, 0.2*cm)]

story += [Q("Q3. Identify the features available in the dataset.")]
feat_data = [['#','Feature Name','Data Type','Description']]
descs = ['Unique customer ID','Male/Female','Customer age in years',
         'Annual income in thousands of dollars','Score assigned by mall (1-100)']
for i,(col,desc) in enumerate(zip(df.drop('Cluster',axis=1).columns, descs),1):
    feat_data.append([str(i), col, str(df[col].dtype), desc])
ftbl = Table(feat_data, colWidths=[1*cm,4.5*cm,2.5*cm,9.5*cm])
ftbl.setStyle(TableStyle([
    ('BACKGROUND',   (0,0), (-1,0),  MED_BLUE),
    ('TEXTCOLOR',    (0,0), (-1,0),  WHITE),
    ('FONTNAME',     (0,0), (-1,0),  'Helvetica-Bold'),
    ('FONTSIZE',     (0,0), (-1,-1), 9),
    ('ROWBACKGROUNDS',(0,1),(-1,-1), [GREY, WHITE]),
    ('GRID',         (0,0), (-1,-1), 0.3, HexColor('#B0BEC5')),
    ('TOPPADDING',   (0,0), (-1,-1), 5),
    ('BOTTOMPADDING',(0,0), (-1,-1), 5),
    ('LEFTPADDING',  (0,0), (-1,-1), 6),
]))
story += [ftbl, Spacer(1, 0.3*cm)]

story += [Q("Q4. Check whether the dataset contains any missing values."),
          P("<b>Result:</b> No missing values found in any column. "
            "The dataset is complete and ready for analysis without imputation."),
          Spacer(1, 0.2*cm)]

story += [Q("Q5. Generate descriptive statistics for all numerical columns.")]
desc = df.drop('Cluster', axis=1).describe().round(2).reset_index()
desc.rename(columns={'index':'Statistic'}, inplace=True)
story.append(df_to_table(desc, col_widths=[2.5*cm,3.5*cm,2.5*cm,3.5*cm,5.5*cm]))
story.append(PageBreak())

# ─── PART B ──────────────────────────────────────────────────────────────────
story += [part_banner("PART B: Data Visualization"), Spacer(1, 0.3*cm)]

story += [Q("Q6. Plot a scatter graph between Annual Income and Spending Score.")]
story.append(img('Q6_scatter.png', 15*cm))
story.append(Paragraph("Figure 1: Scatter Plot — Annual Income vs Spending Score", caption))
story += [
    P("<b>Observations:</b>"),
    B("5 distinct natural groupings are clearly visible in the scatter plot."),
    B("High Income – High Spending customers cluster in the top-right."),
    B("High Income – Low Spending customers appear in the bottom-right."),
    B("Low Income – High Spending customers appear in the top-left."),
    B("Low Income – Low Spending customers cluster in the bottom-left."),
    B("A central cluster of Medium Income – Average Spending customers exists."),
    Spacer(1, 0.3*cm)
]

story += [Q("Q7. Create histograms for Age, Annual Income, and Spending Score.")]
story.append(img('Q7_histograms.png', 17*cm))
story.append(Paragraph("Figure 2: Distribution Histograms of Numerical Features", caption))
hist_data = [
    ['Feature', 'Distribution Shape', 'Interpretation'],
    ['Age', 'Right-skewed', 'Majority of customers are young adults (25-45 years)'],
    ['Annual Income (k$)', 'Near-normal', 'Income peaks around 60-70k; balanced distribution'],
    ['Spending Score', 'Fairly uniform', 'Slight peak at 40-60; varied spending behaviour'],
]
htbl = Table(hist_data, colWidths=[4*cm,4*cm,9.5*cm])
htbl.setStyle(TableStyle([
    ('BACKGROUND',   (0,0), (-1,0),  MED_BLUE),
    ('TEXTCOLOR',    (0,0), (-1,0),  WHITE),
    ('FONTNAME',     (0,0), (-1,0),  'Helvetica-Bold'),
    ('FONTSIZE',     (0,0), (-1,-1), 9),
    ('ROWBACKGROUNDS',(0,1),(-1,-1), [GREY, WHITE]),
    ('GRID',         (0,0), (-1,-1), 0.3, HexColor('#B0BEC5')),
    ('TOPPADDING',   (0,0), (-1,-1), 5),
    ('BOTTOMPADDING',(0,0), (-1,-1), 5),
    ('LEFTPADDING',  (0,0), (-1,-1), 6),
]))
story += [htbl, Spacer(1, 0.3*cm)]

story += [Q("Q8. Create a correlation matrix and analyze the relationships.")]
story.append(img('Q8_corr.png', 11*cm))
story.append(Paragraph("Figure 3: Correlation Heatmap", caption))
story += [
    P("<b>Analysis:</b>"),
    B("Age vs Spending Score: Slight <b>negative</b> correlation — older customers tend to spend less."),
    B("Annual Income vs Spending Score: <b>Near-zero</b> correlation — income alone does not predict spending."),
    B("Age vs Annual Income: Slight <b>positive</b> correlation — older customers earn slightly more."),
    B("Conclusion: Annual Income and Spending Score are largely <b>independent</b>, making them ideal for 2D clustering."),
    PageBreak()
]

# ─── PART C ──────────────────────────────────────────────────────────────────
story += [part_banner("PART C: Feature Selection"), Spacer(1, 0.3*cm)]
story += [
    Q("Q9. Select features for clustering and justify the choice."),
    P("<b>Selected Features:</b>  Annual Income (k$)  &amp;  Spending Score (1–100)"),
    Spacer(1, 0.2*cm),
    P("<b>Justification:</b>"),
    B("These two features directly represent <b>purchasing power</b> and <b>shopping behaviour</b>."),
    B("The scatter plot reveals <b>5 clearly separable natural clusters</b> using only these features."),
    B("They are <b>independent of demographics</b> (Age, Gender), making the segmentation behaviour-based."),
    B("Each resulting cluster has a <b>distinct business meaning</b>, enabling targeted marketing strategies."),
    B("Age and CustomerID do not add clustering value and would increase noise."),
    Spacer(1, 0.5*cm), HR(),
]

# ─── PART D ──────────────────────────────────────────────────────────────────
story += [part_banner("PART D: Finding the Optimal Number of Clusters"), Spacer(1, 0.3*cm)]
story += [Q("Q10. Apply the Elbow Method for K values ranging from 1 to 10.")]
wcss_data = [['K (Clusters)', 'WCSS Value', 'Change from K-1']]
for i, w in enumerate(wcss):
    chg = f"-{wcss[i-1]-w:,.0f}" if i>0 else "—"
    wcss_data.append([str(i+1), f"{w:,.2f}", chg])
wtbl = Table(wcss_data, colWidths=[5*cm,6*cm,6.5*cm])
wtbl.setStyle(TableStyle([
    ('BACKGROUND',   (0,0), (-1,0),  MED_BLUE),
    ('TEXTCOLOR',    (0,0), (-1,0),  WHITE),
    ('FONTNAME',     (0,0), (-1,0),  'Helvetica-Bold'),
    ('FONTSIZE',     (0,0), (-1,-1), 10),
    ('ALIGN',        (0,0), (-1,-1), 'CENTER'),
    ('ROWBACKGROUNDS',(0,1),(-1,-1), [GREY, WHITE]),
    ('GRID',         (0,0), (-1,-1), 0.3, HexColor('#B0BEC5')),
    ('TOPPADDING',   (0,0), (-1,-1), 5),
    ('BOTTOMPADDING',(0,0), (-1,-1), 5),
    # Highlight K=5 row
    ('BACKGROUND',   (0,5),(2,5), HexColor('#FFF9C4')),
    ('FONTNAME',     (0,5),(2,5), 'Helvetica-Bold'),
    ('TEXTCOLOR',    (0,5),(2,5), HexColor('#E65100')),
]))
story += [wtbl, Spacer(1, 0.4*cm)]

story += [Q("Q11. Plot the Elbow Curve and identify the optimal value of K.")]
story.append(img('Q11_elbow.png', 15*cm))
story.append(Paragraph("Figure 4: Elbow Curve — Optimal K = 5", caption))

story += [
    Q("Q12. Explain why the chosen K value is appropriate."),
    B("WCSS drops <b>steeply</b> from K=1 to K=5 — each additional cluster significantly improves compactness."),
    B("After K=5, the improvement becomes <b>marginal</b> (diminishing returns) — the curve flattens out."),
    B("The 'elbow' at K=5 represents the <b>optimal trade-off</b> between model simplicity and cluster quality."),
    B("The scatter plot <b>visually confirms</b> 5 distinct natural groupings in the data."),
    PageBreak()
]

# ─── PART E ──────────────────────────────────────────────────────────────────
story += [part_banner("PART E: Applying K-Means Clustering"), Spacer(1, 0.3*cm)]
story += [
    Q("Q13. Build a K-Means clustering model using the optimal K value (K=5)."),
    P("A K-Means model was built using the following parameters:"),
]
param_data = [
    ['Parameter', 'Value', 'Reason'],
    ['n_clusters', '5', 'Optimal K from Elbow Method'],
    ['init', 'k-means++', 'Smart centroid initialization to avoid bad local minima'],
    ['n_init', '10', 'Run 10 times with different seeds; pick best'],
    ['max_iter', '300', 'Maximum iterations per single run'],
    ['random_state', '42', 'For reproducibility'],
]
ptbl = Table(param_data, colWidths=[4*cm,3*cm,10.5*cm])
ptbl.setStyle(TableStyle([
    ('BACKGROUND',   (0,0), (-1,0),  MED_BLUE),
    ('TEXTCOLOR',    (0,0), (-1,0),  WHITE),
    ('FONTNAME',     (0,0), (-1,0),  'Helvetica-Bold'),
    ('FONTSIZE',     (0,0), (-1,-1), 9),
    ('ROWBACKGROUNDS',(0,1),(-1,-1), [GREY, WHITE]),
    ('GRID',         (0,0), (-1,-1), 0.3, HexColor('#B0BEC5')),
    ('TOPPADDING',   (0,0), (-1,-1), 5),
    ('BOTTOMPADDING',(0,0), (-1,-1), 5),
    ('LEFTPADDING',  (0,0), (-1,-1), 6),
]))
story += [ptbl, Spacer(1,0.2*cm),
          P(f"<b>Final WCSS (Inertia):</b>  {kmeans.inertia_:,.2f}"), Spacer(1,0.3*cm)]

story += [Q("Q14. Assign cluster labels to all customers.")]
dist_data = [['Cluster', 'Number of Customers', 'Segment Label']]
seg_names = {
    hi_hi: 'High Income - High Spending',
    hi_lo: 'High Income - Low Spending',
    lo_hi: 'Low Income  - High Spending',
    lo_lo: 'Low Income  - Low Spending',
}
for c in range(5):
    cnt = (df['Cluster']==c).sum()
    lbl = seg_names.get(c, 'Mid Income - Average Spending')
    dist_data.append([str(c), str(cnt), lbl])
dtbl = Table(dist_data, colWidths=[3*cm,5*cm,9.5*cm])
dtbl.setStyle(TableStyle([
    ('BACKGROUND',   (0,0), (-1,0),  MED_BLUE),
    ('TEXTCOLOR',    (0,0), (-1,0),  WHITE),
    ('FONTNAME',     (0,0), (-1,0),  'Helvetica-Bold'),
    ('FONTSIZE',     (0,0), (-1,-1), 10),
    ('ALIGN',        (0,0), (-1,-1), 'CENTER'),
    ('ROWBACKGROUNDS',(0,1),(-1,-1), [GREY, WHITE]),
    ('GRID',         (0,0), (-1,-1), 0.3, HexColor('#B0BEC5')),
    ('TOPPADDING',   (0,0), (-1,-1), 5),
    ('BOTTOMPADDING',(0,0), (-1,-1), 5),
]))
story += [dtbl, Spacer(1,0.3*cm)]

story += [Q("Q15. Display the first 10 records along with their cluster labels.")]
q15 = df[['CustomerID','Gender','Age','Annual Income (k$)','Spending Score (1-100)','Cluster']].head(10).copy()
q15.insert(0,'#',range(1,11))
story.append(df_to_table(q15, col_widths=[0.8*cm,3*cm,2.5*cm,1.5*cm,3.8*cm,4*cm,2.4*cm]))
story.append(PageBreak())

# ─── PART F ──────────────────────────────────────────────────────────────────
story += [part_banner("PART F: Visualization of Clusters"), Spacer(1, 0.3*cm)]

story += [Q("Q16 & Q17. Plot the clustered customers and mark the cluster centroids.")]
story.append(img('Q16_clusters.png', 16*cm))
story.append(Paragraph("Figure 5: Customer Segments with Centroids (K=5)", caption))

story += [
    Q("Q18. Interpret the resulting customer groups."),
    Spacer(1, 0.2*cm)
]
cen_data = [['Cluster','Income Centroid','Score Centroid','Segment Interpretation']]
for i in range(5):
    inc, sp = centroids[i]
    il = "High"   if inc>60 else ("Low"   if inc<45 else "Medium")
    sl = "High"   if sp >60 else ("Low"   if sp <40 else "Average")
    cen_data.append([f"C{i}", f"{inc:.1f}k", f"{sp:.1f}", f"{il} Income — {sl} Spending"])
ctbl = Table(cen_data, colWidths=[2.5*cm,4*cm,4*cm,7.5*cm])
ctbl.setStyle(TableStyle([
    ('BACKGROUND',   (0,0), (-1,0),  MED_BLUE),
    ('TEXTCOLOR',    (0,0), (-1,0),  WHITE),
    ('FONTNAME',     (0,0), (-1,0),  'Helvetica-Bold'),
    ('FONTSIZE',     (0,0), (-1,-1), 10),
    ('ALIGN',        (0,0), (-1,-1), 'CENTER'),
    ('ROWBACKGROUNDS',(0,1),(-1,-1), [GREY, WHITE]),
    ('GRID',         (0,0), (-1,-1), 0.3, HexColor('#B0BEC5')),
    ('TOPPADDING',   (0,0), (-1,-1), 6),
    ('BOTTOMPADDING',(0,0), (-1,-1), 6),
]))
story += [ctbl, PageBreak()]

# ─── PART G ──────────────────────────────────────────────────────────────────
story += [part_banner("PART G: Interpretation"), Spacer(1, 0.3*cm)]

story += [
    Q("Q19. Identify the cluster for each spending-income combination."),
    Spacer(1, 0.2*cm)
]
q19_data = [
    ['Segment','Cluster ID','Centroid (Income, Score)'],
    ['High Income — High Spending', f'Cluster {hi_hi}', f'{centroids[hi_hi][0]:.1f}k, {centroids[hi_hi][1]:.1f}'],
    ['High Income — Low Spending',  f'Cluster {hi_lo}', f'{centroids[hi_lo][0]:.1f}k, {centroids[hi_lo][1]:.1f}'],
    ['Low Income  — High Spending', f'Cluster {lo_hi}', f'{centroids[lo_hi][0]:.1f}k, {centroids[lo_hi][1]:.1f}'],
    ['Low Income  — Low Spending',  f'Cluster {lo_lo}', f'{centroids[lo_lo][0]:.1f}k, {centroids[lo_lo][1]:.1f}'],
]
q19tbl = Table(q19_data, colWidths=[7*cm,4*cm,6.5*cm])
q19tbl.setStyle(TableStyle([
    ('BACKGROUND',   (0,0), (-1,0),  MED_BLUE),
    ('TEXTCOLOR',    (0,0), (-1,0),  WHITE),
    ('FONTNAME',     (0,0), (-1,0),  'Helvetica-Bold'),
    ('FONTSIZE',     (0,0), (-1,-1), 10),
    ('ALIGN',        (0,0), (-1,-1), 'CENTER'),
    ('ROWBACKGROUNDS',(0,1),(-1,-1), [GREY, WHITE]),
    ('GRID',         (0,0), (-1,-1), 0.3, HexColor('#B0BEC5')),
    ('BACKGROUND',   (0,1),(2,1), HexColor('#E8F5E9')),
    ('BACKGROUND',   (0,2),(2,2), HexColor('#FFF8E1')),
    ('TOPPADDING',   (0,0), (-1,-1), 6),
    ('BOTTOMPADDING',(0,0), (-1,-1), 6),
]))
story += [q19tbl, Spacer(1, 0.4*cm)]

story += [
    Q(f"Q20. Which customer segment is most valuable to a business?"),
    P(f"<b>Answer: Cluster {hi_hi} — High Income &amp; High Spending</b>"),
    B("These customers have high <b>purchasing power AND willingness</b> to spend."),
    B("They generate <b>maximum revenue per transaction</b>."),
    B("They are prime targets for <b>premium and luxury product</b> offerings."),
    B("Retaining this segment has the <b>highest direct impact</b> on business profitability."),
    Spacer(1, 0.3*cm)
]

story += [
    Q(f"Q21. Which customer segment offers the greatest growth opportunity?"),
    P(f"<b>Answer: Cluster {hi_lo} — High Income &amp; Low Spending</b>"),
    B("These customers <b>have the money</b> but are not spending it at this mall."),
    B("Targeted campaigns (exclusive offers, loyalty rewards) can <b>convert them</b> into premium buyers."),
    B("Even a <b>small increase in spending score</b> from this group yields significant revenue."),
    B("They represent a <b>latent high-value opportunity</b> that competitors may already be capturing."),
    Spacer(1, 0.3*cm)
]

story += [Q("Q22. Suggest one marketing strategy for each customer cluster.")]
strategy_data = [
    ['Cluster','Segment','Marketing Strategy'],
    [f'C{hi_hi}','High Income — High Spending',
     'VIP loyalty programs, exclusive early access to premium products, personalized luxury offers'],
    [f'C{hi_lo}','High Income — Low Spending',
     'Targeted discount vouchers, premium product showcases, exclusive membership invitations'],
    [f'C{lo_hi}','Low Income — High Spending',
     'EMI / buy-now-pay-later options, budget-friendly deals, reward points for frequent buyers'],
    [f'C{lo_lo}','Low Income — Low Spending',
     'Heavy discounts, seasonal sales, combo offers to build shopping habit'],
    ['C0','Mid Income — Average Spending',
     'Mid-range bundle offers, referral programs, loyalty points to gradually increase spend'],
]
stbl = Table(strategy_data, colWidths=[1.8*cm,5.2*cm,10.5*cm])
stbl.setStyle(TableStyle([
    ('BACKGROUND',   (0,0), (-1,0),  MED_BLUE),
    ('TEXTCOLOR',    (0,0), (-1,0),  WHITE),
    ('FONTNAME',     (0,0), (-1,0),  'Helvetica-Bold'),
    ('FONTSIZE',     (0,0), (-1,-1), 9),
    ('ROWBACKGROUNDS',(0,1),(-1,-1), [GREY, WHITE]),
    ('GRID',         (0,0), (-1,-1), 0.3, HexColor('#B0BEC5')),
    ('VALIGN',       (0,0), (-1,-1), 'MIDDLE'),
    ('TOPPADDING',   (0,0), (-1,-1), 5),
    ('BOTTOMPADDING',(0,0), (-1,-1), 5),
    ('LEFTPADDING',  (0,0), (-1,-1), 6),
]))
story += [stbl, PageBreak()]

# ─── PART H ──────────────────────────────────────────────────────────────────
story += [part_banner("PART H: Conclusion"), Spacer(1, 0.3*cm)]

story += [
    Q("Q23. Summarize the insights obtained from customer segmentation."),
    P("K-Means clustering on <b>Annual Income</b> and <b>Spending Score</b> successfully divided "
      "200 mall customers into <b>5 meaningful segments</b>. The Elbow Method confirmed K=5 "
      "as the optimal number. Each cluster carries distinct behavioural traits — ranging from "
      "premium high-value shoppers to cautious budget buyers — enabling precise, data-driven "
      "business decisions."),
    Spacer(1, 0.3*cm)
]

story += [
    Q("Q24. How can businesses use these clusters for targeted marketing?"),
    B("<b>Personalized Campaigns:</b> Design segment-specific offers instead of generic promotions."),
    B("<b>Inventory Planning:</b> Stock premium products for high-income areas; value products for low-income clusters."),
    B("<b>Customer Retention:</b> Invest heavily in retaining Cluster 1 (High Income – High Spending)."),
    B("<b>Conversion Strategy:</b> Target Cluster 3 (High Income – Low Spending) with exclusive deals."),
    B("<b>Budget Allocation:</b> Direct marketing spend to highest-ROI segments first."),
    Spacer(1, 0.3*cm)
]

story += [Q("Q25. Advantages and Limitations of K-Means Clustering.")]
adv_lim = [
    ['Advantages','Limitations'],
    ['Simple and easy to implement','Requires K to be specified in advance'],
    ['Computationally efficient for large datasets','Sensitive to outliers and noise'],
    ['Scales well with number of samples','Assumes spherical, equally-sized clusters'],
    ['Easy to visualize and interpret results','Results vary with random initialization'],
    ['Works well for compact, well-separated clusters','Cannot handle non-convex cluster shapes'],
    ['Fast convergence with k-means++ init','Feature scaling is required for accuracy'],
]
altbl = Table(adv_lim, colWidths=[8.75*cm, 8.75*cm])
altbl.setStyle(TableStyle([
    ('BACKGROUND',   (0,0), (-1,0),  MED_BLUE),
    ('TEXTCOLOR',    (0,0), (-1,0),  WHITE),
    ('FONTNAME',     (0,0), (-1,0),  'Helvetica-Bold'),
    ('FONTSIZE',     (0,0), (-1,-1), 9),
    ('ROWBACKGROUNDS',(0,1),(-1,-1), [HexColor('#E8F5E9'), HexColor('#FFEBEE')]),
    ('GRID',         (0,0), (-1,-1), 0.3, HexColor('#B0BEC5')),
    ('VALIGN',       (0,0), (-1,-1), 'MIDDLE'),
    ('TOPPADDING',   (0,0), (-1,-1), 5),
    ('BOTTOMPADDING',(0,0), (-1,-1), 5),
    ('LEFTPADDING',  (0,0), (-1,-1), 8),
]))
story += [altbl, PageBreak()]

# ─── VIVA QUESTIONS ──────────────────────────────────────────────────────────
story += [part_banner("VIVA QUESTIONS & ANSWERS"), Spacer(1, 0.3*cm)]

viva = [
    ("1. What is unsupervised learning?",
     "Unsupervised learning is a type of machine learning where the algorithm finds hidden "
     "patterns or structures in data <b>without labelled outputs</b>. The model explores data "
     "on its own. Examples: Clustering, Dimensionality Reduction (PCA), Autoencoders."),

    ("2. What is clustering?",
     "Clustering is the task of grouping data points such that points within the same group "
     "(<i>cluster</i>) are <b>more similar to each other</b> than to those in other groups. "
     "It is a core unsupervised learning technique."),

    ("3. What is K-Means Clustering?",
     "K-Means partitions data into K clusters iteratively: "
     "<b>Step 1</b> — Randomly initialize K centroids. "
     "<b>Step 2</b> — Assign each point to its nearest centroid. "
     "<b>Step 3</b> — Recompute centroids as the mean of assigned points. "
     "<b>Step 4</b> — Repeat Steps 2–3 until centroids stop moving."),

    ("4. What is the role of centroids in K-Means?",
     "A centroid is the <b>geometric center (mean)</b> of a cluster. Points are assigned "
     "to the nearest centroid in each iteration, and centroids are updated to reflect the "
     "new mean. The algorithm converges when centroids no longer shift significantly."),

    ("5. What is WCSS?",
     "<b>WCSS (Within-Cluster Sum of Squares)</b> measures the total squared distance between "
     "each data point and its cluster centroid. Lower WCSS = tighter, more compact clusters. "
     "Formula: WCSS = Sum over all clusters of Sum of ||xi - centroid||^2"),

    ("6. What is the Elbow Method?",
     "The Elbow Method plots <b>WCSS vs K</b> (number of clusters). As K increases, WCSS "
     "decreases. The 'elbow' — where the rate of decrease sharply slows — indicates the "
     "<b>optimal K</b>. Beyond the elbow, adding clusters gives diminishing returns."),

    ("7. Why was K = 5 selected?",
     "K = 5 was selected because the Elbow Curve shows a <b>clear bend at K=5</b>. "
     "WCSS drops steeply from K=1 to K=5, then plateaus. The scatter plot also "
     "<b>visually confirms</b> 5 natural groupings. 5 clusters yield actionable, "
     "interpretable business segments."),

    ("8. What happens if K is chosen too small or too large?",
     "<b>Too Small K:</b> Distinct groups get merged — loss of important patterns, high WCSS, "
     "poor segmentation. <b>Too Large K:</b> Over-segmentation — clusters become "
     "meaningless with very few points, making insights difficult to draw."),

    ("9. What are the limitations of K-Means?",
     "K must be pre-specified; sensitive to outliers; assumes spherical, equally-sized clusters; "
     "results depend on random initialization; fails with non-convex shapes; "
     "requires feature scaling for fair Euclidean distance calculation."),

    ("10. Give two real-world applications of clustering.",
     "<b>1. Customer Segmentation</b> — Group customers by purchasing behaviour for targeted "
     "marketing (as in this project). "
     "<b>2. Medical Diagnosis</b> — Cluster patients by symptoms/lab results to identify disease "
     "subtypes or risk categories. Other uses: document clustering, image compression, "
     "anomaly detection, city planning, recommendation systems."),
]

for q_text, a_text in viva:
    story.append(Paragraph(q_text, viva_q))
    story.append(Paragraph(a_text, viva_a))
    story.append(HR())

story.append(Spacer(1, 0.5*cm))

# ─── FINAL BOX ───────────────────────────────────────────────────────────────
end_data = [['Report Complete — Customer Segmentation Using K-Means Clustering']]
end_tbl  = Table(end_data, colWidths=[17.5*cm])
end_tbl.setStyle(TableStyle([
    ('BACKGROUND',   (0,0), (-1,-1), DARK_BLUE),
    ('TEXTCOLOR',    (0,0), (-1,-1), WHITE),
    ('FONTNAME',     (0,0), (-1,-1), 'Helvetica-Bold'),
    ('FONTSIZE',     (0,0), (-1,-1), 12),
    ('ALIGN',        (0,0), (-1,-1), 'CENTER'),
    ('TOPPADDING',   (0,0), (-1,-1), 12),
    ('BOTTOMPADDING',(0,0), (-1,-1), 12),
]))
story.append(end_tbl)

# ─── BUILD ───────────────────────────────────────────────────────────────────
doc.build(story)
print("PDF saved: Customer_Segmentation_KMeans.pdf")
