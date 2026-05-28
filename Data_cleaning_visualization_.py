"""
Data Cleaning & Visualization Project
======================================
Tools: Pandas, Matplotlib, Seaborn
Tasks: Handle missing values, outliers, duplicates
       Create dashboards and visual reports
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# STEP 1: CREATE A RAW / DIRTY SAMPLE DATASET
# ─────────────────────────────────────────────
np.random.seed(42)
n = 200

raw_data = {
    "StudentID":  list(range(1, n + 1)) + list(range(1, 11)),          # 10 duplicates
    "Name":       [f"Student_{i}" for i in range(1, n + 1)]
                  + [f"Student_{i}" for i in range(1, 11)],
    "Age":        list(np.random.randint(18, 25, n)) + [18]*10,
    "Score":      list(np.random.normal(65, 15, n).round(1))
                  + [65.0]*10,
    "Attendance": list(np.random.uniform(50, 100, n).round(1))
                  + [75.0]*10,
    "Grade":      list(np.random.choice(["A","B","C","D","F"], n,
                       p=[0.2,0.3,0.3,0.15,0.05]))
                  + ["B"]*10,
}

df_raw = pd.DataFrame(raw_data)

# Inject missing values
for col in ["Score", "Attendance", "Age"]:
    idx = np.random.choice(df_raw.index, size=20, replace=False)
    df_raw.loc[idx, col] = np.nan

# Inject outliers
df_raw.loc[5,  "Score"]      = 200   # impossible score
df_raw.loc[10, "Score"]      = -30   # impossible score
df_raw.loc[15, "Attendance"] = 150   # impossible %

print("=" * 55)
print("  DATA CLEANING & VISUALIZATION PROJECT")
print("=" * 55)

# ─────────────────────────────────────────────
# STEP 2: DATA CLEANING
# ─────────────────────────────────────────────
print("\n[1] RAW DATASET INFO")
print(f"    Shape      : {df_raw.shape}")
print(f"    Duplicates : {df_raw.duplicated().sum()}")
print(f"    Missing    :\n{df_raw.isnull().sum().to_string()}")

df = df_raw.copy()

# --- 2a. Remove duplicates ---
df.drop_duplicates(inplace=True)
print(f"\n[2] After removing duplicates → {df.shape[0]} rows")

# --- 2b. Fix outliers (replace with NaN, then fill) ---
df.loc[df["Score"]      >  100, "Score"]      = np.nan
df.loc[df["Score"]      <    0, "Score"]      = np.nan
df.loc[df["Attendance"] >  100, "Attendance"] = np.nan
print("[3] Outliers capped / removed")

# --- 2c. Fill missing values ---
df["Score"].fillna(df["Score"].median(), inplace=True)
df["Attendance"].fillna(df["Attendance"].median(), inplace=True)
df["Age"].fillna(df["Age"].mode()[0], inplace=True)
print("[4] Missing values filled (median/mode strategy)")

print(f"\n[5] CLEAN DATASET INFO")
print(f"    Shape      : {df.shape}")
print(f"    Missing    : {df.isnull().sum().sum()} (none remaining)")

# ─────────────────────────────────────────────
# STEP 3: FEATURE ENGINEERING
# ─────────────────────────────────────────────
df["Pass_Fail"] = df["Score"].apply(lambda x: "Pass" if x >= 40 else "Fail")
df["Score_Band"] = pd.cut(df["Score"],
                          bins=[0, 40, 55, 70, 85, 100],
                          labels=["<40","40-55","55-70","70-85","85+"])
print("\n[6] Feature engineering done (Pass_Fail, Score_Band)")

# ─────────────────────────────────────────────
# STEP 4: SUMMARY STATISTICS
# ─────────────────────────────────────────────
print("\n[7] SUMMARY STATISTICS")
print(df[["Score","Attendance","Age"]].describe().round(2).to_string())

# ─────────────────────────────────────────────
# STEP 5: VISUALISATION DASHBOARD
# ─────────────────────────────────────────────
palette = sns.color_palette("muted")
sns.set_theme(style="whitegrid", palette=palette)

fig = plt.figure(figsize=(18, 12))
fig.patch.set_facecolor("#f7f9fc")
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

fig.suptitle("Student Performance Dashboard\nData Cleaning & Visualization Project",
             fontsize=18, fontweight="bold", color="#1a1a2e", y=0.98)

# ── Plot 1: Score Distribution ──
ax1 = fig.add_subplot(gs[0, 0])
ax1.set_facecolor("#f0f4ff")
sns.histplot(df["Score"], bins=20, kde=True, color="#4c72b0", ax=ax1)
ax1.axvline(df["Score"].mean(),   color="red",    linestyle="--", lw=1.5, label=f'Mean: {df["Score"].mean():.1f}')
ax1.axvline(df["Score"].median(), color="orange", linestyle="--", lw=1.5, label=f'Median: {df["Score"].median():.1f}')
ax1.set_title("Score Distribution", fontweight="bold")
ax1.set_xlabel("Score"); ax1.set_ylabel("Count")
ax1.legend(fontsize=8)

# ── Plot 2: Attendance Distribution ──
ax2 = fig.add_subplot(gs[0, 1])
ax2.set_facecolor("#f0f4ff")
sns.histplot(df["Attendance"], bins=20, kde=True, color="#55a868", ax=ax2)
ax2.axvline(df["Attendance"].mean(), color="red", linestyle="--", lw=1.5,
            label=f'Mean: {df["Attendance"].mean():.1f}')
ax2.set_title("Attendance Distribution", fontweight="bold")
ax2.set_xlabel("Attendance (%)"); ax2.set_ylabel("Count")
ax2.legend(fontsize=8)

# ── Plot 3: Grade Count ──
ax3 = fig.add_subplot(gs[0, 2])
ax3.set_facecolor("#f0f4ff")
grade_order = ["A","B","C","D","F"]
grade_counts = df["Grade"].value_counts().reindex(grade_order)
bars = ax3.bar(grade_order, grade_counts,
               color=["#2ecc71","#3498db","#f1c40f","#e67e22","#e74c3c"])
ax3.set_title("Grade Distribution", fontweight="bold")
ax3.set_xlabel("Grade"); ax3.set_ylabel("Count")
for bar, val in zip(bars, grade_counts):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             str(val), ha="center", va="bottom", fontsize=9, fontweight="bold")

# ── Plot 4: Score vs Attendance Scatter ──
ax4 = fig.add_subplot(gs[1, 0:2])
ax4.set_facecolor("#f0f4ff")
color_map = {"Pass":"#2ecc71", "Fail":"#e74c3c"}
for label, group in df.groupby("Pass_Fail"):
    ax4.scatter(group["Attendance"], group["Score"],
                alpha=0.6, label=label, color=color_map[label], edgecolors="white", s=40)
m, b = np.polyfit(df["Attendance"], df["Score"], 1)
x_line = np.linspace(df["Attendance"].min(), df["Attendance"].max(), 100)
ax4.plot(x_line, m*x_line + b, color="#1a1a2e", linewidth=2, linestyle="--", label="Trend")
ax4.set_title("Score vs Attendance (Pass/Fail)", fontweight="bold")
ax4.set_xlabel("Attendance (%)"); ax4.set_ylabel("Score")
ax4.legend(fontsize=9)

# ── Plot 5: Box Plot by Grade ──
ax5 = fig.add_subplot(gs[1, 2])
ax5.set_facecolor("#f0f4ff")
sns.boxplot(data=df, x="Grade", y="Score", order=grade_order,
            palette=["#2ecc71","#3498db","#f1c40f","#e67e22","#e74c3c"], ax=ax5)
ax5.set_title("Score by Grade (Box Plot)", fontweight="bold")
ax5.set_xlabel("Grade"); ax5.set_ylabel("Score")

# ── Plot 6: Pass / Fail Pie ──
ax6 = fig.add_subplot(gs[2, 0])
ax6.set_facecolor("#f0f4ff")
pf_counts = df["Pass_Fail"].value_counts()
ax6.pie(pf_counts, labels=pf_counts.index, autopct="%1.1f%%",
        colors=["#2ecc71","#e74c3c"], startangle=90,
        wedgeprops=dict(edgecolor="white", linewidth=2))
ax6.set_title("Pass vs Fail", fontweight="bold")

# ── Plot 7: Score Band Bar ──
ax7 = fig.add_subplot(gs[2, 1])
ax7.set_facecolor("#f0f4ff")
band_counts = df["Score_Band"].value_counts().sort_index()
colors = ["#e74c3c","#e67e22","#f1c40f","#3498db","#2ecc71"]
bars2 = ax7.bar(band_counts.index.astype(str), band_counts.values, color=colors)
ax7.set_title("Score Band Distribution", fontweight="bold")
ax7.set_xlabel("Score Range"); ax7.set_ylabel("Count")
for bar, val in zip(bars2, band_counts.values):
    ax7.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             str(val), ha="center", va="bottom", fontsize=9, fontweight="bold")

# ── Plot 8: Correlation Heatmap ──
ax8 = fig.add_subplot(gs[2, 2])
ax8.set_facecolor("#f0f4ff")
corr = df[["Age","Score","Attendance"]].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            linewidths=0.5, ax=ax8, cbar_kws={"shrink":0.8})
ax8.set_title("Correlation Heatmap", fontweight="bold")

plt.savefig("/mnt/user-data/outputs/dashboard.png",
            dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
print("\n[8] Dashboard saved → dashboard.png")
plt.show()

# ─────────────────────────────────────────────
# STEP 6: BEFORE vs AFTER MISSING VALUE PLOT
# ─────────────────────────────────────────────
fig2, axes = plt.subplots(1, 2, figsize=(12, 4))
fig2.patch.set_facecolor("#f7f9fc")
fig2.suptitle("Missing Values: Before vs After Cleaning",
              fontsize=14, fontweight="bold")

before_missing = df_raw.isnull().sum()
after_missing  = df.isnull().sum()

axes[0].bar(before_missing.index, before_missing.values, color="#e74c3c")
axes[0].set_title("Before Cleaning", fontweight="bold")
axes[0].set_ylabel("Missing Count")
axes[0].tick_params(axis="x", rotation=30)

axes[1].bar(after_missing.index, after_missing.values, color="#2ecc71")
axes[1].set_title("After Cleaning", fontweight="bold")
axes[1].set_ylabel("Missing Count")
axes[1].tick_params(axis="x", rotation=30)

plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/missing_values_comparison.png",
            dpi=150, bbox_inches="tight")
print("[9] Missing-values comparison saved → missing_values_comparison.png")
plt.show()

print("\n✅  Project Complete!")
print("    Outputs: dashboard.png | missing_values_comparison.png")
