# Customer Segmentation Analysis (RFM + K-Means) - SAM AI Technologies Internship (Task 4)
# Works as a normal script (python customer_segmentation.py) or cell-by-cell in
# VS Code / Jupyter (each "# %%" line starts a new cell).

# %% 1. Import libraries
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import to_hex
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

sns.set_theme(style="whitegrid")
Path("outputs").mkdir(exist_ok=True)

K = 4                 # number of customer segments (see elbow / silhouette charts)
RANDOM_STATE = 42


def money(x):
    return f"£{x:,.0f}"


# %% 2. Load the dataset
# Unzip online+retail.zip -> "Online Retail.xlsx" and put it in the data/ folder.
# Reading the Excel file is slow (1-2 minutes), so a CSV copy is saved the first
# time and used on every later run.
CACHE = Path("data/online_retail.csv")

if CACHE.exists():
    df = pd.read_csv(CACHE, parse_dates=["InvoiceDate"])
    print("Loaded cached CSV:", CACHE)
else:
    files = [p for p in Path("data").glob("*")
             if p.suffix.lower() in (".xlsx", ".xls", ".csv") and "online" in p.name.lower()]
    if not files:
        raise FileNotFoundError("Put 'Online Retail.xlsx' inside the data/ folder.")
    print("Reading", files[0], "(this can take 1-2 minutes)...")
    if files[0].suffix.lower() == ".csv":
        try:
            df = pd.read_csv(files[0], parse_dates=["InvoiceDate"])
        except UnicodeDecodeError:
            df = pd.read_csv(files[0], parse_dates=["InvoiceDate"], encoding="latin-1")
    else:
        df = pd.read_excel(files[0])
    df.to_csv(CACHE, index=False)

print("Shape:", df.shape)
print(df.head())
print(df.info())

# %% 3. Data cleaning
print("Missing values:\n", df.isnull().sum())
rows_before = len(df)

df["InvoiceNo"] = df["InvoiceNo"].astype(str)
df = df.dropna(subset=["CustomerID"])                      # RFM needs a customer
df = df[~df["InvoiceNo"].str.startswith("C")]              # remove cancelled invoices
df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]      # remove returns / bad prices
df = df.drop_duplicates()

df["CustomerID"] = df["CustomerID"].astype(int)
df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

print(f"Rows: {rows_before:,} -> {len(df):,} after cleaning")
print(f"Customers: {df['CustomerID'].nunique():,} | Invoices: {df['InvoiceNo'].nunique():,}")
print(f"Period: {df['InvoiceDate'].min().date()} to {df['InvoiceDate'].max().date()}")

# %% 4. Purchasing behaviour overview
total_revenue = df["TotalPrice"].sum()
n_invoices = df["InvoiceNo"].nunique()
aov = total_revenue / n_invoices
print(f"Total revenue: {money(total_revenue)} | Average order value: {money(aov)}")

monthly_rev = df.set_index("InvoiceDate").resample("MS")["TotalPrice"].sum()
country_rev = df.groupby("Country")["TotalPrice"].sum().sort_values(ascending=False).head(10)
top_products = df.groupby("Description")["Quantity"].sum().sort_values(ascending=False).head(10)
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
orders_by_day = (
    df.assign(day=df["InvoiceDate"].dt.day_name())
    .groupby("day")["InvoiceNo"].nunique().reindex(DAYS, fill_value=0)
)

fig, axes = plt.subplots(2, 2, figsize=(15, 10))
axes[0, 0].plot(monthly_rev.index, monthly_rev.values, marker="o", color="#1f77b4")
axes[0, 0].set_title("Monthly Revenue")
axes[0, 0].set_ylabel("Revenue (£)")

sns.barplot(x=country_rev.values, y=country_rev.index, hue=country_rev.index,
            palette="Blues_r", legend=False, ax=axes[0, 1])
axes[0, 1].set_title("Top 10 Countries by Revenue")
axes[0, 1].set_xlabel("Revenue (£)")
axes[0, 1].set_ylabel("")

labels = [n if len(n) <= 32 else n[:29] + "..." for n in top_products.index]
sns.barplot(x=top_products.values, y=labels, hue=labels, palette="Greens_r",
            legend=False, ax=axes[1, 0])
axes[1, 0].set_title("Top 10 Products by Quantity Sold")
axes[1, 0].set_xlabel("Units sold")
axes[1, 0].set_ylabel("")

axes[1, 1].bar(orders_by_day.index, orders_by_day.values, color="#9467bd")
axes[1, 1].set_title("Number of Orders by Day of Week")
axes[1, 1].tick_params(axis="x", rotation=30)

plt.tight_layout()
plt.savefig("outputs/01_purchasing_behavior.png", dpi=150)
plt.show()

# %% 5. Calculate RFM values for each customer
# Snapshot date = one day after the last transaction in the data
snapshot = df["InvoiceDate"].max() + pd.Timedelta(days=1)

rfm = df.groupby("CustomerID").agg(
    Recency=("InvoiceDate", lambda x: (snapshot - x.max()).days),   # days since last purchase
    Frequency=("InvoiceNo", "nunique"),                             # number of orders
    Monetary=("TotalPrice", "sum"),                                 # total spend
)
print(rfm.describe().round(2))

# %% 6. Prepare data for K-Means (log transform fixes skew, then scale)
rfm_log = np.log1p(rfm[["Recency", "Frequency", "Monetary"]])
X = StandardScaler().fit_transform(rfm_log)

# %% 7. Choose K - Elbow method and Silhouette score
k_range = range(2, 9)
inertias, silhouettes = [], []
for k in k_range:
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X, km.labels_))
    print(f"k={k}  inertia={km.inertia_:,.0f}  silhouette={silhouettes[-1]:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].plot(list(k_range), inertias, marker="o")
axes[0].axvline(K, color="red", linestyle="--", label=f"chosen K = {K}")
axes[0].set_title("Elbow Method")
axes[0].set_xlabel("Number of clusters (k)")
axes[0].set_ylabel("Inertia")
axes[0].legend()

axes[1].plot(list(k_range), silhouettes, marker="o", color="green")
axes[1].axvline(K, color="red", linestyle="--")
axes[1].set_title("Silhouette Score")
axes[1].set_xlabel("Number of clusters (k)")
axes[1].set_ylabel("Score")

plt.tight_layout()
plt.savefig("outputs/02_elbow_silhouette.png", dpi=150)
plt.show()

# %% 8. Apply K-Means clustering
kmeans = KMeans(n_clusters=K, n_init=10, random_state=RANDOM_STATE)
rfm["Cluster"] = kmeans.fit_predict(X)

# %% 9. Name the segments (High-Value, Regular, At-Risk, Inactive)
# Score each cluster: low recency (recent) + high frequency + high monetary = best
profile = rfm.groupby("Cluster")[["Recency", "Frequency", "Monetary"]].mean()
z = (profile - profile.mean()) / profile.std(ddof=0)
score = -z["Recency"] + z["Frequency"] + z["Monetary"]
ranked = score.sort_values(ascending=False).index.tolist()

NAMES = {
    3: ["High-Value", "Regular", "Inactive"],
    4: ["High-Value", "Regular", "At-Risk", "Inactive"],
    5: ["Champions", "High-Value", "Regular", "At-Risk", "Inactive"],
}
names = NAMES.get(K, [f"Segment {i + 1}" for i in range(K)])     # best -> worst
cluster_to_name = {c: names[i] for i, c in enumerate(ranked)}
rfm["Segment"] = rfm["Cluster"].map(cluster_to_name)

colors = dict(zip(names, [to_hex(c) for c in sns.color_palette("RdYlGn", K)][::-1]))

# %% 10. Segment summary
seg = rfm.groupby("Segment").agg(
    Customers=("Recency", "size"),
    Avg_Recency=("Recency", "mean"),
    Avg_Frequency=("Frequency", "mean"),
    Avg_Monetary=("Monetary", "mean"),
    Total_Revenue=("Monetary", "sum"),
).reindex(names).round(1)
seg["Customers_%"] = (seg["Customers"] / seg["Customers"].sum() * 100).round(1)
seg["Revenue_%"] = (seg["Total_Revenue"] / seg["Total_Revenue"].sum() * 100).round(1)
print(seg)

seg.to_csv("outputs/segment_summary.csv")
rfm.reset_index().to_csv("outputs/rfm_customers.csv", index=False)

# %% 11. Dashboard (static PNG)
fig = plt.figure(figsize=(18, 11))
gs = fig.add_gridspec(2, 3)
palette = [colors[n] for n in names]

ax = fig.add_subplot(gs[0, 0])
ax.bar(names, seg["Customers"], color=palette)
ax.set_title("Customers per Segment")
for i, v in enumerate(seg["Customers"]):
    ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontweight="bold")

ax = fig.add_subplot(gs[0, 1])
ax.pie(seg["Total_Revenue"], labels=names, colors=palette, autopct="%1.1f%%", startangle=90)
ax.set_title("Revenue Share by Segment")

ax = fig.add_subplot(gs[0, 2])
ax.bar(names, seg["Avg_Recency"], color=palette)
ax.set_title("Average Recency (days since last purchase)")

ax = fig.add_subplot(gs[1, 0])
ax.bar(names, seg["Avg_Frequency"], color=palette)
ax.set_title("Average Frequency (number of orders)")

ax = fig.add_subplot(gs[1, 1])
ax.bar(names, seg["Avg_Monetary"], color=palette)
ax.set_title("Average Monetary Value (£ spent)")

ax = fig.add_subplot(gs[1, 2])
for n in names:
    s = rfm[rfm["Segment"] == n]
    ax.scatter(s["Recency"], s["Monetary"], s=12, alpha=0.6, color=colors[n], label=n)
ax.set_yscale("log")
ax.set_title("Recency vs Monetary (log scale)")
ax.set_xlabel("Recency (days)")
ax.set_ylabel("Monetary (£)")
ax.legend()

fig.suptitle("Customer Segmentation Dashboard (RFM + K-Means)", fontsize=18, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("outputs/03_customer_segmentation_dashboard.png", dpi=150)
plt.show()

# %% 12. Extra charts - RFM heatmap and distributions
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
heat = seg[["Avg_Recency", "Avg_Frequency", "Avg_Monetary"]]
heat_norm = (heat - heat.min()) / (heat.max() - heat.min())
sns.heatmap(heat_norm, annot=heat.round(0), fmt=".0f", cmap="YlGnBu", ax=axes[0])
axes[0].set_title("Segment Profile (colour = relative level, numbers = actual)")

sns.boxplot(data=rfm, x="Segment", y="Monetary", order=names, hue="Segment",
            palette=colors, legend=False, ax=axes[1])
axes[1].set_yscale("log")
axes[1].set_title("Spend Distribution by Segment (log scale)")
plt.tight_layout()
plt.savefig("outputs/04_segment_profile.png", dpi=150)
plt.show()

# %% 13. Interactive dashboard (HTML) - optional, needs: pip install plotly
try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=2, cols=2,
        specs=[[{"type": "domain"}, {"type": "xy"}], [{"type": "xy"}, {"type": "xy"}]],
        subplot_titles=("Customers per Segment", "Revenue Share (%) by Segment",
                        "Frequency vs Monetary (hover for CustomerID)", "Average Recency (days)"),
    )
    fig.add_trace(go.Pie(labels=names, values=seg["Customers"], hole=0.4,
                         marker=dict(colors=palette)), row=1, col=1)
    fig.add_trace(go.Bar(x=names, y=seg["Revenue_%"], marker_color=palette,
                         showlegend=False), row=1, col=2)
    for n in names:
        s = rfm[rfm["Segment"] == n]
        fig.add_trace(go.Scatter(x=s["Frequency"], y=s["Monetary"], mode="markers", name=n,
                                 text=s.index, marker=dict(color=colors[n], size=6, opacity=0.6)),
                      row=2, col=1)
    fig.add_trace(go.Bar(x=names, y=seg["Avg_Recency"], marker_color=palette,
                         showlegend=False), row=2, col=2)
    fig.update_xaxes(type="log", title_text="Frequency (orders)", row=2, col=1)
    fig.update_yaxes(type="log", title_text="Monetary (£)", row=2, col=1)
    fig.update_layout(title="Customer Segmentation Dashboard", height=850, template="plotly_white")
    fig.write_html("outputs/customer_dashboard.html", include_plotlyjs="cdn")
    print("Interactive dashboard saved: outputs/customer_dashboard.html")
except ImportError:
    print("plotly not installed - skipped HTML dashboard (pip install plotly to enable)")

# %% 14. Key insights (copy into your README / LinkedIn post)
print("\n===== KEY INSIGHTS =====")
print(f"1. {rfm.shape[0]:,} customers analysed | revenue {money(total_revenue)} | "
      f"average order value {money(aov)}")
top = seg.loc[names[0]]
print(f"2. '{names[0]}' customers are {top['Customers_%']}% of the base "
      f"but generate {top['Revenue_%']}% of revenue")
low = seg.loc[names[-1]]
print(f"3. '{names[-1]}' customers: {low['Customers_%']}% of the base, average recency "
      f"{low['Avg_Recency']:.0f} days, {low['Revenue_%']}% of revenue")
print(f"4. Best-selling product (units): {top_products.index[0]}")
print(f"5. Top country by revenue: {country_rev.index[0]} "
      f"({country_rev.iloc[0] / total_revenue:.1%} of revenue)")
print(f"6. Peak revenue month: {monthly_rev.idxmax():%B %Y}")
