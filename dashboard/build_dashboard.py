"""Builds the one-page results dashboard (screenshots/dashboard.png and dashboard.pdf).

Every number is computed from data/cleaned_data.csv and models/purchase_model.joblib,
so nothing on the dashboard is typed in by hand.
Run from anywhere:  python dashboard/build_dashboard.py
"""
import warnings
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve)

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
def pct(x, nd=1):
    """Percent string rounded half-up (matches how the README rounds), avoiding float artefacts."""
    q = Decimal(1).scaleb(-nd)
    return f"{Decimal(str(round(x * 100, 8))).quantize(q, ROUND_HALF_UP)}%"

BLUE, RED, GREY = "#2f6db5", "#c0504d", "#555555"

# ---------- data and model ----------
df = pd.read_csv(ROOT / "data" / "cleaned_data.csv")
bundle = joblib.load(ROOT / "models" / "purchase_model.joblib")
model, num_cols, cat_cols = bundle["model"], bundle["num_cols"], bundle["cat_cols"]
X, y = df[num_cols + cat_cols], df["Purchase"]
# same split as the notebook (80/20, stratified, random_state=42)
_, X_test, _, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
proba = model.predict_proba(X_test)[:, 1]
pred = (proba >= 0.5).astype(int)

kpis = [
    ("Customers", f"{len(df):,}"),
    ("Purchase rate", pct(y.mean())),
    ("Accuracy", pct(accuracy_score(y_test, pred))),
    ("Precision", pct(precision_score(y_test, pred))),
    ("Recall", pct(recall_score(y_test, pred))),
    ("F1-score", f"{f1_score(y_test, pred):.3f}"),
    ("ROC-AUC", f"{roc_auc_score(y_test, proba):.3f}"),
]

# ---------- figure ----------
fig = plt.figure(figsize=(18, 13))
fig.suptitle("ShopSmart: Customer Purchase Prediction (Logistic Regression) | Results Dashboard",
             fontsize=19, fontweight="bold", y=0.992)
fig.text(0.5, 0.943, "Model metrics are on 2,000 held-out test customers (threshold 0.5). "
         "Segment charts use all 10,000 customers.", ha="center", fontsize=11, color=GREY)
gs = GridSpec(4, 7, figure=fig, height_ratios=[0.5, 2.2, 2.2, 2.2], hspace=0.6, wspace=0.55,
              left=0.14, right=0.97, top=0.91, bottom=0.06)

# KPI cards
for i, (label, value) in enumerate(kpis):
    ax = fig.add_subplot(gs[0, i]); ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, color="#eef3fa", ec=BLUE, lw=1.5))
    ax.text(0.5, 0.62, value, ha="center", va="center", fontsize=22, fontweight="bold", color=BLUE, transform=ax.transAxes)
    ax.text(0.5, 0.2, label, ha="center", va="center", fontsize=11, color=GREY, transform=ax.transAxes)

overall = y.mean() * 100
def rate_bar(ax, col, title, order=None, rot=0):
    g = df.groupby(col)["Purchase"].mean().mul(100)
    g = g.reindex(order) if order is not None else g.sort_values(ascending=False)
    bars = ax.bar(g.index.astype(str), g.values, color=BLUE)
    ax.axhline(overall, color=RED, ls="--", lw=1.2, label=f"Overall {overall:.1f}%")
    for b, v in zip(bars, g.values):
        ax.text(b.get_x() + b.get_width()/2, v + 1, f"{v:.0f}%", ha="center", fontsize=9)
    ax.set_ylim(0, 105); ax.set_ylabel("Purchase rate (%)"); ax.set_title(title, fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", rotation=rot, labelsize=9); ax.legend(fontsize=8, loc="lower right")

# Row 1: segments
ax = fig.add_subplot(gs[1, 0:3]); rate_bar(ax, "Cart_Items", "Purchase rate by items in cart", order=[k for k, n in df.Cart_Items.value_counts().sort_index().items() if n >= 30])
ax.set_xlabel("Items in cart")
ax = fig.add_subplot(gs[1, 3:5]); rate_bar(ax, "Membership_Type", "By membership type", order=["New", "Regular", "Premium"])
ax = fig.add_subplot(gs[1, 5:7]); rate_bar(ax, "Traffic_Source", "By traffic source", rot=25)

# Row 2: evaluation
ax = fig.add_subplot(gs[2, 0:2])
ConfusionMatrixDisplay(confusion_matrix(y_test, pred), display_labels=["No Purchase", "Purchase"]).plot(
    ax=ax, cmap="Blues", colorbar=False, values_format="d")
ax.set_title("Confusion matrix (test set)", fontsize=12, fontweight="bold"); ax.grid(False)

ax = fig.add_subplot(gs[2, 2:4])
fpr, tpr, _ = roc_curve(y_test, proba)
ax.plot(fpr, tpr, lw=2.2, color=BLUE, label=f"Model (AUC = {roc_auc_score(y_test, proba):.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random guess (0.5)")
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.set_title("ROC curve (test set)", fontsize=12, fontweight="bold"); ax.legend(loc="lower right", fontsize=9)

ax = fig.add_subplot(gs[2, 4:7])
d = pd.DataFrame({"p": proba, "a": y_test.values})
d["grp"] = pd.qcut(d["p"].rank(method="first", ascending=False), 10, labels=range(1, 11))
lift = d.groupby("grp")["a"].mean().mul(100)
bars = ax.bar(lift.index.astype(str), lift.values, color=BLUE)
ax.axhline(d["a"].mean()*100, color=RED, ls="--", lw=1.2, label=f"Average {d['a'].mean()*100:.1f}%")
for b, v in zip(bars, lift.values):
    ax.text(b.get_x() + b.get_width()/2, v + 1, f"{v:.0f}%", ha="center", fontsize=8.5)
ax.set_ylim(0, 108); ax.set_xlabel("Customer group (1 = highest predicted probability)")
ax.set_ylabel("Actual purchase rate (%)"); ax.legend(fontsize=9, loc="lower left")
ax.set_title("Does the model rank buyers well? (lift)", fontsize=12, fontweight="bold")

# Row 3: drivers + insights
ax = fig.add_subplot(gs[3, 0:4])
names = [n.replace("num__", "").replace("cat__", "") for n in model.named_steps["prep"].get_feature_names_out()]
odds = pd.Series(np.exp(model.named_steps["clf"].coef_[0]), index=names)
top = pd.concat([odds.sort_values(ascending=False).head(6), odds.sort_values().head(4)]).sort_values()
bars = ax.barh(top.index, top.values, color=[RED if v < 1 else BLUE for v in top.values])
ax.axvline(1, color="black", lw=1)
for b, v in zip(bars, top.values):
    ax.text(v + 0.02, b.get_y() + b.get_height()/2, f"{v:.2f}x", va="center", ha="left", fontsize=9)
ax.set_xlim(0, 2.15); ax.tick_params(axis="y", labelsize=9)
ax.set_xlabel("Odds ratio (above 1 raises the chance of purchase; below 1 lowers it)")
ax.set_title("Top drivers of purchase (odds ratios)", fontsize=12, fontweight="bold")

ax = fig.add_subplot(gs[3, 4:7]); ax.axis("off")
tp = lift.iloc[:2].mean()
cm = confusion_matrix(y_test, pred); tn, fp, fn, tpv = cm.ravel()
cart = df.groupby("Cart_Items")["Purchase"].mean().mul(100)
mem = df.groupby("Membership_Type")["Purchase"].mean().mul(100)
lines = [
    "KEY INSIGHTS",
    f"1. Cart size is the strongest driver: purchase rate\n    rises from {cart.get(0, float('nan')):.0f}% (empty cart) to {df.loc[df.Cart_Items >= 5, "Purchase"].mean()*100:.0f}% (5+ items).",
    f"2. Premium members buy {mem['Premium']:.0f}% vs {mem['New']:.0f}% for New members.",
    f"3. The top 20% of customers by predicted probability\n    bought {tp:.0f}% of the time (average {overall:.0f}%).",
    f"4. The model finds {tpv/(tpv+fn)*100:.0f}% of real buyers but wrongly flags\n    {fp} of {fp+tn} non-buyers: raise the threshold when\n    precision matters more than recall.",
]
ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, color="#f7f7f7", ec="#bbbbbb"))
ax.text(0.04, 0.93, lines[0], fontsize=13, fontweight="bold", color=BLUE, va="top", transform=ax.transAxes)
y0 = 0.80
for ln in lines[1:]:
    ax.text(0.04, y0, ln, fontsize=10.5, va="top", transform=ax.transAxes)
    y0 -= 0.07 * (ln.count("\n") + 1) + 0.045

out = ROOT / "screenshots"; out.mkdir(exist_ok=True)
fig.savefig(out / "dashboard.png", dpi=130)
fig.savefig(out / "dashboard.pdf")
print("saved:", out / "dashboard.png", "and", out / "dashboard.pdf")
print({k: v for k, v in kpis})
