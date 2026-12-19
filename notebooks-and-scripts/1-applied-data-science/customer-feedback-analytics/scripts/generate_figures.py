"""Reproduce the two Customer Feedback Analytics figures from the serving export."""

from pathlib import Path

import matplotlib
import pandas as pd

from customer_feedback.config import serving_dir

matplotlib.use("Agg")
import matplotlib.pyplot as plt


output_dir = Path(__file__).resolve().parents[1] / "output" / "figures"
selected_product = "B0967V2TSG"

# Short catalogue labels, keyed by product rather than position in the ranking.
product_labels = {
    "B0967V2TSG": "Hair extension tape",
    "B09TQDGX35": "Teeth colour corrector",
    "B01576R4XC": "Electric nail trimmer",
    "B07PG1PGYY": "Hair elastics",
    "B087GYN931": "Nose and ear trimmer",
    "B01ATPALKO": "Facial wax strips",
    "B071VDGFGG": "Heat-free curlers",
    "B08CTBXX9K": "Brow tint pen",
    "B07QGG5MV2": "Mineral sunscreen",
    "B00E7T212K": "Hairdryer diffuser",
}

blue = "#426D85"
orange = "#B44A2B"
ink = "#18384B"


def load_metrics(directory):
    """Read both CSV files and calculate the share of one- and two-star ratings.

    Inputs:
        directory (Path): Location of the serving export.
    Outputs:
        Ranked products and the selected product's last 12 observed months.
    """
    keys = ["parent_asin", "review_count", "low_rating_count"]
    products = pd.read_csv(directory / "priority_products.csv", usecols=keys)
    monthly = pd.read_csv(
        directory / "priority_product_monthly_metrics.csv",
        usecols=keys + ["review_month"],
        parse_dates=["review_month"],
    )

    if selected_product not in set(products["parent_asin"]):
        raise ValueError(f"Missing case study product {selected_product}.")
    if products["parent_asin"].duplicated().any():
        raise ValueError("Duplicate product identifiers.")
    if monthly.duplicated(["parent_asin", "review_month"]).any():
        raise ValueError("Duplicate product-month observations.")

    for frame in (products, monthly):
        total = frame["review_count"]
        low = frame["low_rating_count"]
        if frame.isna().any().any() or not (total.gt(0) & low.between(0, total)).all():
            raise ValueError("Missing fields or invalid review counts.")
        frame["low_rating_pct"] = 100 * low / total

    products = products.sort_values(
        ["low_rating_pct", "review_count", "parent_asin"],
        ascending=[False, False, True],
    )
    history = monthly.loc[monthly["parent_asin"] == selected_product]
    history = history.sort_values("review_month").tail(12)
    if len(history) != 12:
        raise ValueError("The case study requires 12 observed months.")

    return products, history


def plot_priorities(products):
    """Compare the percentage and number of low ratings in the same order."""
    labels = [product_labels.get(key, key) for key in products["parent_asin"]]
    positions = range(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.9), gridspec_kw={"wspace": 0.14})
    panels = [
        ("low_rating_pct", "Share of low ratings", "{:.1f}%"),
        ("low_rating_count", "Number of low ratings", "{:,.0f}"),
    ]
    for ax, (field, title, fmt) in zip(axes, panels):
        values = products[field]
        maximum = values.max()
        scale = max(maximum, 1)
        colours = [orange if value == maximum else blue for value in values]
        ax.set_title(title, loc="left", size=12, weight="bold", color=ink, pad=10)
        ax.set_xlim(0, scale * 1.27)
        ax.set_ylim(len(labels) - 0.4, -0.6)
        ax.set_yticks(positions, labels if ax is axes[0] else [""] * len(labels))
        ax.set_xticks([])
        ax.barh(positions, values, height=0.55, color=colours)
        for i, value in enumerate(values):
            ax.text(value + scale * 0.03, i, fmt.format(value), va="center", size=10)
    return fig


def plot_monthly(history):
    """Plot the review counts and low-rating percentages on aligned axes."""
    months = history["review_month"].tolist()
    counts = history["review_count"]
    names = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
    positions = range(len(months))
    labels = []
    fig, axes = plt.subplots(
        2, 1, figsize=(10, 4.95), sharex=True, gridspec_kw={"hspace": 0.35}
    )
    titles = ["Review count", "Share of one- and two-star ratings"]
    for ax, title in zip(axes, titles):
        ax.set_title(title, loc="left", size=12, weight="bold", color=ink)
        ax.grid(axis="y", color="#E3E9EC")
        ax.set_axisbelow(True)
        ax.set_xlim(-0.6, len(months) - 0.4)

    for i, month in enumerate(months):
        label = names[month.month - 1]
        if i == 0 or month.year != months[i - 1].year:
            label += f"\n{month.year}"
            if i:
                for ax in axes:
                    ax.axvline(i - 0.5, color="#B5C5CD", ls="--", lw=1)
        labels.append(label)

    ceiling = 10 * ((int(counts.max()) + 9) // 10)
    axes[0].bar(positions, counts, color=blue, width=0.62)
    axes[0].set_ylim(0, 1.16 * ceiling)
    axes[0].set_yticks([0, ceiling / 2, ceiling])
    for i, count in enumerate(counts):
        axes[0].text(i, count + 0.04 * ceiling, str(int(count)), ha="center", size=10)

    axes[1].plot(positions, history["low_rating_pct"].round(2), "o-", color=orange, lw=2)
    axes[1].set_ylim(0, 107)
    ticks = [0, 25, 50, 75, 100]
    axes[1].set_yticks(ticks, [f"{v}%" for v in ticks])
    axes[1].set_xticks(positions, labels)
    return fig


def main():
    products, history = load_metrics(serving_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 11, "text.color": ink, "axes.labelcolor": ink,
        "xtick.color": ink, "ytick.color": ink,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.spines.bottom": False,
        "xtick.major.size": 0, "ytick.major.size": 0,
    })

    print("Customer Feedback Analytics")
    print("<>" * 36)
    print(f"Priority products: {len(products)}")
    print(f"Selected product: {selected_product}")
    print(f"Observed months: {len(history)}")
    for name, figure in [
        ("product-prioritisation", plot_priorities(products)),
        ("monthly-customer-feedback", plot_monthly(history)),
    ]:
        path = output_dir / f"{name}.png"
        figure.savefig(path, dpi=210, bbox_inches="tight", pad_inches=0.18)
        plt.close(figure)
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
