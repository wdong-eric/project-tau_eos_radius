from __future__ import annotations

import subprocess
from io import StringIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import scienceplots  # noqa: F401

plt.style.use(["science", "no-latex"])


REPO_ROOT = Path(__file__).resolve().parents[1]
PLOTS_DIR = REPO_ROOT / "plots"
SOURCE_CSV = PLOTS_DIR / "ppdot_non_glitch_2C_resolved_tau.csv"
OUT_PREFIX = PLOTS_DIR / "ppdot_lnbf_2c_vs_wtn_pipeline"

EXPECTED_ROWS = 286
BAYES_FACTOR_THRESHOLD = 5.0
VALUE_COLUMN = "lnBF_2C_vs_WTN"
ONE_COMPONENT_COLUMN = "lnBF_STRN1C_vs_WTN"


def read_head_csv(path: Path) -> pd.DataFrame:
    repo_relative = path.resolve().relative_to(REPO_ROOT).as_posix()
    csv_text = subprocess.check_output(
        ["git", "show", f"HEAD:{repo_relative}"],
        cwd=REPO_ROOT,
        text=True,
    )
    return pd.read_csv(StringIO(csv_text))


def validate_input_tables(old: pd.DataFrame, new: pd.DataFrame) -> None:
    if len(old) != EXPECTED_ROWS or len(new) != EXPECTED_ROWS:
        raise ValueError(
            "Unexpected row count: "
            f"old={len(old)}, new={len(new)}, expected={EXPECTED_ROWS}"
        )
    if list(old.columns) != list(new.columns):
        raise ValueError("Old and new CSV columns differ.")

    required = {
        "PSRJ",
        VALUE_COLUMN,
        ONE_COMPONENT_COLUMN,
        "selected_model",
        "resolved_tau",
        "tau_flag",
        "log10_tau_s",
        "period_s",
        "period_dot",
    }
    missing = sorted(required - set(new.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    for label, table in [("old", old), ("new", new)]:
        duplicates = sorted(table.loc[table["PSRJ"].duplicated(), "PSRJ"].tolist())
        if duplicates:
            raise ValueError(f"Duplicate PSRJ values in {label} table: {duplicates}")
        values = pd.to_numeric(table[VALUE_COLUMN], errors="coerce")
        invalid = table.loc[~np.isfinite(values), "PSRJ"].tolist()
        if invalid:
            raise ValueError(
                f"Missing or non-finite {VALUE_COLUMN} in {label} table: {invalid}"
            )
        one_component_values = pd.to_numeric(table[ONE_COMPONENT_COLUMN], errors="coerce")
        invalid_1c = table.loc[~np.isfinite(one_component_values), "PSRJ"].tolist()
        if invalid_1c:
            raise ValueError(
                f"Missing or non-finite {ONE_COMPONENT_COLUMN} in {label} table: "
                f"{invalid_1c}"
            )

    old_psrs = set(old["PSRJ"])
    new_psrs = set(new["PSRJ"])
    if old_psrs != new_psrs:
        added = sorted(new_psrs - old_psrs)
        removed = sorted(old_psrs - new_psrs)
        raise ValueError(f"PSRJ sets differ; added={added}, removed={removed}")


def threshold_category(old_above: bool, new_above: bool) -> str:
    if old_above and new_above:
        return "stable_above"
    if (not old_above) and (not new_above):
        return "stable_below"
    if (not old_above) and new_above:
        return "crossed_up"
    return "crossed_down"


def build_comparison_table(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    validate_input_tables(old, new)

    keep = [
        "PSRJ",
        VALUE_COLUMN,
        ONE_COMPONENT_COLUMN,
        "selected_model",
        "resolved_tau",
        "tau_flag",
        "log10_tau_s",
        "period_s",
        "period_dot",
    ]
    comparison = old[keep].merge(
        new[keep],
        on="PSRJ",
        suffixes=("_old", "_new"),
        validate="one_to_one",
    )
    comparison = comparison.rename(
        columns={
            f"{VALUE_COLUMN}_old": "lnBF_2C_vs_WTN_old",
            f"{VALUE_COLUMN}_new": "lnBF_2C_vs_WTN_new",
            f"{ONE_COMPONENT_COLUMN}_old": "lnBF_1C_vs_WTN_old",
            f"{ONE_COMPONENT_COLUMN}_new": "lnBF_1C_vs_WTN_new",
        }
    )
    comparison["delta_lnBF_2C_vs_WTN"] = (
        comparison["lnBF_2C_vs_WTN_new"] - comparison["lnBF_2C_vs_WTN_old"]
    )
    comparison["abs_delta_lnBF_2C_vs_WTN"] = comparison[
        "delta_lnBF_2C_vs_WTN"
    ].abs()
    comparison["old_lnBF_2C_vs_WTN_gt5"] = (
        comparison["lnBF_2C_vs_WTN_old"] > BAYES_FACTOR_THRESHOLD
    )
    comparison["new_lnBF_2C_vs_WTN_gt5"] = (
        comparison["lnBF_2C_vs_WTN_new"] > BAYES_FACTOR_THRESHOLD
    )
    comparison["threshold_category"] = [
        threshold_category(old_above, new_above)
        for old_above, new_above in zip(
            comparison["old_lnBF_2C_vs_WTN_gt5"],
            comparison["new_lnBF_2C_vs_WTN_gt5"],
        )
    ]

    ordered = [
        "PSRJ",
        "lnBF_2C_vs_WTN_old",
        "lnBF_2C_vs_WTN_new",
        "lnBF_1C_vs_WTN_old",
        "lnBF_1C_vs_WTN_new",
        "delta_lnBF_2C_vs_WTN",
        "abs_delta_lnBF_2C_vs_WTN",
        "threshold_category",
        "old_lnBF_2C_vs_WTN_gt5",
        "new_lnBF_2C_vs_WTN_gt5",
        "selected_model_old",
        "selected_model_new",
        "resolved_tau_old",
        "resolved_tau_new",
        "tau_flag_old",
        "tau_flag_new",
        "log10_tau_s_old",
        "log10_tau_s_new",
        "period_s_old",
        "period_s_new",
        "period_dot_old",
        "period_dot_new",
    ]
    return comparison[ordered].sort_values("PSRJ").reset_index(drop=True)


def psr_list(df: pd.DataFrame) -> str:
    if df.empty:
        return "none"
    return ", ".join(df["PSRJ"].tolist())


def write_summary(comparison: pd.DataFrame, out_summary: Path) -> None:
    old_count = int(comparison["old_lnBF_2C_vs_WTN_gt5"].sum())
    new_count = int(comparison["new_lnBF_2C_vs_WTN_gt5"].sum())
    crossed_up = comparison[comparison["threshold_category"].eq("crossed_up")]
    crossed_down = comparison[comparison["threshold_category"].eq("crossed_down")]
    top15 = comparison.nlargest(15, "abs_delta_lnBF_2C_vs_WTN")
    delta = comparison["delta_lnBF_2C_vs_WTN"]

    lines = [
        "2C-vs-WTN pipeline comparison",
        f"source_csv: {SOURCE_CSV.relative_to(REPO_ROOT)}",
        "previous_table: git HEAD",
        "new_table: current working-tree CSV",
        f"common_pulsars: {len(comparison)}",
        f"threshold_rule: strict lnBF_2C_vs_WTN > {BAYES_FACTOR_THRESHOLD:g}",
        f"old_lnBF_2C_vs_WTN_gt5: {old_count}",
        f"new_lnBF_2C_vs_WTN_gt5: {new_count}",
        f"crossed_up_count: {len(crossed_up)}",
        f"crossed_up_psrs: {psr_list(crossed_up)}",
        f"crossed_down_count: {len(crossed_down)}",
        f"crossed_down_psrs: {psr_list(crossed_down)}",
        "",
        "delta_lnBF_2C_vs_WTN_summary:",
        f"mean: {delta.mean():.6g}",
        f"std: {delta.std():.6g}",
        f"min: {delta.min():.6g}",
        f"p05: {delta.quantile(0.05):.6g}",
        f"p25: {delta.quantile(0.25):.6g}",
        f"median: {delta.median():.6g}",
        f"p75: {delta.quantile(0.75):.6g}",
        f"p95: {delta.quantile(0.95):.6g}",
        f"max: {delta.max():.6g}",
        "",
        "top15_abs_delta:",
    ]
    for row in top15.to_dict(orient="records"):
        lines.append(
            f"{row['PSRJ']}: old={row['lnBF_2C_vs_WTN_old']:.6g}, "
            f"new={row['lnBF_2C_vs_WTN_new']:.6g}, "
            f"delta={row['delta_lnBF_2C_vs_WTN']:.6g}, "
            f"category={row['threshold_category']}"
        )

    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text("\n".join(lines) + "\n")


def scatter_limits(comparison: pd.DataFrame) -> tuple[float, float]:
    values = pd.concat(
        [
            comparison["lnBF_2C_vs_WTN_old"],
            comparison["lnBF_2C_vs_WTN_new"],
        ],
        ignore_index=True,
    )
    lower = min(-5.0, float(values.min()) - 3.0)
    upper = max(40.0, float(values.max()) * 1.05)
    return lower, upper


def current_evidence_limits(comparison: pd.DataFrame) -> tuple[float, float]:
    values = pd.concat(
        [
            comparison["lnBF_1C_vs_WTN_new"],
            comparison["lnBF_2C_vs_WTN_new"],
        ],
        ignore_index=True,
    )
    lower = min(-5.0, float(values.min()) - 3.0)
    upper = max(40.0, float(values.max()) * 1.05)
    return lower, upper


def draw_reference_lines(ax: plt.Axes, limits: tuple[float, float]) -> None:
    lower, upper = limits
    ax.axvline(BAYES_FACTOR_THRESHOLD, color="0.25", ls="--", lw=0.9, zorder=0)
    ax.axhline(BAYES_FACTOR_THRESHOLD, color="0.25", ls="--", lw=0.9, zorder=0)
    ax.plot([lower, upper], [lower, upper], color="0.55", lw=0.9, zorder=0)


def plot_scatter(comparison: pd.DataFrame, out_png: Path, out_pdf: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.labelsize": 9.5,
            "axes.titlesize": 10,
            "legend.fontsize": 7.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    colors = {
        "stable_below": "#8C8C8C",
        "stable_above": "#0072B2",
        "crossed_up": "#009E73",
        "crossed_down": "#D55E00",
    }
    labels = {
        "stable_below": r"stable below $\ln \mathcal{BF}=5$",
        "stable_above": r"stable above $\ln \mathcal{BF}=5$",
        "crossed_up": "crossed upward",
        "crossed_down": "crossed downward",
    }
    model_colors = {
        "WTN": "#8C8C8C",
        "non_WTN_ambiguous": "#CC79A7",
        "STRN1C": "#009E73",
        "2C": "#0072B2",
    }
    model_labels = {
        "WTN": "WTN selected",
        "non_WTN_ambiguous": "non-WTN ambiguous",
        "STRN1C": "1C selected",
        "2C": "2C selected",
    }
    model_order = ["WTN", "non_WTN_ambiguous", "STRN1C", "2C"]
    category_order = ["stable_below", "stable_above", "crossed_up", "crossed_down"]
    label_offsets = {
        "J0934-5249": (4, 8),
        "J1356-5521": (4, -13),
        "J1557-4258": (-62, 8),
    }

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.45), constrained_layout=True)
    full_limits = scatter_limits(comparison)
    evidence_limits = current_evidence_limits(comparison)

    ax = axes[0]
    draw_reference_lines(ax, full_limits)
    for category in category_order:
        subset = comparison[comparison["threshold_category"].eq(category)]
        if subset.empty:
            continue
        ax.scatter(
            subset["lnBF_2C_vs_WTN_old"],
            subset["lnBF_2C_vs_WTN_new"],
            s=14,
            color=colors[category],
            edgecolor="none",
            alpha=0.78,
            label=f"{labels[category]} ({len(subset)})",
            zorder=2,
        )

    resolved = comparison[comparison["resolved_tau_new"].astype(bool)]
    ax.scatter(
        resolved["lnBF_2C_vs_WTN_old"],
        resolved["lnBF_2C_vs_WTN_new"],
        s=24,
        facecolors="none",
        edgecolors="black",
        linewidths=0.75,
        alpha=0.9,
        label=rf"current resolved $\tau$ ({len(resolved)})",
        zorder=3,
    )

    crossings = comparison[
        comparison["threshold_category"].isin(["crossed_up", "crossed_down"])
    ]
    for row in crossings.to_dict(orient="records"):
        ax.annotate(
            row["PSRJ"],
            (row["lnBF_2C_vs_WTN_old"], row["lnBF_2C_vs_WTN_new"]),
            xytext=label_offsets.get(row["PSRJ"], (3, 4)),
            textcoords="offset points",
            fontsize=6.8,
            color="0.1",
            zorder=4,
        )

    ax.set_xlim(full_limits)
    ax.set_ylim(full_limits)
    ax.set_xlabel(r"previous $\ln \mathcal{BF}_{\rm 2C,WTN}$")
    ax.set_ylabel(r"new $\ln \mathcal{BF}_{\rm 2C,WTN}$")
    ax.set_title("2C vs WTN: previous to new")
    ax.grid(True, color="0.88", lw=0.55)

    ax = axes[1]
    lower, upper = evidence_limits
    draw_reference_lines(ax, evidence_limits)
    line_x = np.linspace(lower, upper, 1000)
    ax.plot(
        line_x,
        line_x + BAYES_FACTOR_THRESHOLD,
        color="0.72",
        lw=0.75,
        ls=":",
        zorder=0,
    )
    ax.plot(
        line_x,
        line_x - BAYES_FACTOR_THRESHOLD,
        color="0.72",
        lw=0.75,
        ls=":",
        zorder=0,
    )
    for model in model_order:
        subset = comparison[comparison["selected_model_new"].eq(model)]
        if subset.empty:
            continue
        ax.scatter(
            subset["lnBF_1C_vs_WTN_new"],
            subset["lnBF_2C_vs_WTN_new"],
            s=14,
            color=model_colors[model],
            edgecolor="none",
            alpha=0.78,
            label=f"{model_labels[model]} ({len(subset)})",
            zorder=2,
        )
    ax.scatter(
        resolved["lnBF_1C_vs_WTN_new"],
        resolved["lnBF_2C_vs_WTN_new"],
        s=24,
        facecolors="none",
        edgecolors="black",
        linewidths=0.75,
        alpha=0.9,
        label=rf"current resolved $\tau$ ({len(resolved)})",
        zorder=3,
    )
    ax.set_xlim(evidence_limits)
    ax.set_ylim(evidence_limits)
    ax.set_xlabel(r"new $\ln \mathcal{BF}_{\rm 1C,WTN}$")
    ax.set_ylabel(r"new $\ln \mathcal{BF}_{\rm 2C,WTN}$")
    ax.set_title("Current 1C vs 2C evidence")
    ax.grid(True, color="0.88", lw=0.55)

    axes[0].set_xscale("symlog", linthresh=10.0)
    axes[0].set_yscale("symlog", linthresh=10.0)
    axes[1].set_xscale("symlog", linthresh=10.0)
    axes[1].set_yscale("symlog", linthresh=10.0)
    axes[0].legend(loc="best", frameon=False)
    axes[1].legend(loc="best", frameon=False)

    fig.suptitle("2C vs WTN evidence comparison: previous vs new pipeline", y=1.03)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)


def plot_top_delta(comparison: pd.DataFrame, out_png: Path, out_pdf: Path) -> None:
    top = (
        comparison.nlargest(15, "abs_delta_lnBF_2C_vs_WTN")
        .sort_values("abs_delta_lnBF_2C_vs_WTN")
        .copy()
    )
    colors = np.where(top["delta_lnBF_2C_vs_WTN"] >= 0.0, "#0072B2", "#D55E00")

    fig, ax = plt.subplots(figsize=(6.2, 3.9), constrained_layout=True)
    bars = ax.barh(top["PSRJ"], top["delta_lnBF_2C_vs_WTN"], color=colors, alpha=0.82)
    ax.axvline(0.0, color="0.2", lw=0.9)
    ax.set_xlabel(r"new minus previous $\ln \mathcal{BF}_{\rm 2C,WTN}$")
    ax.set_title("Largest absolute 2C-vs-WTN evidence shifts")
    ax.grid(axis="x", color="0.88", lw=0.55)

    min_delta = float(top["delta_lnBF_2C_vs_WTN"].min())
    max_delta = float(top["delta_lnBF_2C_vs_WTN"].max())
    ax.set_xlim(min_delta - 25.0, max_delta + 35.0)
    x_min, x_max = ax.get_xlim()
    span = x_max - x_min
    for bar, value in zip(bars, top["delta_lnBF_2C_vs_WTN"]):
        ha = "left"
        offset = 0.012 * span
        color = "black"
        if value > 10.0:
            ha = "right"
            offset = -0.012 * span
            color = "white"
        elif value < -20.0:
            color = "white"
        elif value < 0.0:
            ha = "right"
            offset = -0.012 * span
        ax.text(
            value + offset,
            bar.get_y() + bar.get_height() / 2.0,
            f"{value:+.1f}",
            va="center",
            ha=ha,
            fontsize=7.3,
            color=color,
        )

    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)


def main() -> None:
    old = read_head_csv(SOURCE_CSV)
    new = pd.read_csv(SOURCE_CSV)
    comparison = build_comparison_table(old, new)

    out_csv = OUT_PREFIX.with_name(f"{OUT_PREFIX.name}_comparison.csv")
    out_summary = OUT_PREFIX.with_name(f"{OUT_PREFIX.name}_summary.txt")
    out_scatter_png = OUT_PREFIX.with_name(f"{OUT_PREFIX.name}_comparison.png")
    out_scatter_pdf = OUT_PREFIX.with_name(f"{OUT_PREFIX.name}_comparison.pdf")
    out_delta_png = OUT_PREFIX.with_name(f"{OUT_PREFIX.name}_delta_top15.png")
    out_delta_pdf = OUT_PREFIX.with_name(f"{OUT_PREFIX.name}_delta_top15.pdf")

    comparison.to_csv(out_csv, index=False)
    write_summary(comparison, out_summary)
    plot_scatter(comparison, out_scatter_png, out_scatter_pdf)
    plot_top_delta(comparison, out_delta_png, out_delta_pdf)

    for path in [
        out_csv,
        out_summary,
        out_scatter_png,
        out_scatter_pdf,
        out_delta_png,
        out_delta_pdf,
    ]:
        print(f"Wrote {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
