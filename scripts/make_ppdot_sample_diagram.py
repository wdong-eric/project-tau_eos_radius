from __future__ import annotations

import argparse
import ast
import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scienceplots  # noqa: F401
from matplotlib.colors import LinearSegmentedColormap, Normalize

plt.style.use(["science", "no-latex"])


REPO_ROOT = Path(__file__).resolve().parents[1]
POPULATION_REPO_ROOT = REPO_ROOT.parent / "project-psrtim_population"
RESULT_ROOT_2C_OLD = (
    POPULATION_REPO_ROOT
    / "results-utmost"
    / "outdirDR1nlive2e3"
    / "s917-nw20-r8-tau2_9-Qc30_14-Qs30_14-lag2-EFAC0_4-EQUAD40_2-omgc_0"
)
RESULT_ROOT_2C = REPO_ROOT / "results-utmost" / "strn2c"
# RESULT_ROOT_WTN_OLD = (
#     POPULATION_REPO_ROOT
#     / "results-utmost"
#     / "outdirDR1_nullWTN"
#     / "omgc_0-omgc_dot-EFAC-EQUAD"
# )
RESULT_ROOT_WTN = REPO_ROOT / "results-utmost" / "wtn1c"
RESULT_ROOT_STRN1C = REPO_ROOT / "results-utmost" / "strn1c"
PLOTS_DIR = REPO_ROOT / "plots"

NON_GLITCH_EXCLUDED_PULSARS = {
    "J0820-1350",
    "J1705-1906",
    "J1825-0935",
    "J1835-1020",
    "J1845-0743",
    "J1847-0402",
    "J2346-0609",
}
TAU_FLAG_BY_DIST = {"pky": "Y", "rr": "RR", "-": "N"}
STRN_STATUS_OK = "ok"
STRN_STATUS_MISSING_RESULTS = "missing_ns_results"
MODEL_2C = "2C"
MODEL_STRN1C = "STRN1C"
MODEL_WTN = "WTN"
MODEL_NON_WTN_AMBIGUOUS = "non_WTN_ambiguous"

EXPECTED_ALL = 286
EXPECTED_RESOLVED_TAU = 33
BAYES_FACTOR_THRESHOLD = 5.0


def median_from_quantile_triplet(value: object) -> float:
    if pd.isna(value) or value == "-":
        return float("nan")
    values = ast.literal_eval(str(value))
    if not isinstance(values, list) or len(values) != 3:
        raise ValueError(f"Expected a three-element quantile list, got {value!r}")
    return float(values[0])


def result_file_for_pulsar(root: Path, psr_name: str, filename: str) -> Path:
    matches = sorted(root.glob(f"outdir*_{psr_name}/{filename}"))
    if len(matches) != 1:
        raise ValueError(
            f"Expected one result file matching {root}/outdir*_{psr_name}/{filename}, "
            f"found {len(matches)}."
        )
    return matches[0]


def read_bilby_log_evidence(path: Path) -> float:
    with path.open() as handle:
        result = json.load(handle)
    if "log_evidence" not in result:
        raise ValueError(f"Missing log_evidence in {path}")
    return float(result["log_evidence"])


def read_nested_log_evidence(path: Path) -> float:
    if not path.exists():
        raise FileNotFoundError(f"Missing nested results file: {path}")
    from psrspin.inference.nested import load_nested_results

    results = load_nested_results(str(path))
    return float(results.log_Z_mean)


def read_wtn_log_evidence(root: Path, psr_name: str) -> float:
    return read_nested_log_evidence(root / psr_name / "ns_results.json")


def read_strn_log_evidence(root: Path, psr_name: str) -> tuple[float, str]:
    result_path = root / psr_name / "ns_results.json"
    if not result_path.exists():
        return float("nan"), STRN_STATUS_MISSING_RESULTS
    return read_nested_log_evidence(result_path), STRN_STATUS_OK


def read_model_comparison_rows(model_comparison_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(model_comparison_csv)
    required = {"PSRJ", "omgc_0", "omgc_dot", "logq_tau", "log_tau-dist"}
    missing_columns = sorted(required - set(df.columns))
    if missing_columns:
        raise ValueError(
            f"Missing columns in {model_comparison_csv}: {missing_columns}"
        )
    duplicates = df.loc[df["PSRJ"].duplicated(), "PSRJ"].tolist()
    if duplicates:
        raise ValueError(f"Duplicate pulsars in {model_comparison_csv}: {duplicates}")

    df = df.loc[~df["PSRJ"].isin(NON_GLITCH_EXCLUDED_PULSARS)].copy()
    unknown_tau_flags = sorted(set(df["log_tau-dist"]) - set(TAU_FLAG_BY_DIST))
    if unknown_tau_flags:
        raise ValueError(f"Unexpected log_tau-dist values: {unknown_tau_flags}")
    return df


def build_three_model_sample(
    *,
    result_root_2c: Path,
    result_root_wtn: Path,
    result_root_strn1c: Path,
) -> pd.DataFrame:
    model_comparison_csv = RESULT_ROOT_2C_OLD / "model_comparison.csv"
    df = read_model_comparison_rows(model_comparison_csv)

    rows = []
    for row in df.to_dict(orient="records"):
        psr_name = row["PSRJ"]
        # log_evidence_2c = read_bilby_log_evidence(
        #     result_file_for_pulsar(result_root_2c, psr_name, f"{psr_name}_result.json")
        # )
        log_evidence_2c = read_wtn_log_evidence(result_root_2c, psr_name)
        log_evidence_wtn = read_wtn_log_evidence(result_root_wtn, psr_name)
        log_evidence_strn, strn_evidence_status = read_strn_log_evidence(
            result_root_strn1c, psr_name
        )
        ln_bf_2c_vs_wtn = log_evidence_2c - log_evidence_wtn
        ln_bf_2c_vs_strn = (
            log_evidence_2c - log_evidence_strn
            if strn_evidence_status == STRN_STATUS_OK
            else float("nan")
        )
        ln_bf_strn_vs_wtn = (
            log_evidence_strn - log_evidence_wtn
            if strn_evidence_status == STRN_STATUS_OK
            else float("nan")
        )
        ln_bf_strn_vs_2c = (
            log_evidence_strn - log_evidence_2c
            if strn_evidence_status == STRN_STATUS_OK
            else float("nan")
        )
        if strn_evidence_status == STRN_STATUS_OK:
            wtn_rejected = (
                max(ln_bf_2c_vs_wtn, ln_bf_strn_vs_wtn) > BAYES_FACTOR_THRESHOLD
            )
        else:
            wtn_rejected = ln_bf_2c_vs_wtn > BAYES_FACTOR_THRESHOLD

        if not wtn_rejected:
            selected_model = MODEL_WTN
        elif strn_evidence_status != STRN_STATUS_OK:
            selected_model = MODEL_NON_WTN_AMBIGUOUS
        elif ln_bf_2c_vs_strn > BAYES_FACTOR_THRESHOLD:
            selected_model = MODEL_2C
        elif ln_bf_strn_vs_2c > BAYES_FACTOR_THRESHOLD:
            selected_model = MODEL_STRN1C
        else:
            selected_model = MODEL_NON_WTN_AMBIGUOUS

        WTN_favoured = selected_model == MODEL_WTN
        two_component_favoured = selected_model == MODEL_2C
        one_component_favoured = selected_model == MODEL_STRN1C
        non_wtn_ambiguous = selected_model == MODEL_NON_WTN_AMBIGUOUS
        tau_flag = TAU_FLAG_BY_DIST[row["log_tau-dist"]]
        rows.append(
            {
                "PSRJ": psr_name,
                "omgc_0": float(row["omgc_0"]),
                "omgc_dot": float(row["omgc_dot"]),
                "period_s": 2.0 * np.pi / float(row["omgc_0"]),
                "period_dot": -2.0
                * np.pi
                * float(row["omgc_dot"])
                / float(row["omgc_0"]) ** 2,
                "selected_model": selected_model,
                "lnBF": ln_bf_2c_vs_wtn,
                "log_evidence_WTN": log_evidence_wtn,
                "log_evidence_STRN1C": log_evidence_strn,
                "log_evidence_2C": log_evidence_2c,
                "lnBF_2C_vs_WTN": ln_bf_2c_vs_wtn,
                "lnBF_2C_vs_STRN1C": ln_bf_2c_vs_strn,
                "lnBF_STRN1C_vs_WTN": ln_bf_strn_vs_wtn,
                "lnBF_STRN1C_vs_2C": ln_bf_strn_vs_2c,
                "tau_flag": tau_flag,
                "log10_tau_s": median_from_quantile_triplet(row["logq_tau"]),
                "two_component_favoured": two_component_favoured,
                "one_component_favoured": one_component_favoured,
                "non_wtn_ambiguous": non_wtn_ambiguous,
                "WTN_favoured": WTN_favoured,
                "resolved_tau": tau_flag == "Y",
                "strn_evidence_status": strn_evidence_status,
            }
        )

    sample = pd.DataFrame(rows)
    invalid = sample.loc[
        (sample["period_s"] <= 0.0) | (sample["period_dot"] <= 0.0),
        ["PSRJ", "period_s", "period_dot"],
    ]
    if not invalid.empty:
        raise ValueError(
            f"Non-positive P or Pdot values:\n{invalid.to_string(index=False)}"
        )
    missing_tau = sample.loc[sample["log10_tau_s"].isna(), "PSRJ"].tolist()
    if missing_tau:
        raise ValueError(f"Missing log10 tau medians: {missing_tau}")

    missing_strn = sample.loc[
        sample["strn_evidence_status"].eq(STRN_STATUS_MISSING_RESULTS), "PSRJ"
    ].tolist()
    if missing_strn:
        warnings.warn(
            "Missing finalized STRN1C ns_results.json for "
            f"{missing_strn}; STRN evidence and 2C-vs-STRN lnBF are NaN, "
            "and rows can only be classified as WTN or non_WTN_ambiguous.",
            RuntimeWarning,
            stacklevel=2,
        )
    return sample


def check_counts(
    df: pd.DataFrame,
    *,
    expected_all: int,
    expected_tau: int,
) -> None:
    n_all = len(df)
    n_tau = int(df["resolved_tau"].sum())
    if (n_all, n_tau) != (
        expected_all,
        expected_tau,
    ):
        raise ValueError(
            "Sample counts changed: "
            f"all={n_all}, resolved_tau={n_tau}; "
            f"expected {(expected_all, expected_tau)}"
        )


def resolved_tau_colormap() -> LinearSegmentedColormap:
    colors = plt.get_cmap("viridis")(np.linspace(0.05, 0.72, 256))
    return LinearSegmentedColormap.from_list("resolved_tau_purple_blue_green", colors)


def draw_reference_lines(
    ax: plt.Axes,
    period_limits: tuple[float, float],
    pdot_limits: tuple[float, float],
) -> None:
    periods = np.geomspace(*period_limits, 300)
    for age_yr in [1e5, 1e7, 1e9, 1e11]:
        pdot = periods / (2.0 * age_yr * 365.25 * 86400.0)
        ax.plot(periods, pdot, color="0.82", lw=0.6, zorder=0)
        ax.text(
            periods[-1] * 0.92,
            pdot[-1] * 1.05,
            rf"$\tau_c=10^{{{int(np.log10(age_yr))}}}$ yr",
            ha="right",
            va="bottom",
            fontsize=6.5,
            color="0.45",
        )
    for b_gauss in [1e9, 1e11, 1e13, 1e14]:
        pdot = (b_gauss / 3.2e19) ** 2 / periods
        ax.plot(periods, pdot, color="0.88", lw=0.6, ls="--", zorder=0)
        label_inside = (pdot > pdot_limits[0] * 2.5) & (pdot < pdot_limits[1] / 20.0)
        if not np.any(label_inside):
            continue
        label_index = np.flatnonzero(label_inside)[0]
        ax.text(
            periods[label_index],
            pdot[label_index] * 1.08,
            rf"$B=10^{{{int(np.log10(b_gauss))}}}$ G",
            ha="left",
            va="bottom",
            fontsize=6.5,
            color="0.5",
            rotation=-22,
        )


def make_plot(df: pd.DataFrame, out_png: Path, out_pdf: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(figsize=(5.7, 3.8), constrained_layout=True)

    period_limits = (0.0016, 20.0)
    pdot_limits = (3e-22, 3e-10)
    draw_reference_lines(ax, period_limits, pdot_limits)

    all_sample = df
    WTN_sample = df[df["WTN_favoured"]]
    one_component = df[df["one_component_favoured"]]
    two_component = df[df["two_component_favoured"]]
    non_wtn_ambiguous = df[df["non_wtn_ambiguous"]]
    resolved_tau = df[df["resolved_tau"]]

    colors = {
        "WTN": "#9E9E9E",  # grey
        "ambiguous": "#CC79A7",  # muted purple
        "1C": "#0072B2",  # blue
        "2C": "#0072B2",  # same family as 1C
    }

    # Null model
    ax.scatter(
        WTN_sample["period_s"],
        WTN_sample["period_dot"],
        s=18,
        facecolor=colors["WTN"],
        edgecolor="none",
        alpha=0.45,
        label=f"WTN favoured ({len(WTN_sample)})",
        zorder=1,
    )
    # Ambiguous non-WTN
    ax.scatter(
        non_wtn_ambiguous["period_s"],
        non_wtn_ambiguous["period_dot"],
        s=15,
        marker="D",
        facecolor=colors["ambiguous"],
        edgecolor="none",
        alpha=0.65,
        label=rf"non-WTN ambiguous ({len(non_wtn_ambiguous)})",
        zorder=1.5,
    )
    # 1C: simple filled circle
    ax.scatter(
        one_component["period_s"],
        one_component["period_dot"],
        s=18,
        marker="o",
        facecolor=colors["1C"],
        edgecolor="none",
        alpha=0.95,
        label=rf"1C favoured ({len(one_component)})",
        zorder=2,
    )
    # 2C: filled circle with black edge
    ax.scatter(
        two_component["period_s"],
        two_component["period_dot"],
        s=16,
        facecolor=colors["2C"],
        edgecolor="black",
        linewidth=0.9,
        alpha=0.95,
        label=rf"2C favoured ({len(two_component)})",
        zorder=3,
    )
    if resolved_tau.empty:
        tau_points = None
    else:
        tau_norm = Normalize(
            vmin=float(np.floor(resolved_tau["log10_tau_s"].min() * 2.0) / 2.0),
            vmax=float(np.ceil(resolved_tau["log10_tau_s"].max() * 2.0) / 2.0),
        )
        tau_points = ax.scatter(
            resolved_tau["period_s"],
            resolved_tau["period_dot"],
            c=resolved_tau["log10_tau_s"],
            cmap=resolved_tau_colormap(),
            norm=tau_norm,
            s=16,
            marker="*",
            edgecolor="none",
            linewidth=0.55,
            alpha=0.95,
            label=rf"resolved $\tau$ posterior ({len(resolved_tau)})",
            zorder=3,
        )
    if tau_points is not None:
        cbar = fig.colorbar(tau_points, ax=ax, pad=0.015, shrink=0.88)
        cbar.set_label(r"median $\log_{10}(\tau / {\rm s})$")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(period_limits)
    ax.set_ylim(pdot_limits)
    ax.set_xlabel(r"Spin period, $P$ [s]")
    ax.set_ylabel(r"Period derivative, $\dot{P}$")
    ax.legend(loc="lower right", frameon=True, framealpha=0.96, borderpad=0.5)
    ax.set_title(f"UTMOST non-glitch sample ({len(all_sample)})", fontsize=10.5)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)


def write_selected_model_list(df: pd.DataFrame, out_model_list: Path) -> None:
    model_order = [MODEL_2C, MODEL_STRN1C, MODEL_NON_WTN_AMBIGUOUS, MODEL_WTN]
    lines = [
        "Pulsars grouped by selected_model",
        f"selection_rule_threshold_lnBF: {BAYES_FACTOR_THRESHOLD:g}",
        "",
    ]
    for model in model_order:
        pulsars = sorted(df.loc[df["selected_model"].eq(model), "PSRJ"].tolist())
        lines.append(f"{model} ({len(pulsars)})")
        lines.extend(pulsars)
        lines.append("")
    out_model_list.parent.mkdir(parents=True, exist_ok=True)
    out_model_list.write_text("\n".join(lines).rstrip() + "\n")


def write_outputs(
    df: pd.DataFrame, out_csv: Path, out_summary: Path, out_model_list: Path
) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    ordered = [
        "PSRJ",
        "period_s",
        "period_dot",
        "selected_model",
        "lnBF",
        "log_evidence_WTN",
        "log_evidence_STRN1C",
        "log_evidence_2C",
        "lnBF_2C_vs_WTN",
        "lnBF_2C_vs_STRN1C",
        "lnBF_STRN1C_vs_WTN",
        "lnBF_STRN1C_vs_2C",
        "tau_flag",
        "log10_tau_s",
        "two_component_favoured",
        "one_component_favoured",
        "non_wtn_ambiguous",
        "resolved_tau",
        "strn_evidence_status",
    ]
    df[ordered].sort_values(["period_s", "PSRJ"]).to_csv(out_csv, index=False)

    selected_2c = df[df["two_component_favoured"]]
    selected_1c = df[df["one_component_favoured"]]
    ambiguous = df[df["non_wtn_ambiguous"]]
    resolved = df[df["resolved_tau"]]
    selected_2c_resolved = selected_2c[selected_2c["resolved_tau"]]
    selected_1c_resolved = selected_1c[selected_1c["resolved_tau"]]
    ambiguous_resolved = ambiguous[ambiguous["resolved_tau"]]
    missing_strn = df.loc[
        df["strn_evidence_status"].eq(STRN_STATUS_MISSING_RESULTS), "PSRJ"
    ].tolist()
    lines = [
        f"non_glitch_sample: {len(df)}",
        f"two_component_favoured_three_model_rule: {len(selected_2c)}",
        f"one_component_favoured_three_model_rule: {len(selected_1c)}",
        f"non_wtn_ambiguous_hierarchy: {len(ambiguous)}",
        f"resolved_tau_peaky_Y_regardless_model_selection: {len(resolved)}",
        f"resolved_tau_peaky_Y_within_selected_two_component: {len(selected_2c_resolved)}",
        f"resolved_tau_peaky_Y_within_selected_one_component: {len(selected_1c_resolved)}",
        f"resolved_tau_peaky_Y_within_non_wtn_ambiguous: {len(ambiguous_resolved)}",
        f"selection_rule_threshold_lnBF: {BAYES_FACTOR_THRESHOLD:g}",
        "selection_rule: WTN if neither non-WTN model beats WTN by the threshold; "
        "otherwise 2C if lnBF_2C_vs_STRN1C exceeds threshold; "
        "otherwise STRN1C if lnBF_STRN1C_vs_2C exceeds threshold; "
        "otherwise non_WTN_ambiguous. Rows missing STRN1C ns_results.json become "
        "non_WTN_ambiguous if 2C beats WTN by the threshold.",
        "resolved_tau_log10_tau_s_range: "
        f"{resolved['log10_tau_s'].min():.2f} to {resolved['log10_tau_s'].max():.2f}",
        f"missing_strn1c_ns_results: {len(missing_strn)}",
        "missing_strn1c_psrs: " + ", ".join(missing_strn),
        "",
        "selected_model_counts:",
        df["selected_model"].value_counts().sort_index().to_string(),
        "",
        "tau_flag_counts:",
        df["tau_flag"].value_counts().sort_index().to_string(),
        "",
        "strn_evidence_status_counts:",
        df["strn_evidence_status"].value_counts().sort_index().to_string(),
    ]
    out_summary.write_text("\n".join(lines) + "\n")
    write_selected_model_list(df, out_model_list)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Make the P-Pdot diagram for the UTMOST non-glitch sample."
    )
    parser.add_argument("--result-root-2c", type=Path, default=RESULT_ROOT_2C)
    parser.add_argument("--result-root-wtn", type=Path, default=RESULT_ROOT_WTN)
    parser.add_argument("--result-root-strn1c", type=Path, default=RESULT_ROOT_STRN1C)
    parser.add_argument(
        "--out-png",
        type=Path,
        default=PLOTS_DIR / "ppdot_non_glitch_2C_resolved_tau.png",
    )
    parser.add_argument(
        "--out-pdf",
        type=Path,
        default=PLOTS_DIR / "ppdot_non_glitch_2C_resolved_tau.pdf",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=PLOTS_DIR / "ppdot_non_glitch_2C_resolved_tau.csv",
    )
    parser.add_argument(
        "--out-summary",
        type=Path,
        default=PLOTS_DIR / "ppdot_non_glitch_2C_resolved_tau_summary.txt",
    )
    parser.add_argument(
        "--out-selected-model-list",
        type=Path,
        default=PLOTS_DIR / "ppdot_non_glitch_2C_resolved_tau_selected_models.txt",
    )
    parser.add_argument("--expected-all", type=int, default=EXPECTED_ALL)
    parser.add_argument(
        "--expected-resolved-tau", type=int, default=EXPECTED_RESOLVED_TAU
    )
    return parser


def display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def main() -> None:
    args = build_argument_parser().parse_args()
    df = build_three_model_sample(
        result_root_2c=args.result_root_2c,
        result_root_wtn=args.result_root_wtn,
        result_root_strn1c=args.result_root_strn1c,
    )
    check_counts(
        df,
        expected_all=args.expected_all,
        expected_tau=args.expected_resolved_tau,
    )

    make_plot(df, args.out_png, args.out_pdf)
    write_outputs(df, args.out_csv, args.out_summary, args.out_selected_model_list)
    print(f"Wrote {display_path(args.out_png)}")
    print(f"Wrote {display_path(args.out_pdf)}")
    print(f"Wrote {display_path(args.out_csv)}")
    print(f"Wrote {display_path(args.out_summary)}")
    print(f"Wrote {display_path(args.out_selected_model_list)}")


if __name__ == "__main__":
    main()
