"""
Statistical tables of the paper (stage `results`), each in a raw form (CSV, numbers) and as LaTeX (a table environment
to paste into the manuscript):
- signal_medians.{csv,tex} -- per condition, the median and IQR over the subjects of the per-subject medians of ABP,
  CBFV and their beat-to-beat metrics and of the mean EtCO2, with the RM-ANOVA (Greenhouse-Geisser corrected p) and
  the post-hoc paired t-tests with the Bonferroni correction (stage `metric_anova`);
- costs_medians.{csv,tex} -- likewise for the mean DTW alignment cost of each subject, per method and metric pair
  (stages `mean_costs` and `anova`).
"""

import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ddtw_ml.stages.metric_anova import SIGNALS

SIGNAL_MEDIANS = "signal_medians"
COSTS_MEDIANS = "costs_medians"
UNITS = {"ABP": "mmHg", "CBFV": "cm/s", "ETCO2": "mmHg"}
NAMES = {"ABP": "arterial blood pressure", "CBFV": "cerebral blood flow velocity", "ETCO2": "end-tidal CO$_2$"}
LABELS = {"ABP": "ABP", "CBFV": "CBFV", "ETCO2": "EtCO_2"}
METRIC_NAMES = {"SPO": "systolic phase onset", "SPP": "systolic phase peak", "RR": "R-R interval (beat-to-beat)"}
# post-hoc markers of the comparisons with each earlier condition (baseline first); repeated for p < 0.01 and p < 0.001
MARKERS = ["*", r"\#", r"\dagger", r"\ddagger"]
LEVELS = [0.05, 0.01, 0.001]


@dataclass
class Row:
    """
    One variable of a LaTeX table: its label, the unit under it ("" for none), decimals and its raw row.
    """
    label: str
    unit: str
    digits: int
    values: dict


def label(variable: str) -> str:
    """
    LaTeX label of a variable in math mode without the dollars, e.g. "ABP_SPO" -> "\\text{ABP}_\\text{SPO}".
    :param variable: signal or {signal}_{metric}.
    :return: label.
    """
    signal, _, metric = variable.partition("_")
    if signal == "ETCO2":
        return r"\text{EtCO}_2"
    return rf"\text{{{LABELS[signal]}}}" + (rf"_\text{{{metric}}}" if metric else "")


def pair_label(pair: str) -> str:
    """
    LaTeX label of a metric pair in math mode, e.g. "ABP_SPO-CBFV_SPO" ->
    "$\\text{ABP}_\\text{SPO} \\times \\text{CBFV}_\\text{SPO}$".
    """
    return "$" + r" \times ".join(label(part) for part in pair.split("-")) + "$"


def unit(variable: str) -> str:
    """
    Unit of a variable: ms for RR, otherwise the unit of its signal.
    """
    signal, _, metric = variable.partition("_")
    return "ms" if metric == "RR" else UNITS[signal]


def condition_name(condition: str) -> str:
    """
    Column header of a condition: "BAS" -> "Baseline", "B6" -> "6 bpm".
    """
    return "Baseline" if condition == "BAS" else f"{condition.removeprefix('B')} bpm"


def marker(p: float, symbol: str) -> str:
    """
    Post-hoc marker: the symbol once for p < 0.05, twice for p < 0.01, three times for p < 0.001 ("" for NaN).
    """
    return symbol * sum(p < level for level in LEVELS)


def format_p(p: float) -> str:
    return "$<0.001$" if p < 0.001 else f"{p:.3f}"


def quartiles(wide: pd.DataFrame, conditions: list[str]) -> dict[str, object]:
    """
    Method to get the median and quartiles of every condition over the subjects.
    :param wide: one column per condition (in the order of conditions), one row per subject, no NaN.
    :param conditions: conditions, baseline first.
    :return: {condition}_median, {condition}_Q1 and {condition}_Q3.
    """
    row: dict[str, object] = {}
    for c, col in zip(conditions, wide.columns):
        row.update({f"{c}_median": wide[col].median(), f"{c}_Q1": wide[col].quantile(0.25),
                    f"{c}_Q3": wide[col].quantile(0.75)})
    return row


def posthoc_p(path: Path, conditions: list[str], name: str) -> dict[str, float]:
    """
    Method to get the Bonferroni-corrected p of every pair of conditions (NaN if the post-hoc tests were not made).
    :param path: post-hoc file (columns A, B and p_corr), A and B in either order.
    :param conditions: conditions, baseline first.
    :param name: template of the name of a condition in the file, e.g. "{}_ABP_SPO".
    :return: "p_corr {a} vs {b}" -> p, for the conditions a before b.
    """
    posthoc = pd.read_csv(path, sep=";") if path.exists() else None
    row = {}
    for i, a in enumerate(conditions):
        for b in conditions[i + 1:]:
            p_corr = math.nan
            if posthoc is not None:
                names = {name.format(a), name.format(b)}
                match = posthoc[posthoc["A"].isin(names) & posthoc["B"].isin(names)]
                p_corr = match["p_corr"].iloc[0]
            row[f"p_corr {a} vs {b}"] = p_corr
    return row


def summarise_signal(df: pd.DataFrame, anova_dir: Path, variable: str, conditions: list[str]) -> dict[str, object]:
    """
    Method to summarise one variable of signal_medians: medians and quartiles over the subjects (those of the
    RM-ANOVA: with a value in every condition), the RM-ANOVA and the Bonferroni-corrected p of the post-hoc tests.
    :param df: metrics_for_anova.csv (stage `tables`).
    :param anova_dir: output of the stage `metric_anova`.
    :param variable: signal or {signal}_{metric}.
    :param conditions: conditions, baseline first.
    :return: row of the raw table.
    """
    wide = df[[f"{c}_{variable}" for c in conditions]].dropna()
    anova = pd.read_csv(anova_dir / f"{variable}_anova.csv", sep=";", index_col=0)
    return {"Variable": variable, "Unit": unit(variable), "n": len(wide), **quartiles(wide, conditions),
            "F": anova["F Value"].iloc[0], "p": anova["Pr > F"].iloc[0], "eps": anova["eps"].iloc[0],
            "p_GG_corr": anova["p_GG_corr"].iloc[0], "p_spher": anova["p_spher"].iloc[0],
            "sphericity": anova["sphericity"].iloc[0],
            **posthoc_p(anova_dir / f"{variable}_posthoc.csv", conditions, f"{{}}_{variable}")}


def summarise_costs(costs_dir: Path, anova_dir: Path, method: str, pair: str,
                    conditions: list[str]) -> dict[str, object]:
    """
    Method to summarise the alignment costs of one method and metric pair: medians and quartiles over the subjects of
    the mean cost per subject, the RM-ANOVA and the Bonferroni-corrected p of the post-hoc tests.
    :param costs_dir: output of the stage `mean_costs`.
    :param anova_dir: output of the stage `anova`.
    :param method: DTW cost method, e.g. "d-method".
    :param pair: metric pair, e.g. "ABP_SPO-CBFV_SPO".
    :param conditions: conditions, baseline first.
    :return: row of the raw table.
    """
    costs = pd.read_csv(costs_dir / f"{pair}.csv", sep=";", index_col=0)
    wide = costs[[f"{method}_{c}" for c in conditions]].dropna()
    anova = pd.read_csv(anova_dir / pair / f"{method}_anova_results.csv", sep=";")
    return {"Method": method, "Pair": pair, "n": len(wide), **quartiles(wide, conditions),
            "F": anova["F"].iloc[0], "p": anova["p_unc"].iloc[0], "eps": anova["eps"].iloc[0],
            "p_GG_corr": anova["p_GG_corr"].iloc[0], "p_spher": anova["p_spher"].iloc[0],
            "sphericity": anova["sphericity"].iloc[0],
            **posthoc_p(anova_dir / pair / f"{method}_posthoc_results.csv", conditions, f"{method}_{{}}")}


def to_latex(caption: str, tex_label: str, conditions: list[str], groups: list[tuple[str, list[Row]]],
             notes: str) -> str:
    """
    Method to write a table of medians as a LaTeX table environment (booktabs, tablenotes): per group a header and
    per variable two lines, the medians with the post-hoc markers and the RM-ANOVA p, then the quartiles. Columns c
    do not wrap; the space between them stretches to the text width.
    :param caption: caption.
    :param tex_label: label of the table.
    :param conditions: conditions, baseline first.
    :param groups: (title of the group, rows) in the order of the table.
    :param notes: notes under the table.
    :return: LaTeX code.
    """
    if len(conditions) > len(MARKERS) + 1:
        raise ValueError(f"At most {len(MARKERS) + 1} conditions can be marked in the table!")
    width = len(conditions) + 2
    lines = [
        r"\begin{table}[H]", r"\centering", r"\small", rf"\caption{{{caption}}}", rf"\label{{{tex_label}}}", "",
        rf"\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}} l *{{{len(conditions)}}}{{c}} c}}",
        r"\toprule",
        " & ".join(["Metric", *map(condition_name, conditions), "RM-ANOVA"]) + r" \\",
        r"\midrule",
    ]
    for g, (title, rows) in enumerate(groups):
        if g:
            lines.append(r"\midrule")
        lines += [rf"\multicolumn{{{width}}}{{c}}{{\textbf{{{title}}}}} \\", ""]
        for row in rows:
            v, digits = row.values, row.digits
            values, ranges = [row.label], [rf"{{\small [{row.unit}]}}" if row.unit else ""]
            for j, c in enumerate(conditions):
                marks = "".join(marker(v[f"p_corr {a} vs {c}"], MARKERS[i]) for i, a in enumerate(conditions[:j]))
                values.append(f"{v[f'{c}_median']:.{digits}f}" + (f"$^{{{marks}}}$" if marks else ""))
                ranges.append(f"({v[f'{c}_Q1']:.{digits}f}--{v[f'{c}_Q3']:.{digits}f})")
            values.append(format_p(v["p_GG_corr"]))
            lines += [" & ".join(values) + r" \\", " & ".join(ranges) + r" & \\", ""]
    lines += [r"\bottomrule", r"\end{tabular*}", r"\begin{tablenotes}[flushleft]", rf"\item \textit{{{notes}}}",
              r"\end{tablenotes}", r"\end{table}", ""]
    return "\n".join(lines)


def abbreviations(signals: list[str], metrics: list[str]) -> str:
    """
    Abbreviations of the notes, e.g. "Abb.: ABP, arterial blood pressure; ...; and RR, R-R interval (beat-to-beat).".
    """
    items = [f"{LABELS[s].replace('_2', '$_2$')}, {NAMES[s]}" for s in signals]
    items += [f"{m}, {METRIC_NAMES[m]}" for m in metrics if m in METRIC_NAMES]
    return "Abb.: " + "; ".join(items[:-1]) + f"; and {items[-1]}."


def tests_note(raw: pd.DataFrame, conditions: list[str]) -> str:
    """
    Notes on the tests: RM-ANOVA with the Greenhouse-Geisser correction and the post-hoc markers.
    """
    spherical = "" if raw["sphericity"].any() else "because Mauchly's test indicated a violation of sphericity, "
    comparisons = []
    for i, a in enumerate(conditions[:-1]):
        others = enumeration([condition_name(c).removesuffix(" bpm") for c in conditions[i + 1:]])
        levels = ", ".join(f"$^{{{MARKERS[i] * (k + 1)}}}p<{level}$" for k, level in enumerate(LEVELS))
        comparisons.append(f"{condition_name(a).replace('Baseline', 'baseline')} vs.~{others} bpm ({levels})")
    return (
        "RM-ANOVA was applied to assess whether the median values differed significantly between the breathing "
        f"conditions; {spherical}Greenhouse--Geisser-corrected $p$-values are reported. Post-hoc pairwise comparisons "
        f"were conducted using paired $t$-tests with Bonferroni correction: {enumeration(comparisons)}."
    )


def subjects_note(n: pd.Series, labels: list[str]) -> str:
    """
    Number of subjects, e.g. "$n = 76$; $\\text{EtCO}_2$: $n = 75$" (the most common number, then the exceptions).
    :param n: number of subjects per row of the table.
    :param labels: LaTeX labels of the rows.
    """
    common = int(n.mode().iloc[0])
    return f"$n = {common}$" + "".join(f"; {name}: $n = {k}$" for name, k in zip(labels, n) if k != common)


def enumeration(items: list[str]) -> str:
    """
    Join items as in a sentence: "a", "a and b", "a, b, and c".
    """
    if len(items) <= 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def cost_digits(raw: pd.DataFrame, conditions: list[str]) -> int:
    """
    Decimals of the costs of one method: two significant digits of the largest median (0.089 -> 3, 0.89 -> 2).
    """
    largest = max(raw[f"{c}_median"].max() for c in conditions)
    return max(0, 1 - math.floor(math.log10(largest))) if largest > 0 else 3


def write_signal_medians(tables_dir: Path, anova_dir: Path, conditions: list[str], metrics: list[str],
                         out_dir: Path) -> int:
    """
    Write signal_medians.csv (raw) and signal_medians.tex.
    :param tables_dir: output of the stage `tables`.
    :param anova_dir: output of the stage `metric_anova`.
    :param conditions: conditions, baseline first.
    :param metrics: beat-to-beat metrics ([analysis] metrics).
    :param out_dir: output directory.
    :return: number of rows.
    """
    df = pd.read_csv(tables_dir / "metrics_for_anova.csv", sep=";", index_col="Subject")
    variables = [("Metrics derived from ABP", ["ABP", *(f"ABP_{m}" for m in metrics)]),
                 ("Metrics derived from CBFV", ["CBFV", *(f"CBFV_{m}" for m in metrics)]),
                 ("End-tidal CO$_2$", ["ETCO2"])]
    raw = pd.DataFrame([summarise_signal(df, anova_dir, v, conditions) for _, group in variables for v in group])
    rows = raw.set_index("Variable", drop=False)
    groups = [(title, [Row(f"${label(v)}$", unit(v), 1 if v.endswith("_RR") else 2, rows.loc[v].to_dict())
                       for v in group]) for title, group in variables]
    n = subjects_note(raw["n"], [f"${label(v)}$" for v in raw["Variable"]])
    notes = (
        f"{abbreviations(SIGNALS, metrics)} For each volunteer, the median of each metric (and the mean of "
        "EtCO$_2$) was computed in every breathing condition; the table reports the median and interquartile "
        f"range of these values across volunteers ({n}). {tests_note(raw, conditions)}"
    )
    caption = ("Median values and interquartile ranges (Q1--Q3) of arterial blood pressure (ABP), cerebral blood "
               "flow velocity (CBFV), and end-tidal CO$_2$ (EtCO$_2$) with derived metrics.")
    raw.to_csv(out_dir / f"{SIGNAL_MEDIANS}.csv", sep=";", index=False)
    (out_dir / f"{SIGNAL_MEDIANS}.tex").write_text(
        to_latex(caption, "tab:signal_medians", conditions, groups, notes), encoding="utf-8")
    return len(raw)


def write_costs_medians(costs_dir: Path, anova_dir: Path, conditions: list[str], methods: list[str],
                        pairs: list[str], out_dir: Path) -> int:
    """
    Write costs_medians.csv (raw) and costs_medians.tex.
    :param costs_dir: output of the stage `mean_costs`.
    :param anova_dir: output of the stage `anova`.
    :param conditions: conditions, baseline first.
    :param methods: DTW cost methods, in the order of the table.
    :param pairs: metric pairs, in the order of the table.
    :param out_dir: output directory.
    :return: number of rows.
    """
    raw = pd.DataFrame([summarise_costs(costs_dir, anova_dir, method, pair, conditions)
                        for method in methods for pair in pairs])
    groups = []
    for method in methods:
        rows = raw[raw["Method"] == method]
        digits = cost_digits(rows, conditions)
        groups.append((method, [Row(pair_label(r["Pair"]), "", digits, r) for r in rows.to_dict("records")]))
    metrics = [pair.split("-")[0].partition("_")[2] for pair in pairs]
    n = subjects_note(raw["n"], [f"{m} {pair_label(p)}" for m, p in zip(raw["Method"], raw["Pair"])])
    notes = (
        f"{abbreviations(['ABP', 'CBFV'], metrics)} For each volunteer, the DDTW alignment costs were averaged "
        "across all sliding windows in every breathing condition; the table reports the median and interquartile "
        f"range of these mean costs across volunteers ({n}). {tests_note(raw, conditions)}"
    )
    caption = ("Median values and interquartile ranges (Q1--Q3) of the alignment costs between the corresponding "
               "arterial blood pressure (ABP) and cerebral blood flow velocity (CBFV) metrics.")
    raw.to_csv(out_dir / f"{COSTS_MEDIANS}.csv", sep=";", index=False)
    (out_dir / f"{COSTS_MEDIANS}.tex").write_text(
        to_latex(caption, "tab:costs_medians", conditions, groups, notes), encoding="utf-8")
    return len(raw)
