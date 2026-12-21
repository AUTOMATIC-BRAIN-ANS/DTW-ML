"""
Classification tables of the paper (stage `results`), one per model, read from the output of the stage `cv_results`
({method}/{pair}/{model}/{validation}/): each as a formatted CSV laid out like the table of the paper ({model}.csv) and
as the plain numbers ({model}_values.csv):
- scores/ -- every metric of every method, metric pair and validation scheme: "mean ± SE [CI lower–CI upper]";
- feature_importance/ -- the permutation importance of every feature with its mean in each condition, for the
  configuration (metric pair and validation scheme) of the highest MCC of each method.
"""

import json
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ddtw_ml.stages.cv_results import IMPORTANCE_FILE, METRIC_LABELS, METRIC_NAMES, METRICS_FILE, MODELS, VALIDATIONS
from ddtw_ml.stages.results.statistics import condition_name
from ddtw_ml.stages.scores import ENCODING, MetricsCollector

METHOD_NAMES = {"d-method": "Distance method", "td-method": "Time-distance method"}
VALIDATION_NAMES = {"LOSO": "LOSO", "RepeatedSGKF": "Repeated SGKF"}
SCORES = "scores"
IMPORTANCE = "feature_importance"
# metric choosing the configuration whose feature importance is shown
BEST_BY = "MCC"
IMPORTANCE_DECIMALS = 5
MEAN_DIGITS = 5

logger = logging.getLogger("stage.results")


def method_name(method: str) -> str:
    return METHOD_NAMES.get(method, method)


def pair_name(pair: str) -> str:
    """
    Name of a metric pair in the tables, e.g. "ABP_SPO-CBFV_SPO" -> "ABP_SPO x CBFV_SPO".
    """
    return pair.replace("-", " x ")


def configuration_name(method: str, pair: str, validation: str) -> str:
    """
    Name of a configuration, e.g. "Distance method | ABP_RR x CBFV_RR | Repeated SGKF".
    """
    return f"{method_name(method)} | {pair_name(pair)} | {VALIDATION_NAMES.get(validation, validation)}"


def present(cv_dir: Path, methods: list[str], pairs: list[str]) -> tuple[list[str], list[str]]:
    """
    Method to get the models and validation schemes with results, in the order of MODELS and VALIDATIONS.
    :param cv_dir: output of the stage `cv_results`.
    :param methods: DTW cost methods.
    :param pairs: metric pairs.
    :return: models, validation schemes.
    """
    models = [m for m in MODELS if any((cv_dir / me / p / m).is_dir() for me in methods for p in pairs)]
    validations = [v for v in VALIDATIONS if any((cv_dir / me / p / m / v).is_dir()
                                                 for me in methods for p in pairs for m in models)]
    return models, validations


def read_metrics(path: Path) -> dict | None:
    """
    Method to read metrics.json of one configuration.
    :param path: path to metrics.json.
    :return: its content; None (and a warning) if the file is missing or unreadable.
    """
    try:
        with open(path, encoding="utf-8") as file:
            return json.load(file)
    except (OSError, ValueError) as e:
        logger.warning(f"No metrics: {path} ({e})")
        return None


def scores_values(cv_dir: Path, model: str, methods: list[str], pairs: list[str],
                  validations: list[str]) -> pd.DataFrame:
    """
    Method to get the metrics of one model as numbers, one row per configuration and metric.
    :param cv_dir: output of the stage `cv_results`.
    :param model: model name.
    :param methods: DTW cost methods.
    :param pairs: metric pairs.
    :param validations: validation schemes.
    :return: columns Method, Pair, Validation, n_subjects, n_runs, Metric, Name, mean, std, se, ci_lower, ci_upper.
    """
    rows = []
    for method in methods:
        for pair in pairs:
            for validation in validations:
                content = read_metrics(cv_dir / method / pair / model / validation / METRICS_FILE)
                if content is None:
                    continue
                for name in METRIC_NAMES:
                    stats = content.get("summary", {}).get(name, {})
                    rows.append({"Method": method, "Pair": pair, "Validation": validation,
                                 "n_subjects": content.get("n_subjects"), "n_runs": content.get("n_runs"),
                                 "Metric": name, "Name": METRIC_LABELS[name],
                                 **{key: stats.get(key) for key in ("mean", "std", "se", "ci_lower", "ci_upper")}})
    return pd.DataFrame(rows, columns=["Method", "Pair", "Validation", "n_subjects", "n_runs", "Metric", "Name",
                                       "mean", "std", "se", "ci_lower", "ci_upper"])


def scores_table(values: pd.DataFrame, methods: list[str], pairs: list[str], validations: list[str]) -> pd.DataFrame:
    """
    Method to lay out the metrics of one model like the table of the paper: three header rows (method, metric pair,
    validation scheme; a name spanning several columns is written in the first of them), then one row per metric with
    "mean ± SE [CI lower–CI upper]" in each configuration.
    :param values: output of scores_values.
    :param methods: DTW cost methods, in the order of the columns.
    :param pairs: metric pairs, in the order of the columns.
    :param validations: validation schemes, in the order of the columns.
    :return: table without a header (written with header=False).
    """
    columns = [(m, p, v) for m in methods for p in pairs for v in validations]
    header = [
        ["Metric", *(method_name(m) if (p, v) == (pairs[0], validations[0]) else "" for m, p, v in columns)],
        ["", *(pair_name(p) if v == validations[0] else "" for _, p, v in columns)],
        ["", *(VALIDATION_NAMES.get(v, v) for _, _, v in columns)],
    ]
    stats = ("mean", "se", "ci_lower", "ci_upper")
    cells = {(r["Method"], r["Pair"], r["Validation"], r["Metric"]):
             {s: None if pd.isna(r[s]) else float(r[s]) for s in stats} for r in values.to_dict("records")}
    body = []
    for name in METRIC_NAMES:
        row = [METRIC_LABELS[name]]
        for m, p, v in columns:
            cell = cells.get((m, p, v, name))
            row.append((MetricsCollector.format_value(cell) or "") if cell else "")
        body.append(row)
    return pd.DataFrame(header + body)


def best_configurations(values: pd.DataFrame, methods: list[str]) -> list[tuple[str, str, str]]:
    """
    Method to choose, for each method, the configuration (metric pair, validation scheme) of the highest mean of
    BEST_BY (the first one on ties, in the order of the configuration).
    :param values: output of scores_values.
    :param methods: DTW cost methods.
    :return: (method, pair, validation) of each method with results.
    """
    best = []
    for method in methods:
        rows = values[(values["Method"] == method) & (values["Metric"] == BEST_BY)].dropna(subset=["mean"])
        if len(rows):
            row = rows.iloc[int(np.argmax(rows["mean"].to_numpy(dtype=float)))]
            best.append((method, str(row["Pair"]), str(row["Validation"])))
    return best


def importance_values(cv_dir: Path, model: str, methods: list[str], pairs: list[str], validations: list[str],
                      best: list[tuple[str, str, str]]) -> pd.DataFrame:
    """
    Method to get the permutation importance of one model in every configuration, most important first.
    :param cv_dir: output of the stage `cv_results`.
    :param model: model name.
    :param methods: DTW cost methods.
    :param pairs: metric pairs.
    :param validations: validation schemes.
    :param best: configurations shown in the formatted table (column Selected).
    :return: columns Method, Pair, Validation, Selected, Rank, then those of feature_importance.csv.
    """
    frames = []
    for method in methods:
        for pair in pairs:
            for validation in validations:
                path = cv_dir / method / pair / model / validation / IMPORTANCE_FILE
                if not path.is_file():
                    continue
                df = pd.read_csv(path, sep=";").sort_values("importance", ascending=False, ignore_index=True)
                df.insert(0, "Rank", np.arange(1, len(df) + 1))
                df.insert(0, "Selected", (method, pair, validation) in best)
                for i, (key, value) in enumerate((("Method", method), ("Pair", pair), ("Validation", validation))):
                    df.insert(i, key, value)
                frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def significant(x: float) -> str:
    """
    A number with MEAN_DIGITS significant digits, without the exponent notation (e.g. 0.0000055028).
    """
    if not math.isfinite(x):
        return ""
    if x == 0:
        return f"{0:.{MEAN_DIGITS - 1}f}"
    decimals = MEAN_DIGITS - 1 - math.floor(math.log10(abs(x)))
    return f"{x:.{max(decimals, 0)}f}"


def importance_table(values: pd.DataFrame, model: str, best: list[tuple[str, str, str]]) -> pd.DataFrame:
    """
    Method to lay out the importance of one model like the table of the paper: the model in the first row, then one
    block per chosen configuration side by side (separated by an empty column): rank, feature, importance and the mean
    of the feature in each condition.
    :param values: output of importance_values.
    :param model: model name.
    :param best: configurations, one block each.
    :return: table without a header (written with header=False).
    """
    blocks = []
    for method, pair, validation in best:
        df = values[(values["Method"] == method) & (values["Pair"] == pair) & (values["Validation"] == validation)]
        means = [c for c in df.columns if c.startswith("mean_")]
        conditions = [condition_name(c.removeprefix("mean_").upper()).replace("Baseline", "baseline") for c in means]
        header = [
            ["Rank", "Feature", configuration_name(method, pair, validation), *[""] * len(means)],
            ["", "", "Importance", *(f"Mean for {c}" for c in conditions)],
        ]
        body = [[f"{r['Rank']}.", r["feature"], f"{r['importance']:.{IMPORTANCE_DECIMALS}f}",
                 *(significant(r[c]) for c in means)] for r in df.to_dict("records")]
        blocks.append(pd.DataFrame(header + body))
    if not blocks:
        return pd.DataFrame([[model]])
    table = pd.concat([pd.concat([b, pd.DataFrame([""] * len(b))], axis=1) if i < len(blocks) - 1 else b
                       for i, b in enumerate(blocks)], axis=1).fillna("")
    title = pd.DataFrame([[model, *[""] * (table.shape[1] - 1)]])
    return pd.concat([title, pd.DataFrame(table.to_numpy())], ignore_index=True)


def write_classification(cv_dir: Path, scores_dir: Path, importance_dir: Path, methods: list[str],
                         pairs: list[str]) -> list[str]:
    """
    Write the tables of the metrics and of the feature importance of every model with results.
    :param cv_dir: output of the stage `cv_results`.
    :param scores_dir: output directory of the metrics.
    :param importance_dir: output directory of the feature importance.
    :param methods: DTW cost methods, in the order of the columns.
    :param pairs: metric pairs, in the order of the columns.
    :return: models written.
    """
    models, validations = present(cv_dir, methods, pairs)
    for model in models:
        values = scores_values(cv_dir, model, methods, pairs, validations)
        values.to_csv(scores_dir / f"{model}_values.csv", sep=";", index=False, encoding=ENCODING)
        scores_table(values, methods, pairs, validations).to_csv(
            scores_dir / f"{model}.csv", sep=";", index=False, header=False, encoding=ENCODING)
        best = best_configurations(values, methods)
        importance = importance_values(cv_dir, model, methods, pairs, validations, best)
        importance.to_csv(importance_dir / f"{model}_values.csv", sep=";", index=False, encoding=ENCODING)
        importance_table(importance, model, best).to_csv(
            importance_dir / f"{model}.csv", sep=";", index=False, header=False, encoding=ENCODING)
    return models
