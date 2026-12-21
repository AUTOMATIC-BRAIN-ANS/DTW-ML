"""
Tests of the classification tables of the stage `results` on small synthetic outputs of `cv_results`.
"""

import json

import pandas as pd

from ddtw_ml.stages.cv_results import IMPORTANCE_FILE, METRIC_LABELS, METRIC_NAMES, METRICS_FILE
from ddtw_ml.stages.results.classification import write_classification

METHODS = ["d-method", "td-method"]
PAIRS = ["ABP_SPO-CBFV_SPO", "ABP_SPP-CBFV_SPP", "ABP_RR-CBFV_RR"]
VALIDATIONS = ["LOSO", "RepeatedSGKF"]
FEATURES = ["mean", "trend", "p10"]


def mcc(method: str, pair: str, validation: str) -> float:
    """
    MCC of a configuration: best for d-method RR RepeatedSGKF and td-method SPP LOSO.
    """
    best = {("d-method", "ABP_RR-CBFV_RR", "RepeatedSGKF"), ("td-method", "ABP_SPP-CBFV_SPP", "LOSO")}
    return 0.5 if (method, pair, validation) in best else 0.3 + 0.01 * PAIRS.index(pair)


def bacc(method: str, pair: str, validation: str) -> float:
    """
    Balanced accuracy of a configuration: best for SPO LOSO, so that it would choose other configurations than MCC.
    """
    return 0.9 if (pair, validation) == ("ABP_SPO-CBFV_SPO", "LOSO") else 0.4


def write_cv_results(root, model: str = "CatBoost") -> None:
    for method in METHODS:
        for pair in PAIRS:
            for validation in VALIDATIONS:
                directory = root / method / pair / model / validation
                directory.mkdir(parents=True)
                summary = {name: {"mean": 0.6, "se": 0.02, "ci_lower": 0.56, "ci_upper": 0.64} for name in METRIC_NAMES}
                summary["MCC"] = {"mean": mcc(method, pair, validation), "se": 0.03, "ci_lower": 0.2,
                                  "ci_upper": 0.55}
                summary["BACC"] = {"mean": bacc(method, pair, validation)}
                (directory / METRICS_FILE).write_text(json.dumps(
                    {"n_subjects": 76, "n_runs": 1 if validation == "LOSO" else 10, "summary": summary}),
                    encoding="utf-8")
                # importance not sorted in the file: the table sorts it
                pd.DataFrame({"feature": FEATURES, "importance": [0.01, 0.04, -0.002],
                              "mean_b6": [0.0000055028, 0.1, 0.2], "mean_b10": [1.0, 2.0, 3.0],
                              "mean_b15": [1.5, 2.5, 3.5], "mean_bas": [0.123456789, 0.2, 0.3]}).to_csv(
                    directory / IMPORTANCE_FILE, sep=";", index=False)


def read(path) -> pd.DataFrame:
    return pd.read_csv(path, sep=";", header=None, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def test_classification_tables(tmp_path):
    cv, scores, importance = tmp_path / "cv", tmp_path / "scores", tmp_path / "importance"
    write_cv_results(cv)
    scores.mkdir()
    importance.mkdir()
    assert write_classification(cv, scores, importance, METHODS, PAIRS) == ["CatBoost"]

    table = read(scores / "CatBoost.csv")
    # three header rows: method (in the first of its 6 columns), pair (in the first of its 2), validation
    assert table.iloc[0, :8].tolist() == ["Metric", "Distance method", "", "", "", "", "", "Time-distance method"]
    assert table.iloc[1, :4].tolist() == ["", "ABP_SPO x CBFV_SPO", "", "ABP_SPP x CBFV_SPP"]
    assert table.iloc[2, :3].tolist() == ["", "LOSO", "Repeated SGKF"]
    assert table.iloc[3:, 0].tolist() == [METRIC_LABELS[name] for name in METRIC_NAMES]
    assert table.iloc[3, 1] == "0.600 ± 0.020 [0.560–0.640]"
    # MCC of d-method | ABP_RR-CBFV_RR | RepeatedSGKF (column 6); a metric without SE and CI: the mean only
    assert table.iloc[3 + METRIC_NAMES.index("MCC"), 6] == "0.500 ± 0.030 [0.200–0.550]"
    assert table.iloc[4, 1] == "0.900"
    values = pd.read_csv(scores / "CatBoost_values.csv", sep=";", encoding="utf-8-sig")
    assert len(values) == len(METHODS) * len(PAIRS) * len(VALIDATIONS) * len(METRIC_NAMES)

    table = read(importance / "CatBoost.csv")
    assert table.iloc[0, 0] == "CatBoost"
    # one block per method (the configuration of the highest MCC, not BACC), separated by an empty column
    assert table.iloc[1, :3].tolist() == ["Rank", "Feature", "Distance method | ABP_RR x CBFV_RR | Repeated SGKF"]
    assert table.iloc[1, 8:11].tolist() == ["Rank", "Feature", "Time-distance method | ABP_SPP x CBFV_SPP | LOSO"]
    assert table.iloc[2, 2:7].tolist() == ["Importance", "Mean for 6 bpm", "Mean for 10 bpm", "Mean for 15 bpm",
                                           "Mean for baseline"]
    assert table.iloc[3:, 0].tolist() == ["1.", "2.", "3."] and table.iloc[3:, 1].tolist() == ["trend", "mean", "p10"]
    assert table.iloc[3:, 7].tolist() == ["", "", ""]
    # importance: 5 decimals; means: 5 significant digits without the exponent
    assert table.iloc[4, 2] == "0.01000" and table.iloc[4, 3] == "0.0000055028" and table.iloc[4, 6] == "0.12346"
    values = pd.read_csv(importance / "CatBoost_values.csv", sep=";", encoding="utf-8-sig")
    assert len(values) == len(METHODS) * len(PAIRS) * len(VALIDATIONS) * len(FEATURES)
    assert values["Selected"].sum() == 2 * len(FEATURES)


def test_no_classification_results(tmp_path):
    assert write_classification(tmp_path / "missing", tmp_path, tmp_path, METHODS, PAIRS) == []


def test_missing_configuration_gives_empty_cells(tmp_path):
    cv, scores, importance = tmp_path / "cv", tmp_path / "scores", tmp_path / "importance"
    write_cv_results(cv, "LogReg")
    (cv / "td-method" / "ABP_RR-CBFV_RR" / "LogReg" / "LOSO" / METRICS_FILE).unlink()
    scores.mkdir()
    importance.mkdir()
    write_classification(cv, scores, importance, METHODS, PAIRS)
    table = read(scores / "LogReg.csv")
    # td-method | ABP_RR-CBFV_RR | LOSO is column 11
    assert table.iloc[3:, 11].tolist() == [""] * len(METRIC_NAMES) and table.iloc[3, 12] != ""
