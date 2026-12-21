"""
Tests of the stages of the metric medians (tables, metric_anova) on small synthetic paired metrics.
"""

import numpy as np
import pandas as pd
import pingouin as pg
import pytest

from ddtw_ml.stages.anova import CompareConditions
from ddtw_ml.stages.metric_anova import CompareMetricMedians
from ddtw_ml.stages.results import CollectResults
from ddtw_ml.stages.tables import TabulateMedians

CONDITIONS = ["B6", "B10", "B15", "BAS"]
COLUMNS = ["ABP_SPO", "ABP_SPP", "ABP_RR", "CBFV_SPO", "CBFV_SPP", "CBFV_RR"]


def write_paired(config):
    """
    Subjects V1-V6 in every condition and V7 only in B6; ABP_SPO grows strongly with the breathing rate. `aligned`
    keeps V1-V5 (V6 rejected by `normalised` in one condition).
    """
    for condition in CONDITIONS:
        aligned = config.stage_dir("aligned") / condition
        aligned.mkdir(parents=True)
        for v in range(1, 6):
            (aligned / f"V{v}_{condition}_PP_F_M_PP.csv").touch()
    rng = np.random.default_rng(0)
    noise = np.random.default_rng(1)
    shift = {"BAS": 0, "B6": 10, "B10": 20, "B15": 30}
    for condition in CONDITIONS:
        directory = config.stage_dir("paired") / condition
        directory.mkdir(parents=True)
        for v in range(1, 8 if condition == "B6" else 7):
            df = pd.DataFrame({c: rng.normal(100, 5, 50) for c in COLUMNS})
            df["ABP_SPO"] += shift[condition]
            df.insert(0, "DateTime", range(1, 51))
            df.to_csv(directory / f"V{v}_{condition}_PP_F_M.csv", sep=";", index=False)
            # filtered signals: ABP median 80 + subject number, CBFV median 60 - shift / 5,
            # ETCO2 = 30 + subject number + shift / 10, one NaN (V5 in B15: no EtCO2 at all)
            signals = config.stage_dir("filtered") / condition
            signals.mkdir(parents=True, exist_ok=True)
            etco2 = [30 + v + shift[condition] / 10] * 3 + [np.nan]
            if v == 5 and condition == "B15":
                etco2 = [np.nan] * 4
            abp = 80 + v + noise.normal(0, 1)
            pd.DataFrame({"DateTime": np.arange(4) * 5, "ABP": [70, abp, abp, 120],
                          "CBFV": 60 - shift[condition] / 5 + noise.normal(0, 0.1, 4), "ETCO2": etco2}
                         ).to_csv(signals / f"V{v}_{condition}_PP_F.csv", sep=";", index=False)


def test_tables_and_metric_anova(config, make_ctx):
    write_paired(config)
    TabulateMedians(make_ctx("tables")).run()
    medians = pd.read_csv(config.stage_dir("tables") / "metrics_for_anova.csv", sep=";", index_col=0)
    # only the subjects kept by `aligned`, rows labelled by the subject; baseline first
    assert medians.index.name == "Subject" and list(medians.index) == [f"V{v}" for v in range(1, 6)]
    assert list(medians.columns[:6]) == ["BAS_ABP_SPO", "BAS_CBFV_SPO", "BAS_ABP_SPP", "BAS_CBFV_SPP", "BAS_ABP_RR",
                                         "BAS_CBFV_RR"]
    v3 = pd.read_csv(config.stage_dir("paired") / "B10" / "V3_B10_PP_F_M.csv", sep=";")
    assert medians.loc["V3", "B10_CBFV_SPP"] == pytest.approx(v3["CBFV_SPP"].median(), rel=1e-12)
    # mean EtCO2 of each subject, NaN skipped
    assert medians["B10_ETCO2"].tolist() == pytest.approx([32 + v for v in range(1, 6)])
    assert medians["BAS_ETCO2"].tolist() == pytest.approx([30 + v for v in range(1, 6)])
    table = pd.read_csv(config.stage_dir("tables") / "medians_iqr.csv", sep=";", index_col=0)
    assert list(table.index) == ["BAS", "B6", "B10", "B15"]
    assert "\\text{-}" in table.loc["B6", "ABP_RR"] and "\t" not in table.loc["B6", "ABP_RR"]
    assert table.loc["B10", "ETCO2"].startswith("$35.0$")

    CompareMetricMedians(make_ctx("metric_anova")).run()
    out = config.stage_dir("metric_anova")
    assert sorted(p.name for p in out.glob("*_anova.csv")) == sorted(
        [f"{s}_{m}_anova.csv" for s in ("ABP", "CBFV") for m in ("SPO", "SPP", "RR")]
        + ["ABP_anova.csv", "CBFV_anova.csv", "ETCO2_anova.csv"])
    # V5 has no EtCO2 in B15: left out of the RM-ANOVA of EtCO2 (4 subjects -> 3 x 3 degrees of freedom)
    assert pd.read_csv(out / "ETCO2_anova.csv", sep=";", index_col=0)["Den DF"].iloc[0] == 9
    assert pd.read_csv(out / "CBFV_anova.csv", sep=";", index_col=0)["Den DF"].iloc[0] == 12
    anova = pd.read_csv(out / "ABP_SPO_anova.csv", sep=";", index_col=0)
    assert anova["Pr > F"].iloc[0] < 0.05
    # sphericity columns agree with pingouin.rm_anova on the same data
    long = medians.reset_index().melt(id_vars="Subject", value_vars=[f"{c}_ABP_SPO" for c in CONDITIONS])
    expected = pg.rm_anova(dv="value", within="variable", subject="Subject", data=long, correction=True)
    for column in ["eps", "p_GG_corr", "W_spher", "p_spher"]:
        assert anova[column].iloc[0] == pytest.approx(expected[column].iloc[0], rel=1e-9)
    assert anova["sphericity"].iloc[0] == expected["sphericity"].iloc[0]
    posthoc = pd.read_csv(out / "ABP_SPO_posthoc.csv", sep=";")
    assert len(posthoc) == 6 and posthoc["significant"].all()

    write_mean_costs(config)
    CompareConditions(make_ctx("anova")).run()
    CollectResults(make_ctx("results")).run()
    out = config.stage_dir("results") / "statistics"
    raw = pd.read_csv(out / "signal_medians.csv", sep=";")
    assert raw["Variable"].tolist() == ["ABP", "ABP_SPO", "ABP_SPP", "ABP_RR", "CBFV", "CBFV_SPO", "CBFV_SPP",
                                        "CBFV_RR", "ETCO2"]
    assert raw.set_index("Variable")["n"].to_dict() == {**dict.fromkeys(raw["Variable"][:-1], 5), "ETCO2": 4}
    row = raw.set_index("Variable").loc["ABP_SPO"]
    assert row["B10_median"] == pytest.approx(medians["B10_ABP_SPO"].median())
    assert row["p_GG_corr"] == pytest.approx(anova["p_GG_corr"].iloc[0])
    assert row["p_corr BAS vs B15"] == pytest.approx(
        posthoc.set_index(["A", "B"]).loc[("BAS_ABP_SPO", "B15_ABP_SPO"), "p_corr"])
    tex = (out / "signal_medians.tex").read_text(encoding="utf-8")
    assert tex.startswith(r"\begin{table}[H]") and tex.rstrip().endswith(r"\end{table}")
    assert " & ".join(["Metric", "Baseline", "6 bpm", "10 bpm", "15 bpm", "RM-ANOVA"]) in tex
    # ABP_SPO grows by 10 per condition: every comparison is significant, so 15 bpm is marked against all the others
    line = next(line for line in tex.splitlines() if line.startswith(r"$\text{ABP}_\text{SPO}$"))
    b15 = line.split(" & ")[4]
    assert "*" in b15 and r"\#" in b15 and r"\dagger" in b15
    assert r"$\text{EtCO}_2$: $n = 4$" in tex


def write_mean_costs(config):
    """
    Mean DTW costs of subjects V1-V8 (index Subject, columns {method}_{condition} in alphabetical order as written by
    `mean_costs`): lowest at 6 bpm, the td-method ten times the d-method.
    """
    rng = np.random.default_rng(2)
    level = {"BAS": 0.08, "B6": 0.04, "B10": 0.06, "B15": 0.08}
    out = config.stage_dir("mean_costs")
    out.mkdir(parents=True)
    for pair in ["ABP_SPO-CBFV_SPO", "ABP_SPP-CBFV_SPP", "ABP_RR-CBFV_RR"]:
        df = pd.DataFrame({f"{method}_{c}": scale * (level[c] + rng.normal(0, 0.003, 8))
                           for method, scale in (("d-method", 1), ("td-method", 10)) for c in sorted(level)},
                          index=pd.Index([f"V{v}" for v in range(1, 9)], name="Subject"))
        df.to_csv(out / f"{pair}.csv", sep=";")


def test_costs_medians(config, make_ctx):
    write_paired(config)
    TabulateMedians(make_ctx("tables")).run()
    CompareMetricMedians(make_ctx("metric_anova")).run()
    write_mean_costs(config)
    CompareConditions(make_ctx("anova")).run()
    CollectResults(make_ctx("results")).run()
    out = config.stage_dir("results") / "statistics"
    raw = pd.read_csv(out / "costs_medians.csv", sep=";")
    # methods in alphabetical order, pairs in the order of [analysis]
    assert list(zip(raw["Method"], raw["Pair"])) == [
        (m, p) for m in ("d-method", "td-method") for p in ("ABP_SPO-CBFV_SPO", "ABP_SPP-CBFV_SPP", "ABP_RR-CBFV_RR")]
    assert (raw["n"] == 8).all()
    costs = pd.read_csv(config.stage_dir("mean_costs") / "ABP_RR-CBFV_RR.csv", sep=";", index_col=0)
    row = raw[(raw["Method"] == "td-method") & (raw["Pair"] == "ABP_RR-CBFV_RR")].iloc[0]
    assert row["B6_median"] == pytest.approx(costs["td-method_B6"].median())
    assert row["B15_Q3"] == pytest.approx(costs["td-method_B15"].quantile(0.75))
    anova = pd.read_csv(config.stage_dir("anova") / "ABP_RR-CBFV_RR" / "td-method_anova_results.csv", sep=";")
    assert row["p_GG_corr"] == pytest.approx(anova["p_GG_corr"].iloc[0])
    # the post-hoc file of pingouin has the conditions in alphabetical order: B6 vs BAS is (A, B) = (B6, BAS)
    posthoc = pd.read_csv(config.stage_dir("anova") / "ABP_RR-CBFV_RR" / "td-method_posthoc_results.csv", sep=";")
    expected = posthoc.set_index(["A", "B"]).loc[("td-method_B6", "td-method_BAS"), "p_corr"]
    assert row["p_corr BAS vs B6"] == pytest.approx(expected) and expected < 0.001
    tex = (out / "costs_medians.tex").read_text(encoding="utf-8")
    assert r"\label{tab:costs_medians}" in tex and r"\multicolumn{6}{c}{\textbf{td-method}} \\" in tex
    line = next(line for line in tex.splitlines()
                if line.startswith(r"$\text{ABP}_\text{RR} \times \text{CBFV}_\text{RR}$ & 0.8"))
    # td-method costs around 0.4-0.8: two decimals; 6 bpm differs from baseline, 10 and 15 bpm from 6 bpm
    cells = line.split(" & ")
    assert cells[1] == f"{row['BAS_median']:.2f}" and cells[2].endswith("$^{***}$") and r"\#\#\#" in cells[3]
    assert "(0.0" in tex  # d-method: three decimals
