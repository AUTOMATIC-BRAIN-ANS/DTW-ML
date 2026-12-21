"""
Stage `results` (tables, metric_anova, mean_costs, anova, cv_results -> results): the tables of the paper, grouped in
directories:
- statistics/ -- signal_medians.{csv,tex} and costs_medians.{csv,tex} (statistics.py);
- classification/scores/ and classification/feature_importance/ -- {model}.csv and {model}_values.csv
  (classification.py).
"""

from ddtw_ml.pipeline import Stage
from ddtw_ml.stages.results.classification import IMPORTANCE, SCORES, write_classification
from ddtw_ml.stages.results.statistics import COSTS_MEDIANS, SIGNAL_MEDIANS, write_costs_medians, write_signal_medians

STATISTICS = "statistics"
CLASSIFICATION = "classification"


class CollectResults(Stage):
    def run(self) -> None:
        ctx = self.ctx
        # baseline first, then the paced conditions in the order of the config
        conditions = sorted(ctx.analysis["conditions"], key=lambda c: c != "BAS")
        # distance method first, as in the tables of the paper
        methods, pairs = sorted(ctx.analysis["methods"]), ctx.analysis["pairs"]
        statistics = ctx.output(STATISTICS)
        n = write_signal_medians(ctx.input("tables"), ctx.input("metric_anova"), conditions, ctx.analysis["metrics"],
                                 statistics)
        ctx.processed(f"{STATISTICS}/{SIGNAL_MEDIANS}.{{csv,tex}} ({n} rows)")
        n = write_costs_medians(ctx.input("mean_costs"), ctx.input("anova"), conditions, methods, pairs, statistics)
        ctx.processed(f"{STATISTICS}/{COSTS_MEDIANS}.{{csv,tex}} ({n} rows)")
        models = write_classification(ctx.input("cv_results"), ctx.output(CLASSIFICATION, SCORES),
                                      ctx.output(CLASSIFICATION, IMPORTANCE), methods, pairs)
        if not models:
            self.log.warning(f"No classification results in {ctx.input('cv_results')}")
        for model in models:
            ctx.processed(f"{CLASSIFICATION}/{{{SCORES},{IMPORTANCE}}}/{model}.csv")
