"""
Plot `classification` (cv_results -> plots): the figure of every classifier (figure.pdf of the stage `cv_results`:
confusion matrix, ROC curves and permutation feature importance) gathered in one directory, named by its configuration:
{method}_{pair}_{model}_{validation}.pdf, e.g. td-method_ABP_RR-CBFV_RR_CatBoost_LOSO.pdf.
"""

import shutil

from ddtw_ml.pipeline import Stage
from ddtw_ml.stages.cv_results import FIGURE_FILE


class CollectClassificationFigures(Stage):
    def run(self) -> None:
        ctx = self.ctx
        path = ctx.input()
        out_dir = ctx.output()
        # {method}/{pair}/{model}/{validation}/figure.pdf
        figures = sorted(path.glob(f"*/*/*/*/{FIGURE_FILE}"))
        if not figures:
            self.log.warning(f"No {FIGURE_FILE} in {path}")
        for figure in figures:
            name = "_".join(figure.relative_to(path).parent.parts) + figure.suffix
            shutil.copyfile(figure, out_dir / name)
            ctx.processed(name)
