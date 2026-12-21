"""
Stage `results`: tables of the paper (statistics and classification), raw and ready to paste.
Public interface: CollectResults (stage.py), run by the orchestrator or on its own.
"""

from ddtw_ml.stages.results.stage import CollectResults

__all__ = ["CollectResults"]
