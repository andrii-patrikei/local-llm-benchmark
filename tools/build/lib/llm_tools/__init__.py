"""Helpers for a local coding model: check plots before saving them.

    from llm_tools import check_figure, check_plotly, jitter_in_cells, grid_imshow
"""
from .plotcheck import check_figure, grid_imshow
from .plotly_check import check_plotly
from .jitter import jitter_in_cells

__all__ = ["check_figure", "grid_imshow", "check_plotly", "jitter_in_cells"]
