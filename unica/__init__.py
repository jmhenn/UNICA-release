"""UNICA: boundary constants of differential equations for Feynman integrals from conditions
at singular points.

Input: a differential equation (on lines through a base point, at a fixed rational eps), the
conditions to impose at its singular points, and a few known values.  Output: the vector of
basis integrals at the base point with an explicit status, or the number of constants that
the conditions leave free.

The conditions with a name are the exponent condition ("exponent") and the analyticity
condition ("analyticity"); see unica.conditions.
"""
__version__ = "0.3.1"

from .blocks import (BlockSet, count_constants, load_blocks, load_reference, merge_blocks, residuals, save_blocks,
                     solve_blocks)
from .conditions import ConditionBlock
from .de import LineDE
from .io import DESystem, line_de_from_dict, load_de, load_system
from .regularity import regularity
from .results import analyse
from .run import build_pass, build_passes, load_spec, run_spec

__all__ = ["LineDE", "DESystem", "load_de", "load_system", "line_de_from_dict",
           "load_spec", "run_spec", "build_pass", "build_passes", "analyse",
           "BlockSet", "ConditionBlock", "save_blocks", "load_blocks", "merge_blocks", "count_constants",
           "solve_blocks", "residuals", "load_reference", "regularity"]
