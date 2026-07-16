"""
Analysis module — workspace, dexterity, singularity, reachability,
benchmarks, and report generation.

This is the canonical analysis layer.  The legacy workspace/ folder
retains its modules for backward compatibility.
"""
from analysis.workspace     import generate_workspace_data
from analysis.dexterity     import manipulability_index, condition_number
from analysis.singularity   import check_singularity, singularity_measure
from analysis.reachability  import reachability_fraction
from analysis.benchmark     import BenchmarkSuite
from analysis.reports       import AnalysisReport
