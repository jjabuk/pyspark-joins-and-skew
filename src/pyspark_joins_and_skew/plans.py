"""Reading Spark's plans as text: which join it chose, and how big it thinks each side is."""

import re

from pyspark.sql import SparkSession

JOINS = ("BroadcastHashJoin", "SortMergeJoin", "ShuffledHashJoin", "BroadcastNestedLoopJoin")
UNITS = {"B": 1, "KiB": 1024, "MiB": 1024**2, "GiB": 1024**3, "TiB": 1024**4, "EiB": 1024**6}


def explain(spark: SparkSession, sql: str, mode: str = "") -> str:
    """The plan of `sql` as text: what df.explain() prints, returned instead.
    mode "COST" adds the optimizer's size estimates to the logical plan."""
    return spark.sql(f"EXPLAIN {mode} {sql}").first()[0]


def join_strategy(plan: str) -> str:
    """The join operators of a physical plan, e.g. 'BroadcastHashJoin'."""
    return ", ".join(sorted(set(re.findall("|".join(JOINS), plan))))


def to_bytes(size: str) -> float:
    """'15.8 KiB' -> 16179.2: a size as Spark prints it."""
    number, unit = size.split()
    return float(number) * UNITS[unit]


def scan_estimates(cost_plan: str) -> dict[str, float]:
    """The optimizer's size estimate of each file scan in an EXPLAIN COST plan, in bytes,
    keyed by the scan's first column. The estimate is the size of the files on disk."""
    estimates = {}
    for line in cost_plan.split("== Physical Plan ==")[0].splitlines():
        match = re.search(r"Relation \[(\w+)#.*Statistics\(sizeInBytes=([\d.]+ \w+)", line)
        if match:
            estimates[match.group(1)] = to_bytes(match.group(2))
    return estimates
