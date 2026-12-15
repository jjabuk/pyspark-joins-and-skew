import json

import pytest

from pyspark_joins_and_skew import eventlog, plans

COST_PLAN = """== Optimized Logical Plan ==
Join Inner, (product_id#15L = product_id#12L), Statistics(sizeInBytes=86.2 GiB)
:- Project [product_id#12L, quantity#13L], Statistics(sizeInBytes=5.5 MiB)
:  +- Relation [event_id#1,event_type#2,product_id#12L] json, Statistics(sizeInBytes=47.3 MiB)
+- Relation [product_id#15L,category_id#16L,price_cents#17L] json, Statistics(sizeInBytes=15.8 KiB)

== Physical Plan ==
Relation [ignored#1] json, Statistics(sizeInBytes=1.0 B)
"""

AQE_PLAN = """AdaptiveSparkPlan (20)
+- == Final Plan ==
   * SortMergeJoin(skew=true) Inner (13)
   :- AQEShuffleRead (5)
+- == Initial Plan ==
   SortMergeJoin Inner (29)

(1) Scan json
"""


def test_join_strategy_names_each_join_once():
    plan = "BroadcastHashJoin [a] ... BroadcastHashJoin [b] ... SortMergeJoin [c]"
    assert plans.join_strategy(plan) == "BroadcastHashJoin, SortMergeJoin"
    assert plans.join_strategy("Project [a]") == ""


@pytest.mark.parametrize(
    ("size", "expected"), [("12.0 B", 12), ("15.8 KiB", 15.8 * 1024), ("2.0 MiB", 2 * 1024**2)]
)
def test_to_bytes_reads_spark_sizes(size, expected):
    assert plans.to_bytes(size) == pytest.approx(expected)


def test_scan_estimates_reads_the_logical_plan_only():
    assert plans.scan_estimates(COST_PLAN) == {
        "event_id": pytest.approx(47.3 * 1024**2),
        "product_id": pytest.approx(15.8 * 1024),
    }


def test_final_joins_keeps_the_final_plan_of_an_aqe_plan():
    assert eventlog.final_joins(AQE_PLAN) == [
        "SortMergeJoin(skew=true) Inner (13)",
        "AQEShuffleRead (5)",
    ]
    assert eventlog.final_joins(None) == []


def test_event_log_tables(tmp_path, monkeypatch):
    """Two tasks of one stage of SQL execution 0, written as Spark writes them."""
    lines = [
        {"Event": "SparkListenerSQLExecutionStart", "executionId": 0, "time": 1000},
        {
            "Event": "SparkListenerJobStart",
            "Stage IDs": [3],
            "Properties": {"spark.sql.execution.id": "0"},
        },
        *[
            {
                "Event": "SparkListenerTaskEnd",
                "Stage ID": 3,
                "Task Info": {"Task ID": task},
                "Task Metrics": {
                    "Executor Run Time": ms,
                    "Shuffle Read Metrics": {
                        "Total Records Read": rows,
                        "Local Bytes Read": 100,
                        "Remote Bytes Read": 0,
                    },
                },
            }
            for task, ms, rows in [(1, 5, 10), (2, 50, 1000)]
        ],
        {"Event": "SparkListenerSQLExecutionEnd", "executionId": 0, "time": 1200},
    ]
    log = tmp_path / "local-1"
    log.write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    monkeypatch.setattr(eventlog, "EVENTS", tmp_path)
    r = eventlog.report(min_tasks=2, wait_s=0)
    assert r.execution_id == 0
    assert r.most_rows_in_one_task == 1000
    assert r.stages.to_dict("records")[0] == {
        "stage": 3,
        "tasks": 2,
        "median_ms": 28,
        "max_ms": 50,
        "median_rows": 505,
        "max_rows": 1000,
        "max_bytes": 100,
    }
    assert list(eventlog.heaviest_tasks(r, 1).shuffle_rows) == [1000]
