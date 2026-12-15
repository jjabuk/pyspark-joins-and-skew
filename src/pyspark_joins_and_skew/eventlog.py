"""What each task of a query did, from Spark's event log: no Spark UI needed.

The Spark server writes an event log to data/spark-events/: one JSON line per event, one file
per server start. DuckDB reads the newest file as tables:

  tasks    one row per finished task: its stage, run time, rows and bytes read from the shuffle
  stages   one row per stage: tasks, median and longest task, median and largest shuffle read
  queries  one row per SQL execution: duration, tasks, the query
  plans    the physical plan of each execution, as adaptive execution (AQE) last left it

A stage whose largest task reads far more rows than its median is skewed: one partition got
much more data than the others, and the whole stage waits for it.
"""

import glob
import os
import time
from dataclasses import dataclass

import duckdb
import pandas as pd
from pyspark.sql import Row, SparkSession

from pyspark_joins_and_skew.env import ROOT

EVENTS = ROOT / "data" / "spark-events"

EVENT_SQL = r"""
CREATE SCHEMA spark;
-- The file is still being written: a half-written last line is skipped, not an error.
CREATE TEMP TABLE ev AS
SELECT json FROM read_ndjson_objects('{path}', ignore_errors = true)
WHERE regexp_matches(json->>'Event',
    '(TaskEnd|JobStart|SQLExecutionStart|SQLExecutionEnd|AdaptiveExecutionUpdate)$');

-- Which SQL execution (one query) each stage belongs to.
CREATE TABLE spark.job_stages AS
SELECT DISTINCT (json->'Properties'->>'spark.sql.execution.id')::int AS execution_id,
       unnest(from_json(json->'Stage IDs', '["int"]')) AS stage
FROM ev WHERE json->>'Event' = 'SparkListenerJobStart';

CREATE TABLE spark.tasks AS
SELECT j.execution_id, t.stage, t.task_id, t.run_ms, t.shuffle_rows, t.shuffle_bytes
FROM (
    SELECT (json->>'Stage ID')::int AS stage,
           (json->'Task Info'->>'Task ID')::bigint AS task_id,
           (json->'Task Metrics'->>'Executor Run Time')::int AS run_ms,
           (json->'Task Metrics'->'Shuffle Read Metrics'->>'Total Records Read')::bigint
               AS shuffle_rows,
           -- Compressed bytes, as the map tasks wrote them: what AQE's size limits measure.
           (json->'Task Metrics'->'Shuffle Read Metrics'->>'Local Bytes Read')::bigint
             + (json->'Task Metrics'->'Shuffle Read Metrics'->>'Remote Bytes Read')::bigint
               AS shuffle_bytes
    FROM ev WHERE json->>'Event' = 'SparkListenerTaskEnd') t
LEFT JOIN spark.job_stages j USING (stage);

CREATE TABLE spark.stages AS
SELECT execution_id, stage, count(*) AS tasks,
       median(run_ms)::int AS median_ms, max(run_ms) AS max_ms,
       median(shuffle_rows)::bigint AS median_rows, max(shuffle_rows) AS max_rows,
       max(shuffle_bytes) AS max_bytes
FROM spark.tasks GROUP BY execution_id, stage;

CREATE TABLE spark.queries AS
WITH s AS (
    SELECT (json->>'executionId')::int AS execution_id, (json->>'time')::bigint AS start_ms
    FROM ev WHERE json->>'Event' LIKE '%SQLExecutionStart'),
e AS (
    SELECT (json->>'executionId')::int AS execution_id, (json->>'time')::bigint AS end_ms
    FROM ev WHERE json->>'Event' LIKE '%SQLExecutionEnd'),
t AS (SELECT execution_id, count(*) AS tasks FROM spark.tasks GROUP BY execution_id)
SELECT s.execution_id, e.end_ms - s.start_ms AS duration_ms, coalesce(t.tasks, 0) AS tasks
FROM s LEFT JOIN e USING (execution_id) LEFT JOIN t USING (execution_id);

-- The last plan AQE reported for each execution; the final one when there is one.
CREATE TABLE spark.plans AS
SELECT execution_id, plan FROM (
    SELECT (json->>'executionId')::int AS execution_id,
           json->>'physicalPlanDescription' AS plan,
           row_number() OVER (PARTITION BY (json->>'executionId')::int
                              ORDER BY (json->>'physicalPlanDescription')
                                       LIKE '%isFinalPlan=true%' DESC) AS n
    FROM ev WHERE (json->>'Event') LIKE '%AdaptiveExecutionUpdate')
WHERE n = 1;
DROP TABLE ev;
"""

# Settings the experiments change. Each run starts from Spark's defaults for all of them.
SETTINGS = [
    "spark.sql.autoBroadcastJoinThreshold",
    "spark.sql.adaptive.coalescePartitions.enabled",
    "spark.sql.adaptive.skewJoin.enabled",
    "spark.sql.adaptive.skewJoin.skewedPartitionThresholdInBytes",
    "spark.sql.adaptive.skewJoin.skewedPartitionFactor",
    "spark.sql.adaptive.advisoryPartitionSizeInBytes",
]


def newest_log() -> str | None:
    files = sorted(glob.glob(str(EVENTS / "local-*")), key=os.path.getmtime)
    return files[-1] if files else None


def load() -> duckdb.DuckDBPyConnection:
    """The newest event log, as tables in schema `spark` of an in-memory DuckDB."""
    path = newest_log()
    if path is None:
        raise FileNotFoundError(f"no event log in {EVENTS}: run `make up` and a query first")
    con = duckdb.connect()
    con.execute(EVENT_SQL.format(path=path))
    return con


def _value(con: duckdb.DuckDBPyConnection, sql: str):
    """DuckDB 2 keeps a result open until it is read to the end; `fetchall` reads it all."""
    rows = con.execute(sql).fetchall()
    return rows[0][0] if rows else None


def latest_execution() -> int:
    """The newest finished SQL execution so far, -1 if none: pass it to `report(after=...)`."""
    value = _value(
        load(), "SELECT max(execution_id) FROM spark.queries WHERE duration_ms IS NOT NULL"
    )
    return -1 if value is None else value


def final_joins(plan: str | None) -> list[str]:
    """The join and shuffle-read lines of a plan's tree, from AQE's final plan if it has one."""
    if not plan:
        return []
    tree = plan.split("\n\n")[0]
    if "== Final Plan ==" in tree:
        tree = tree.split("== Final Plan ==")[1].split("== Initial Plan ==")[0]
    return [
        line.strip(" :+-*")
        for line in tree.splitlines()
        if "Join" in line or "AQEShuffleRead" in line
    ]


@dataclass(frozen=True)
class Report:
    execution_id: int
    stages: pd.DataFrame
    joins: list[str]

    @property
    def most_rows_in_one_task(self) -> int:
        return int(self.stages["max_rows"].max())


def report(after: int = -1, min_tasks: int = 3, wait_s: float = 15.0) -> Report:
    """The stages and final joins of the newest query after `after` with at least `min_tasks`
    tasks. Spark writes the log a moment after the query returns, so this waits for it."""
    deadline = time.time() + wait_s
    while True:
        con = load()
        execution_id = _value(
            con,
            f"""SELECT max(execution_id) FROM spark.queries
                WHERE duration_ms IS NOT NULL AND tasks >= {min_tasks}
                  AND execution_id > {after}""",
        )
        if execution_id is not None:
            stages = con.execute(
                f"""SELECT stage, tasks, median_ms, max_ms, median_rows, max_rows, max_bytes
                    FROM spark.stages WHERE execution_id = {execution_id} ORDER BY stage"""
            ).df()
            plan = _value(con, f"SELECT plan FROM spark.plans WHERE execution_id = {execution_id}")
            return Report(execution_id, stages, final_joins(plan))
        if time.time() > deadline:
            raise TimeoutError(f"no query after execution {after} in {newest_log()}")
        time.sleep(0.5)


def heaviest_tasks(r: Report, n: int = 5) -> pd.DataFrame:
    """The `n` tasks that read the most shuffle rows in the stage where one task read the most:
    one row per task, with the compressed bytes it read."""
    stage = int(r.stages.loc[r.stages["max_rows"].idxmax(), "stage"])
    return (
        load()
        .execute(
            f"""SELECT task_id, shuffle_rows, shuffle_bytes FROM spark.tasks
            WHERE stage = {stage} ORDER BY shuffle_rows DESC LIMIT {n}"""
        )
        .df()
    )


def median_task_bytes(r: Report) -> float:
    """The median compressed bytes a task read, in the stage where one task read the most."""
    stage = int(r.stages.loc[r.stages["max_rows"].idxmax(), "stage"])
    return _value(load(), f"SELECT median(shuffle_bytes) FROM spark.tasks WHERE stage = {stage}")


def run(spark: SparkSession, sql: str, settings: dict[str, str]) -> tuple[list[Row], Report]:
    """Run `sql` with `settings` on top of Spark's defaults; return its rows and what its
    tasks did. Every setting in SETTINGS is back at its default afterwards."""
    before = latest_execution()
    for key in SETTINGS:
        spark.conf.unset(key)
    try:
        for key, value in settings.items():
            spark.conf.set(key, value)
        rows = spark.sql(sql).collect()
    finally:
        for key in SETTINGS:
            spark.conf.unset(key)
    return rows, report(after=before)
