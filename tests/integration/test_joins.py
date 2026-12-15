"""On the running server (make up) with the files of make data."""

import pytest

from pyspark_joins_and_skew import data, eventlog, plans

pytestmark = pytest.mark.integration

SKEWED = {
    "spark.sql.autoBroadcastJoinThreshold": "-1",
    "spark.sql.adaptive.coalescePartitions.enabled": "false",
    "spark.sql.adaptive.skewJoin.enabled": "false",
}


def test_every_join_strategy_gives_the_same_answer(spark):
    answers = {}
    for hint in ["", "/*+ MERGE(p) */", "/*+ SHUFFLE_HASH(p) */"]:
        sql = data.PER_CATEGORY_SQL.format(hint=hint)
        answers[plans.join_strategy(plans.explain(spark, sql))] = spark.sql(sql).collect()
    assert set(answers) == {"BroadcastHashJoin", "SortMergeJoin", "ShuffledHashJoin"}
    first = answers["BroadcastHashJoin"]
    assert len(first) == 12
    assert all(rows == first for rows in answers.values())


def test_the_event_log_shows_the_hot_partition_and_broadcast_removes_it(spark):
    sql = data.PER_CATEGORY_SQL.format(hint="")
    _, skewed = eventlog.run(spark, sql, SKEWED)
    join = skewed.stages.loc[skewed.stages.max_rows.idxmax()]
    assert join.tasks == 200
    assert join.max_rows > 100 * join.median_rows
    _, broadcast = eventlog.run(
        spark, sql, {**SKEWED, "spark.sql.autoBroadcastJoinThreshold": "10MB"}
    )
    assert broadcast.most_rows_in_one_task < skewed.most_rows_in_one_task / 100


def test_settings_are_back_at_their_defaults_after_a_run(spark):
    eventlog.run(spark, data.PER_CATEGORY_SQL.format(hint=""), SKEWED)
    assert spark.conf.get("spark.sql.autoBroadcastJoinThreshold") == "10485760b"  # 10 MB
