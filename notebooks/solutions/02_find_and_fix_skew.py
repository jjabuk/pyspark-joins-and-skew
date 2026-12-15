import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 02 · Solutions

    Answers to the exercises of `notebooks/02_find_and_fix_skew.py`. Each answer checks itself:
    run this file as a script (`uv run python notebooks/solutions/...`) and a failed check
    raises.
    """)


@app.cell
def _():
    import pandas as pd

    from pyspark_joins_and_skew import data, eventlog, plans
    from pyspark_joins_and_skew.env import stack_env
    from pyspark_joins_and_skew.spark import session

    spark = session(stack_env())
    data.register(spark)
    SKEWED = {
        "spark.sql.autoBroadcastJoinThreshold": "-1",
        "spark.sql.adaptive.coalescePartitions.enabled": "false",
        "spark.sql.adaptive.skewJoin.enabled": "false",
    }

    def salted(salts: int) -> str:
        """Fix C of notebook 02, with `salts` salts."""
        return f"""
        WITH e AS (
            SELECT product_id, quantity, pmod(hash(event_id), {salts}) AS salt FROM events),
        p AS (
            SELECT product_id, category_id, price_cents, salt
            FROM products CROSS JOIN (SELECT id AS salt FROM range({salts})))
        SELECT p.category_id, count(*) AS events,
               sum(coalesce(e.quantity, 0) * p.price_cents) / 100 AS cart_value
        FROM e JOIN p ON p.product_id = e.product_id AND p.salt = e.salt
        GROUP BY p.category_id
        ORDER BY p.category_id
        """

    return SKEWED, data, eventlog, pd, plans, salted, spark


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 02.1 · Salt size
    """)


@app.cell
def _(SKEWED, data, eventlog, pd, salted, spark):
    expected, _skewed = eventlog.run(spark, data.PER_CATEGORY_SQL.format(hint=""), SKEWED)
    _results = {1: _skewed}
    for _salts in (4, 16, 64, 256):
        _rows, _results[_salts] = eventlog.run(spark, salted(_salts), SKEWED)
        assert _rows == expected

    def _join_stage(r):
        return r.stages.loc[r.stages.max_rows.idxmax()]

    by_salts = pd.DataFrame(
        {
            salts: {
                "most rows in one task": r.most_rows_in_one_task,
                "median rows per task": int(_join_stage(r).median_rows),
                "product rows in the join": 300 * salts,
            }
            for salts, r in _results.items()
        }
    ).T.rename_axis("salts")
    _most = by_salts["most rows in one task"]
    assert list(_most) == sorted(_most, reverse=True)  # more salts, a smaller biggest task
    _median = by_salts["median rows per task"]
    assert list(_median) == sorted(_median)  # and a bigger median one
    # Each step of 4x helps less than the one before.
    assert _most[1] / _most[4] > _most[4] / _most[16] > _most[16] / _most[64]
    by_salts
    return (by_salts,)


@app.cell(hide_code=True)
def _(by_salts, mo):
    _even = 94_158 / 200
    mo.md(f"""
    **The biggest task shrinks, the median one grows, and the product side grows with every
    salt.** With 4 salts the hot product is cut into 4 pieces of about 5,700 rows, and the
    biggest task holds one of them. With more salts the pieces get smaller than what an ordinary
    partition holds anyway, and the biggest task stops being the hot product: the floor is the
    rows spread evenly, about {_even:,.0f} per task of 200, and with 256 salts there are more
    salted keys than partitions. Meanwhile every salt is another copy of all 300 products:
    {by_salts.loc[256, "product rows in the join"]:,} product rows at 256 salts for a table of
    300.

    Pick the smallest number of salts that brings the hot key down to an ordinary partition,
    here 16 or so. A salt costs a copy of the other side, so on a big other side it can cost
    more than the skew.

    ## 02.2 · Skew in an aggregation
    """)


@app.cell
def _(SKEWED, eventlog, mo, plans, spark):
    PER_PRODUCT = """
    SELECT product_id, count(*) AS events
    FROM events WHERE product_id IS NOT NULL
    GROUP BY product_id
    """
    _plan = plans.explain(spark, PER_PRODUCT)
    # Each map task counts its own rows per product before the shuffle.
    assert _plan.index("partial_count") > _plan.index("Exchange hashpartitioning(product_id")
    _rows, per_product = eventlog.run(spark, PER_PRODUCT, SKEWED)
    _map_tasks = int(per_product.stages.tasks.iloc[0])
    # A task of the shuffle reads one row per product of its partition and map task: the
    # median task, one product, reads one row from each map task.
    _shuffle = per_product.stages.iloc[-1]
    assert _shuffle.median_rows == _map_tasks
    assert per_product.most_rows_in_one_task < 100
    mo.vstack([mo.plain_text(_plan), per_product.stages])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **No task is overloaded.** The plan has two `HashAggregate`s around the `Exchange`. The lower
    one, `partial_count`, runs in each map task before the shuffle: it counts that task's rows
    per product, so a map task sends one row per product, the hot one included, however many
    events it read. The shuffle carries one row per product and map task: the median task
    reads one row from each map task (7 of them here), and the biggest a few dozen, for a
    partition that several products hash to. The upper `HashAggregate` adds them up. The hot
    product's 23,000 events reach its partition as one row per map task.

    That works because a count can be added up in pieces. An aggregate that cannot be split
    like that, or a join, has to bring all the rows of a key together, and there skew shows.
    """)


if __name__ == "__main__":
    app.run()
