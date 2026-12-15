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
    # 01 · Solutions

    Answers to the exercises of `notebooks/01_broadcast_or_sort_merge.py`. Each answer checks
    itself: run this file as a script (`uv run python notebooks/solutions/...`) and a failed
    check raises.
    """)


@app.cell
def _():
    import pandas as pd

    from pyspark_joins_and_skew import data, eventlog, plans
    from pyspark_joins_and_skew.env import ROOT, stack_env
    from pyspark_joins_and_skew.spark import session

    spark = session(stack_env())
    data.register(spark)
    for _key in eventlog.SETTINGS:
        spark.conf.unset(_key)
    QUERY = data.PER_CATEGORY_SQL.format(hint="")

    def strategy_at(limit: str) -> str:
        spark.conf.set("spark.sql.autoBroadcastJoinThreshold", limit)
        try:
            return plans.join_strategy(plans.explain(spark, QUERY))
        finally:
            spark.conf.unset("spark.sql.autoBroadcastJoinThreshold")

    return QUERY, ROOT, data, eventlog, pd, plans, spark, strategy_at


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 01.1 · Where the limit is

    Stepping the limit down a kilobyte at a time:
    """)


@app.cell
def _(pd, strategy_at):
    by_limit = {f"{kb}KB": strategy_at(f"{kb}KB") for kb in range(18, 13, -1)}
    assert by_limit["16KB"] == "BroadcastHashJoin"
    assert by_limit["15KB"] == "SortMergeJoin"
    pd.Series(by_limit, name="join")
    return


@app.cell
def _(QUERY, ROOT, mo, plans, spark):
    _estimates = plans.scan_estimates(plans.explain(spark, QUERY, "COST"))
    products_bytes = _estimates["product_id"]
    assert 15 * 1024 < products_bytes < 16 * 1024
    # For a file with no statistics, the scan's estimate is the size of the files on disk.
    _files = sorted((ROOT / "data" / "clickstream").glob("dt=*/events.jsonl"))
    events_on_disk = sum(f.stat().st_size for f in _files)
    assert abs(_estimates["event_id"] - events_on_disk) / events_on_disk < 0.001
    mo.md(
        f"The products are estimated at **{products_bytes / 1024:.1f} KiB**, the size of "
        "`products.jsonl`: between 15 and 16 KB, so the limit flips the join there. The events "
        f"scan is estimated at **{events_on_disk / 1024**2:.1f} MiB**, the size of the "
        f"{len(_files)} event files."
    )
    return (events_on_disk,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **The events side by hand.** Spark has no row counts here, only the size of the files. When
    a `Project` keeps fewer columns, it scales the estimate by how wide the kept row is against
    the full one, with a fixed width per type: 8 bytes for a `bigint` or a `timestamp`, 20 for a
    `string`, plus 8 per row. The events have 8 strings and 5 bigints or timestamps, so a full
    row is 8 + 8·20 + 5·8 = 208 bytes wide that way; `(product_id, quantity)` is 8 + 8 + 8 = 24.
    """)


@app.cell
def _(QUERY, events_on_disk, mo, plans, spark):
    _cost = plans.explain(spark, QUERY, "COST")
    _line = next(line for line in _cost.splitlines() if "Project [product_id" in line)
    spark_estimate = plans.to_bytes(_line.split("sizeInBytes=")[1].split(")")[0])
    FULL_ROW = 8 + 8 * 20 + 5 * 8
    KEPT_ROW = 8 + 8 + 8
    by_hand = events_on_disk * KEPT_ROW / FULL_ROW
    # Spark prints the estimate rounded to one decimal of a MiB.
    assert abs(by_hand - spark_estimate) < 0.05 * 1024**2
    mo.md(
        f"`{events_on_disk:,} × {KEPT_ROW} / {FULL_ROW} = {by_hand / 1024**2:.2f} MiB`; Spark "
        f"prints **{spark_estimate / 1024**2:.1f} MiB**."
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Why the products, then.** Both sides are under 10 MB by these estimates, so either could be
    broadcast. Spark builds the hash table from the smaller one: the products, at 16 KB against
    5.5 MiB. It is an estimate from files, not a measurement: the hash table Spark would build
    from a side can be several times bigger than its estimate. With table statistics (from
    `ANALYZE TABLE`, or a table format such as Iceberg that keeps them) it estimates from row
    counts instead.

    ## 01.2 · Broadcast the big side
    """)


@app.cell
def _(data, eventlog, mo, plans, spark):
    _sql = data.PER_CATEGORY_SQL.format(hint="/*+ BROADCAST(e) */")
    _plan = plans.explain(spark, _sql)
    assert plans.join_strategy(_plan) == "BroadcastHashJoin"
    assert "BuildLeft" in _plan  # the events, the left side, are the hash table now
    assert "Exchange hashpartitioning(product_id" not in _plan
    _rows, broadcast_events = eventlog.run(spark, _sql, {})
    # No shuffle feeds the join: the only shuffle rows are the per-category partial counts.
    assert broadcast_events.most_rows_in_one_task < 1_000
    mo.vstack([mo.plain_text(_plan), broadcast_events.stages])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Spark follows the hint.** A hint overrides the size limit: the events are collected and
    sent to every task, `BuildLeft`, and the products go into the join without a shuffle. Here
    it works, because 94,000 rows of two columns are small. On big data the same hint makes
    Spark collect the whole big side to the driver and copy it to every executor, which is
    what the limit is there to prevent. A hint asks Spark to stop estimating; it should come
    from knowing the data.

    ## 01.3 · The grain trap
    """)


@app.cell
def _(mo, spark):
    WRONG = """
    SELECT p.category_id, sum(o.total_cents) AS revenue_cents
    FROM orders o JOIN order_items i USING (order_id)
                  JOIN products p ON p.product_id = i.product_id
    GROUP BY p.category_id
    """
    _wrong = spark.sql(f"SELECT sum(revenue_cents) FROM ({WRONG})").first()[0]
    orders_total = spark.sql("SELECT sum(total_cents) FROM orders").first()[0]
    # The extra is the total of every order with more than one line, once per extra line.
    _repeated = spark.sql("""
        SELECT sum(o.total_cents * (i.lines - 1)) AS extra, count(*) AS orders
        FROM orders o
        JOIN (SELECT order_id, count(*) AS lines FROM order_items GROUP BY order_id) i
          USING (order_id)
        WHERE i.lines > 1
    """).first()
    assert _wrong > orders_total
    assert _wrong - orders_total == _repeated.extra
    mo.md(
        f"The categories add up to **{_wrong:,}** cents; the orders to **{orders_total:,}**, "
        f"{(_wrong - orders_total) / orders_total:.1%} less. The difference is exactly the total "
        f"of the **{_repeated.orders}** orders with more than one line, counted once more for "
        "each extra line."
    )
    return WRONG, orders_total


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Why.** `total_cents` belongs to an order, the grain of `orders`. The join brings the rows
    down to the grain of an order line, and the order's total comes along on every line. Summed,
    an order with three lines counts three times, and in the category of each line, whichever
    product made up the money.

    **The fix:** sum a measure of the grain you are at. An order line has its own amount,
    `quantity × unit_price_cents`, and it belongs to one product, so to one category. The
    `orders` table is not needed at all.
    """)


@app.cell
def _(WRONG, mo, orders_total, pd, spark):
    RIGHT = """
    SELECT p.category_id, sum(i.quantity * i.unit_price_cents) AS revenue_cents
    FROM order_items i JOIN products p ON p.product_id = i.product_id
    GROUP BY p.category_id
    """
    _right = spark.sql(RIGHT).toPandas().set_index("category_id").revenue_cents
    _wrong = spark.sql(WRONG).toPandas().set_index("category_id").revenue_cents
    # Every order's total is the sum of its lines, so the categories add up to the orders.
    _mismatch = spark.sql("""
        SELECT count(*) FROM orders o
        JOIN (SELECT order_id, sum(quantity * unit_price_cents) AS lines_cents
              FROM order_items GROUP BY order_id) i USING (order_id)
        WHERE o.total_cents != i.lines_cents
    """).first()[0]
    assert _mismatch == 0
    assert _right.sum() == orders_total
    pd.DataFrame(
        {"sum(total_cents) after the join": _wrong, "sum of the lines": _right}
    ).sort_index()
    return


if __name__ == "__main__":
    app.run()
