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
    # Broadcast or sort-merge: how does Spark join the clicks with the products?

    *pyspark-joins-and-skew · PySpark over Spark Connect, Spark 4.1*

    Two weeks of the shop's click events, 125,000 rows, and its 300 products. Every event
    that names a product needs the product's category and price, so the query joins them on
    `product_id` and sums per category. Spark can run that join in more than one way. This
    notebook runs it each way, reads the physical plans as text, reads what every task did
    from Spark's event log, and checks that the answer stays the same. Each claim below is
    an `assert`.

    **What it shows**

    1. **Spark broadcasts the small side by itself.** Its estimate of the products file is far
       under the 10 MB limit, so the products go to every task and the events are not
       shuffled for the join: `BroadcastHashJoin`.
    2. **Over the limit, it is a sort-merge join.** Both sides are shuffled by `product_id`
       and sorted: `SortMergeJoin`, with an `Exchange` and a `Sort` on each side.
    3. **A hint picks the join in the query**: `MERGE`, `SHUFFLE_HASH`, `BROADCAST`.
    4. **The strategy changes how rows meet, not which.** Every plan returns the same rows.
    5. **The event log shows the work.** A broadcast join reads no events from a shuffle; a
       sort-merge join shuffles all 94,000 that name a product. With Spark's defaults those
       land in one task, because the whole shuffle is small.

    *Run it yourself:* `make up`, `make data`, then `make nb`. It takes a few seconds.
    """)


@app.cell
def _():
    import pandas as pd

    from pyspark_joins_and_skew import data, eventlog, plans
    from pyspark_joins_and_skew.env import stack_env
    from pyspark_joins_and_skew.spark import session

    spark = session(stack_env())
    data.register(spark)
    # Every run starts from Spark's defaults, also when a cell runs again.
    for _key in eventlog.SETTINGS:
        spark.conf.unset(_key)

    def query(hint: str = "") -> str:
        return data.PER_CATEGORY_SQL.format(hint=hint)

    return eventlog, pd, plans, query, spark


@app.cell(hide_code=True)
def _(mo, query):
    mo.md(rf"""
    The query, with an empty place for a hint:

    ```sql
    {query("{hint}").strip()}
    ```
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1 · What Spark picks by itself: broadcast

    Before it chooses a join, Spark estimates how big each side is. For a file it has no
    statistics about, the estimate is the size of the file. `EXPLAIN COST` prints it next to
    each scan:
    """)


@app.cell
def _(pd, plans, query, spark):
    _estimates = plans.scan_estimates(plans.explain(spark, query(), "COST"))
    # A scan is named by its first column: event_id for the events, product_id for products.
    estimate = {"events": _estimates["event_id"], "products": _estimates["product_id"]}
    LIMIT = 10 * 1024**2  # spark.sql.autoBroadcastJoinThreshold, 10 MB by default
    assert estimate["products"] < LIMIT / 100 < LIMIT < estimate["events"]
    pd.DataFrame(
        {
            "Spark's estimate": {k: f"{v / 1024:,.1f} KiB" for k, v in estimate.items()},
            "under the 10 MB limit": {k: v < LIMIT for k, v in estimate.items()},
        }
    )
    return (estimate,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The products are under `spark.sql.autoBroadcastJoinThreshold` (10 MB by default), so
    Spark collects them once, sends a copy to every task, and joins there:
    """)


@app.cell
def _(mo, plans, query, spark):
    broadcast_plan = plans.explain(spark, query())
    assert plans.join_strategy(broadcast_plan) == "BroadcastHashJoin"
    # No shuffle by the join key: the events go straight into the join.
    assert "Exchange hashpartitioning(product_id" not in broadcast_plan
    mo.vstack(
        [
            mo.md(f"**Join strategy:** `{plans.join_strategy(broadcast_plan)}`"),
            mo.plain_text(broadcast_plan),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **How to read it**, from the bottom up:

    - `FileScan json [product_id, category_id, price_cents]` → `BroadcastExchange`: the
      products are collected and sent whole to every task. That is the only data the join
      moves.
    - `FileScan json [product_id, quantity]` → `Filter` → `BroadcastHashJoin`: the events go
      into the join **without an `Exchange`**. Each task joins its own share of the events
      with its copy of the products. Spark reads only the two columns the query needs.
    - `BuildRight`: the hash table is built from the right side, the products.
    - The `Exchange hashpartitioning(category_id, 200)` above the join belongs to the
      `GROUP BY category_id`, not to the join.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 · Over the limit: sort-merge join

    The limit is a setting. At 10 KB the products (about 16 KB) are over it, and Spark falls
    back to its join for two big tables: both sides are shuffled by the join key, each
    partition is sorted, and the two sorted streams are merged.
    """)


@app.cell
def _(estimate, mo, plans, query, spark):
    spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "10KB")
    try:
        merge_plan = plans.explain(spark, query())
    finally:
        spark.conf.unset("spark.sql.autoBroadcastJoinThreshold")
    assert estimate["products"] > 10 * 1024
    assert plans.join_strategy(merge_plan) == "SortMergeJoin"
    # One shuffle by the join key on each side, and a sort on each side.
    assert merge_plan.count("Exchange hashpartitioning(product_id") == 2
    assert merge_plan.count("Sort [product_id") == 2
    mo.vstack(
        [
            mo.md(f"**Join strategy:** `{plans.join_strategy(merge_plan)}`"),
            mo.plain_text(merge_plan),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **How to read it:**

    - Both sides pass through `Exchange hashpartitioning(product_id, 200)`. A row goes to
      partition `pmod(hash(product_id), 200)`, so the events and the product with the same
      `product_id` land in the same partition. **All the events that name a product are
      shuffled**, not only the small table.
    - `Sort [product_id ASC]` on both sides, then `SortMergeJoin`: two cursors walk the two
      sorted lists side by side.
    - The price is the shuffle and the sort of the big side. The gain is that neither side has
      to fit in a task's memory: this is why Spark uses it when neither side is small.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 · A hint picks the join in the query

    A setting changes every query of the session. A hint asks for a strategy in one query, and
    names the side it is about (`p` is the alias of the products):
    """)


@app.cell
def _(pd, plans, query, spark):
    HINTS = {
        "(none)": "",
        "MERGE(p)": "/*+ MERGE(p) */",
        "SHUFFLE_HASH(p)": "/*+ SHUFFLE_HASH(p) */",
        "BROADCAST(p)": "/*+ BROADCAST(p) */",
    }
    hinted = {name: plans.explain(spark, query(hint)) for name, hint in HINTS.items()}
    _summary = pd.DataFrame(
        {
            name: {
                "join": plans.join_strategy(plan),
                "shuffles by product_id": plan.count("Exchange hashpartitioning(product_id"),
                "sorts by product_id": plan.count("Sort [product_id"),
            }
            for name, plan in hinted.items()
        }
    ).T
    assert list(_summary["join"]) == [
        "BroadcastHashJoin",
        "SortMergeJoin",
        "ShuffledHashJoin",
        "BroadcastHashJoin",
    ]
    # A shuffled hash join shuffles both sides like a sort-merge join, but does not sort.
    assert _summary.loc["SHUFFLE_HASH(p)", "shuffles by product_id"] == 2
    assert _summary.loc["SHUFFLE_HASH(p)", "sorts by product_id"] == 0
    _summary
    return HINTS, hinted


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `SHUFFLE_HASH` shuffles like a sort-merge join, then builds a hash table of the products in
    each partition instead of sorting both sides. It saves the sort and needs the build side
    of each partition in memory. `MERGE` turns the broadcast off for this query only.

    ## 4 · Same answer
    """)


@app.cell
def _(HINTS, mo, query, spark):
    answers = {name: spark.sql(query(hint)).collect() for name, hint in HINTS.items()}
    _first = answers["(none)"]
    assert all(rows == _first for rows in answers.values())
    assert len(_first) == 12
    mo.md(
        f"All four plans return the same **{len(_first)} rows**, one per category: "
        "the strategy changes how the rows meet, not which rows meet."
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5 · What the tasks did

    A plan says what Spark meant to do. The event log says what it did: the server writes one
    JSON line per finished task to `data/spark-events/`, and DuckDB reads it as tables
    (`src/pyspark_joins_and_skew/eventlog.py`). One row per stage below: how many tasks, the
    median and longest task, and the median and largest number of rows one task read from a
    shuffle.
    """)


@app.cell
def _(HINTS, eventlog, mo, query, spark):
    work = {name: eventlog.run(spark, query(HINTS[name]), {})[1] for name in ("(none)", "MERGE(p)")}
    _broadcast, _merge = work["(none)"], work["MERGE(p)"]
    # Broadcast: the only shuffle rows are the per-category partial counts.
    assert _broadcast.most_rows_in_one_task < 1_000
    # Sort-merge: every event that names a product comes out of a shuffle.
    assert _merge.most_rows_in_one_task > 90_000
    mo.ui.tabs(
        {
            "broadcast (no hint)": mo.vstack(
                [
                    _broadcast.stages,
                    mo.md("Final plan: " + ", ".join(f"`{j}`" for j in _broadcast.joins)),
                ]
            ),
            "sort-merge (MERGE)": mo.vstack(
                [_merge.stages, mo.md("Final plan: " + ", ".join(f"`{j}`" for j in _merge.joins))]
            ),
        }
    )
    return (work,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **How to read it:** the stage with 7 tasks reads the event files; the one with a single
    task reads the products. In the sort-merge run, the next stage reads the shuffle and does
    the join, and one task reads all 94,000 events that name a product.

    One task, not 200: `AQEShuffleRead` in the final plan is adaptive query execution (AQE).
    After the map side has run, AQE sees that the whole shuffle is a few hundred kilobytes and
    merges the 200 partitions into one, which is the right choice for so little data. It also
    hides what the 200 partitions would have held. Notebook 02 turns that merging off and
    finds one partition with far more rows than the others.
    """)


@app.cell
def _(eventlog, work):
    # The single task of the join stage, from the log.
    _heaviest = eventlog.heaviest_tasks(work["MERGE(p)"], 3)
    assert len(_heaviest) == 1
    _heaviest
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Exercises

    Solve each one in a new cell below. The answers, each checked by an `assert`, are in
    `notebooks/solutions/01_broadcast_or_sort_merge.py`.

    1. **Where the limit is.** Find the value of `spark.sql.autoBroadcastJoinThreshold`, to
       the kilobyte, at which Spark stops broadcasting the products. Then look at the events
       side in `EXPLAIN COST`: Spark estimates it at 5.5 MiB after keeping two columns, also
       under the default 10 MB. Work that number out by hand from the size of the files, and
       say why Spark broadcasts the products and not the events.
    2. **Broadcast the big side.** Run the query with `/*+ BROADCAST(e) */`. Does Spark
       follow a hint for a side it estimates at 47 MiB on disk? Which side is the hash table
       built from now, and what does the event log say about the shuffles of the join?
    3. **The grain trap.** The views `orders` and `order_items` hold one row per order and
       one per order line. Revenue per category, written as `sum(o.total_cents)` over
       `orders JOIN order_items JOIN products`, adds up to more than all orders together. By
       how much, and why? Write it so that the categories add up to the orders' total.

    ## What next

    - `make tasks` prints the same stage table for the last query that ran on the server,
      whichever client sent it.
    - Notebook 02 makes the join skewed, measures it in the event log, and fixes it four
      ways.
    """)


if __name__ == "__main__":
    app.run()
