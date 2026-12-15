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
    # One product, a quarter of the events: finding and fixing a skewed join

    *pyspark-joins-and-skew · PySpark over Spark Connect, Spark 4.1*

    A shuffle sends each row to a partition by its key, so all the rows of one key meet in one
    task. When one key has far more rows than the others, that task does far more work, and
    the whole stage waits for it. That is skew. In the shop's clicks it comes from bots: they
    have no cookie, and they hit a few product pages over and over. This notebook finds the hot
    key, sees the overloaded task in Spark's event log, and fixes it four ways, checking each
    fix against the event log. Each claim below is an `assert`.

    **What it shows**

    1. **The hot key**: one product has a quarter of the product events, almost all from bots.
       It lands in one of 200 shuffle partitions, with hundreds of times the median rows.
    2. **The slow task**: in a sort-merge join, one task reads all of it.
    3. **Fix A, broadcast**: no shuffle of the events, no hot partition.
    4. **Fix B, AQE skew join**: Spark splits the partition after the shuffle, judged by its
       *compressed* size, which for a run of the same key is small.
    5. **Fix C, salting**: an extra join key spreads the hot key over 16 partitions.
    6. **Fix D, the question**: without the bots' events, the answer changes and the skew
       mostly goes.

    *Run it yourself:* `make up`, `make data`, then `make nb`. It takes about 15 seconds.
    """)


@app.cell
def _():
    import pandas as pd

    from pyspark_joins_and_skew import data, eventlog, plans
    from pyspark_joins_and_skew.env import stack_env
    from pyspark_joins_and_skew.spark import session

    spark = session(stack_env())
    data.register(spark)
    QUERY = data.PER_CATEGORY_SQL.format(hint="")
    return QUERY, eventlog, pd, plans, spark


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1 · Find the hot key

    Skew starts with a key that has far more rows than the others. Counting rows per key finds
    it. Bots are the events without a cookie:
    """)


@app.cell
def _(spark):
    top_products = spark.sql("""
        SELECT product_id, count(*) AS events, count_if(cookie_id IS NULL) AS bot_events,
               round(count(*) / sum(count(*)) OVER (), 3) AS share
        FROM events WHERE product_id IS NOT NULL
        GROUP BY product_id ORDER BY events DESC LIMIT 5
    """).toPandas()
    _top = top_products.iloc[0]
    assert _top.share > 0.2  # a quarter of all product events
    assert _top.bot_events / _top.events > 0.99  # and nearly all of them from bots
    HOT_PRODUCT = int(_top.product_id)
    top_products
    return (HOT_PRODUCT,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A shuffle does not give each key a partition of its own: it sends a row to partition
    `pmod(hash(product_id), 200)`, so each of the 200 partitions holds one or two of the 300
    products. The same formula in SQL shows the partitions before any join runs:
    """)


@app.cell
def _(HOT_PRODUCT, spark):
    partitions = spark.sql("""
        SELECT pmod(hash(product_id), 200) AS partition, count(*) AS rows,
               array_sort(collect_set(product_id)) AS products
        FROM events WHERE product_id IS NOT NULL GROUP BY 1
    """).toPandas()
    _hot = partitions.loc[partitions.rows.idxmax()]
    assert HOT_PRODUCT in _hot.products
    assert _hot.rows > 300 * partitions.rows.median()
    partitions.sort_values("rows", ascending=False).head(4)
    return (partitions,)


@app.cell(hide_code=True)
def _(mo, partitions):
    mo.md(f"""
    {len(partitions)} of the 200 partitions get any rows. The median of those holds
    **{int(partitions.rows.median())} rows**; the hot one **{int(partitions.rows.max()):,}**.
    The next ones down hold bot products too.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 · See the slow task

    With Spark's defaults this data shows no skew, for two reasons that notebook 01 met. Both
    are switched off for this run, and so is the fix Spark would apply by itself:

    - **broadcast off** (`autoBroadcastJoinThreshold = -1`): otherwise the products go to
      every task and the events meet no shuffle (fix A);
    - **partition merging off** (`coalescePartitions.enabled = false`): otherwise AQE merges
      the 200 small partitions into one, and the hot partition is lost among the others;
    - **skew join off** (`skewJoin.enabled = false`): to see the problem before AQE splits it
      (fix B).
    """)


@app.cell
def _(QUERY, eventlog, mo, spark):
    SKEWED = {
        "spark.sql.autoBroadcastJoinThreshold": "-1",
        "spark.sql.adaptive.coalescePartitions.enabled": "false",
        "spark.sql.adaptive.skewJoin.enabled": "false",
    }
    skewed_rows, skewed = eventlog.run(spark, QUERY, SKEWED)
    _join = skewed.stages.loc[skewed.stages.max_rows.idxmax()]
    assert _join.tasks == 200
    assert _join.max_rows > 500 * _join.median_rows
    mo.vstack([skewed.stages, mo.md("Final plan: " + ", ".join(f"`{j}`" for j in skewed.joins))])
    return SKEWED, skewed, skewed_rows


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **How to read it:** the stage with 200 tasks is the join. The median task reads about 40
    rows from the shuffle; one reads about 23,000, the hot partition. Its time is usually
    longer than the median's too, but at this size task times are a few milliseconds and vary
    from run to run, so the rows a task reads are the measure here. On real data the times
    follow the rows: the stage takes as long as its biggest task.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 · Fix A: broadcast

    The simplest fix when the other side is small: send the products to every task. The
    events are not shuffled for the join, so there is no hot partition.
    """)


@app.cell
def _(QUERY, SKEWED, eventlog, mo, skewed, spark):
    broadcast_rows, broadcast = eventlog.run(
        spark, QUERY, {**SKEWED, "spark.sql.autoBroadcastJoinThreshold": "10MB"}
    )
    assert any("BroadcastHashJoin" in j for j in broadcast.joins)
    assert broadcast.most_rows_in_one_task < skewed.most_rows_in_one_task / 100
    mo.vstack(
        [broadcast.stages, mo.md("Final plan: " + ", ".join(f"`{j}`" for j in broadcast.joins))]
    )
    return broadcast, broadcast_rows


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The only shuffle left is the aggregation's: partial counts per category, a few rows per
    task.

    ## 4 · Fix B: AQE skew join

    When neither side is small enough to broadcast, adaptive query execution can split a
    skewed partition after the shuffle, and give each piece its own copy of the matching rows
    from the other side. It decides from the size of each partition as the map tasks wrote
    it, **compressed**. A partition is skewed when it is both

    - over `skewJoin.skewedPartitionThresholdInBytes` (256 MB by default), and
    - over `skewJoin.skewedPartitionFactor` (5) times the median partition.

    A run of the same `product_id` with a mostly empty `quantity` compresses very well. The
    event log has the compressed bytes each task of the skewed run read:
    """)


@app.cell
def _(eventlog, skewed):
    heaviest = eventlog.heaviest_tasks(skewed, 4)
    median_bytes = eventlog.median_task_bytes(skewed)
    # The hot partition: 23,000 rows in a few kilobytes.
    assert heaviest.shuffle_rows[0] > 20_000
    assert heaviest.shuffle_bytes[0] < 10 * 1024
    heaviest.assign(times_median_bytes=(heaviest.shuffle_bytes / median_bytes).round(1))
    return heaviest, median_bytes


@app.cell(hide_code=True)
def _(heaviest, median_bytes, mo):
    mo.md(f"""
    The hot partition is **{heaviest.shuffle_bytes[0]:,} bytes**, against a median of
    **{median_bytes:,.0f}**: far under 256 MB, so with the defaults AQE does nothing. The run
    below lowers the threshold to 1 KB, and the size of the pieces AQE cuts
    (`advisoryPartitionSizeInBytes`) to the same:
    """)


@app.cell
def _(QUERY, SKEWED, eventlog, heaviest, median_bytes, mo, skewed, spark):
    AQE = {
        **SKEWED,
        "spark.sql.adaptive.skewJoin.enabled": "true",
        "spark.sql.adaptive.skewJoin.skewedPartitionThresholdInBytes": "1KB",
        "spark.sql.adaptive.advisoryPartitionSizeInBytes": "1KB",
    }
    skewjoin_rows, skewjoin = eventlog.run(spark, QUERY, AQE)
    assert any("skew=true" in j for j in skewjoin.joins)
    # The hot partition was split: the biggest task now is the second partition, untouched.
    assert skewjoin.most_rows_in_one_task < skewed.most_rows_in_one_task
    assert skewjoin.most_rows_in_one_task == heaviest.shuffle_rows[1]
    # It stayed whole because it is under 5 times the median in compressed bytes.
    assert heaviest.shuffle_bytes[1] < 5 * median_bytes < heaviest.shuffle_bytes[0]
    mo.vstack(
        [skewjoin.stages, mo.md("Final plan: " + ", ".join(f"`{j}`" for j in skewjoin.joins))]
    )
    return AQE, skewjoin, skewjoin_rows


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `SortMergeJoin(skew=true)` in the final plan: AQE split the hot partition, and the join
    stage has more than 200 tasks. The biggest task now reads the second partition, which has
    half as many rows but stayed whole: its compressed size is under five times the median.
    With the factor at 2, AQE splits that one too:
    """)


@app.cell
def _(AQE, QUERY, eventlog, skewjoin, spark):
    _rows, skewjoin_factor_2 = eventlog.run(
        spark, QUERY, {**AQE, "spark.sql.adaptive.skewJoin.skewedPartitionFactor": "2"}
    )
    assert skewjoin_factor_2.most_rows_in_one_task < skewjoin.most_rows_in_one_task
    skewjoin_factor_2.stages
    return (skewjoin_factor_2,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    AQE cuts a partition only between the blocks the map tasks wrote for it; it does not cut a
    block. Its limits are made for big data: on a real job the defaults are right, and the
    lesson is that they measure compressed bytes. A key whose rows look alike can be skewed in
    rows and still small in bytes.

    ## 5 · Fix C: salting

    Salting works on any engine and needs no AQE: give each event a "salt" from 0 to 15 and
    join on `(product_id, salt)`. The hot product's events now spread over up to 16
    partitions. The price: each product has to exist 16 times, once per salt.
    """)


@app.cell
def _(SKEWED, eventlog, mo, skewed, spark):
    SALT = 16
    SALTED = f"""
    WITH e AS (
        SELECT product_id, quantity,
               pmod(hash(event_id), {SALT}) AS salt    -- the same salt on every run
        FROM events),
    p AS (
        SELECT product_id, category_id, price_cents, salt
        FROM products CROSS JOIN (SELECT id AS salt FROM range({SALT})))
    SELECT p.category_id, count(*) AS events,
           sum(coalesce(e.quantity, 0) * p.price_cents) / 100 AS cart_value
    FROM e JOIN p ON p.product_id = e.product_id AND p.salt = e.salt
    GROUP BY p.category_id
    ORDER BY p.category_id
    """
    salted_rows, salted = eventlog.run(spark, SALTED, SKEWED)
    assert salted.most_rows_in_one_task < skewed.most_rows_in_one_task / 4
    mo.vstack([salted.stages, mo.md("Final plan: " + ", ".join(f"`{j}`" for j in salted.joins))])
    return SALT, SALTED, salted, salted_rows


@app.cell(hide_code=True)
def _(SALTED, mo):
    mo.md(f"""
    The query:

    ```sql
    {SALTED.strip()}
    ```

    The salt comes from `event_id`, so a run gives the same partitions every time; `rand()`
    would not.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6 · Fix D: ask whether the rows belong there

    Every fix so far spreads the bots' events more evenly. Before tuning, it is worth asking
    whether a report on the shop's categories should count them at all. Without the events
    that have no cookie, the answer is a different one, and a more honest one:
    """)


@app.cell
def _(QUERY, SKEWED, eventlog, mo, skewed, skewed_rows, spark):
    HUMANS = QUERY.replace(
        "FROM events e", "FROM (SELECT * FROM events WHERE cookie_id IS NOT NULL) e"
    )
    humans_rows, humans = eventlog.run(spark, HUMANS, SKEWED)
    assert humans_rows != skewed_rows
    assert sum(r.events for r in humans_rows) < sum(r.events for r in skewed_rows) * 2 / 3
    assert humans.most_rows_in_one_task < skewed.most_rows_in_one_task / 4
    humans.stages
    return humans, humans_rows


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The biggest task is now a quarter of the skewed one. What is left is ordinary popularity:
    some products sell better than others, people included. Skew from real demand stays, and
    the other fixes are there for it.

    ## 7 · Same answer, different work

    The skewed run and fixes A to C return the same rows. What changes is the biggest piece of
    work one task gets:
    """)


@app.cell
def _(
    SALT,
    broadcast,
    broadcast_rows,
    humans,
    mo,
    pd,
    salted,
    salted_rows,
    skewed,
    skewed_rows,
    skewjoin,
    skewjoin_factor_2,
    skewjoin_rows,
):
    assert skewed_rows == broadcast_rows == skewjoin_rows == salted_rows
    _runs = {
        "skewed": skewed,
        "A: broadcast": broadcast,
        "B: AQE skew join, 1 KB": skewjoin,
        "B: AQE skew join, factor 2": skewjoin_factor_2,
        f"C: salting, {SALT} salts": salted,
        "D: without the bots (another answer)": humans,
    }
    summary = pd.DataFrame(
        {
            name: {
                "tasks in the join stage": int(r.stages.loc[r.stages.max_rows.idxmax(), "tasks"]),
                "most shuffle rows in one task": r.most_rows_in_one_task,
            }
            for name, r in _runs.items()
        }
    ).T
    mo.vstack(
        [mo.md(f"Runs skewed, A, B and C return the same **{len(skewed_rows)} rows**."), summary]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Which fix when:

    - **Broadcast** if one side is small. It removes the shuffle of the big side altogether,
      and Spark does it by itself under the limit.
    - **AQE skew join** if both sides are big and the query runs on Spark: no change to the
      query. It judges by compressed bytes and cuts only between map outputs.
    - **Salting** when AQE cannot help: on another engine, in an aggregation rather than a
      join, or when the hot partition is small in bytes. It costs a copy of the other side per
      salt.
    - **Look at the hot key first.** Here it was bots, and leaving them out changed the
      answer, not only the speed.

    ## Exercises

    Solve each one in a new cell below. The answers, each checked by an `assert`, are in
    `notebooks/solutions/02_find_and_fix_skew.py`.

    1. **Salt size.** Run fix C with 4, 64 and 256 salts. What happens to the most rows one
       task reads, to the median task, and to the number of product rows the join has to
       handle? Why does each extra salt help less than the one before?
    2. **Skew in an aggregation.** Count the events per product with
       `GROUP BY product_id`, with the settings of the skewed run. The shuffle is by the same
       hot key. Is one task overloaded? Find the answer in the plan and in the event log.

    ## What next

    `make tasks` prints the stage table for the last query on the server. Run a query of your
    own from `make nb`, then look at its tasks.
    """)


if __name__ == "__main__":
    app.run()
