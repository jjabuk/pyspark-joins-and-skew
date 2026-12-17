# pyspark-joins-and-skew

Joins two weeks of a web shop's click events with its products in PySpark on Spark 4,
reads how Spark ran each join from its plans and its event log, and fixes the skew that bots
put into the join. The client is plain Python (`pyspark-client`, no JVM) and talks to a
Spark 4.1 server over Spark Connect; there is no Spark UI. DuckDB reads Spark's event log
as tables. The event files come from
[clickstream-gen](https://github.com/jjabuk/clickstream-gen).

Read the notebooks without running anything, run and exported to HTML by `make export`:
[broadcast or sort-merge](https://jjabuk.github.io/pyspark-joins-and-skew/01_broadcast_or_sort_merge.html),
[finding and fixing a skewed join](https://jjabuk.github.io/pyspark-joins-and-skew/02_find_and_fix_skew.html).

```bash
make up            # Spark 4.1's Spark Connect server in Docker, writing an event log
make data          # 2026-01-25..2026-02-07 as daily JSONL files and the products, into data/
make nb            # the notebooks: every step, each claim an assert
make tasks         # what each stage of the last query on the server did, from the event log
```

## The notebooks

1. **`01_broadcast_or_sort_merge.py`** runs one join, the events with the products per
   category, in each way Spark can run it. Spark estimates the products at 16 KB and
   broadcasts them by itself (`BroadcastHashJoin`, the events are not shuffled); over a
   lowered limit it shuffles and sorts both sides (`SortMergeJoin`); hints pick
   `MERGE`, `SHUFFLE_HASH` or `BROADCAST` in the query. Every plan returns the same rows.
   The event log shows the work: a sort-merge join shuffles all 94,000 events that name a
   product, and AQE merges the 200 partitions into one because the shuffle is small.
2. **`02_find_and_fix_skew.py`** finds the hot key, a product with a quarter of the product
   events, nearly all from bots, and sees its partition in the event log: one task reads
   23,000 rows while the median reads 40. Then four fixes, each measured in the log:
   broadcast (no shuffle of the events); AQE's skew join, which judges a partition by its
   compressed size, where 23,000 rows of nearly one product take about 4 KB; salting (16
   salts, the biggest task ten times smaller); and leaving the bots out, which changes the
   answer and removes most of the skew. The skewed run and the first three fixes return the
   same rows.

Each notebook ends with exercises; `notebooks/solutions/` has the answers, each checked by
an `assert`: where the broadcast limit is and how Spark estimates a side by hand, a hint
that broadcasts the big side, the grain trap of summing an order's total over its lines, the
number of salts, and why an aggregation by the hot key is not skewed.

## Choices worth knowing

- **Spark, not Sail.** Join strategies, hints, AQE and its skew join are Spark's: the plans
  and settings here are Catalyst's.
  [pyspark-to-garage](https://github.com/jjabuk/pyspark-to-garage) runs the same client on
  Sail and on Spark side by side.
- **The event log instead of the Spark UI.** The server writes one JSON line per finished
  task to `data/spark-events/`, uncompressed and not rolled, so DuckDB can read it while
  Spark runs (`src/pyspark_joins_and_skew/eventlog.py`). The rows a task read from a shuffle
  are the measure of skew here: on this little data, task times are a few milliseconds and
  vary from run to run.
- **Settings switched off to see the skew.** On 125,000 rows Spark's defaults hide it: the
  products are broadcast, and AQE merges the shuffle partitions into one. Notebook 02 turns
  both off and lowers AQE's skew limits from 256 MB to 1 KB, and says so each time. Every
  run starts from Spark's defaults and puts them back after (`eventlog.run`).
- **An explicit schema.** The events, products, orders and order lines are read with fixed
  types, so the answers do not depend on what the files happen to hold.
- **Spark 4.1.4**, the same server and client version as in pyspark-to-garage.

## Running it locally

- **Port.** Spark Connect is on 15022, on localhost only (it has no authentication). The
  stack runs next to the other repositories of the course.
- **Image.** `apache/spark:4.1.4` as it is, no build step.
- **Memory.** Spark's driver gets 2 GB (`SPARK_DRIVER_MEMORY` in `.env`). With several of
  the course's stacks up at once, Docker may run out of memory and restart the server
  (the client then reports `SESSION_CHANGED`); stop the stacks you are not using.
- **The server reads the files itself:** `data/` is mounted into its container at `/data`,
  so paths in the PySpark code are the server's.

`make down` stops the server and keeps the event logs; `make clean` deletes the data and
the logs.

## Layout

```
src/pyspark_joins_and_skew/
                       spark (the session), data (the two views, the query), plans (join
                       strategy and size estimates from EXPLAIN), eventlog (the event log as
                       DuckDB tables; run a query and report its tasks), CLI
notebooks/             marimo notebooks, plain .py files; solutions/ answers the exercises
docs/                  the notebooks run and exported to HTML (make export), served by GitHub Pages
tests/                 unit tests; tests/integration needs the running server and the files
```

`tests/integration/test_joins.py` checks that every join strategy gives the same answer,
that the event log shows the hot partition and broadcast removes it, and that a run leaves
Spark's settings at their defaults.
