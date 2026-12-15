"""The shop's tables, as temporary views of the Spark session.

events       the shop's click events of the days in data/, one JSONL file per day
             (clickstream-gen); every product page view and add-to-cart names a `product_id`
products     the 300 products: category and price
orders       one row per order, with its total (used by the exercises)
order_items  one row per order line: product, quantity, unit price

The server reads the files itself, from /data in its container. Each is read with an
explicit schema, so the types do not depend on what the files happen to hold.
"""

from pyspark.sql import SparkSession

EVENTS_SCHEMA = (
    "event_id STRING, event_type STRING, event_ts TIMESTAMP, server_ts TIMESTAMP, "
    "cookie_id STRING, user_id BIGINT, country STRING, device STRING, user_agent STRING, "
    "page_type STRING, page_url STRING, product_id BIGINT, quantity BIGINT"
)
PRODUCTS_SCHEMA = "product_id BIGINT, category_id BIGINT, price_cents BIGINT"
ORDERS_SCHEMA = (
    "order_id BIGINT, user_id BIGINT, cookie_id STRING, total_cents BIGINT, created_at TIMESTAMP"
)
ORDER_ITEMS_SCHEMA = (
    "order_id BIGINT, line_no BIGINT, product_id BIGINT, quantity BIGINT, unit_price_cents BIGINT"
)
DATA = "/data"  # as the server sees it


def register(spark: SparkSession, root: str = DATA) -> None:
    """Create the views of the tables above (they last as long as the session)."""
    spark.read.schema(EVENTS_SCHEMA).json(
        f"{root}/clickstream/*/events.jsonl"
    ).createOrReplaceTempView("events")
    spark.read.schema(PRODUCTS_SCHEMA).json(f"{root}/shop/products.jsonl").createOrReplaceTempView(
        "products"
    )
    for name, schema in [("orders", ORDERS_SCHEMA), ("order_items", ORDER_ITEMS_SCHEMA)]:
        spark.read.schema(schema).json(f"{root}/shop/{name}/*/*.jsonl").createOrReplaceTempView(
            name
        )


# Per category: product events, and the value of the items put in carts. Every event with a
# product needs its product's category and price: a join on product_id. `{hint}` takes a join
# hint, such as /*+ MERGE(p) */, or nothing.
PER_CATEGORY_SQL = """
SELECT {hint} p.category_id, count(*) AS events,
       sum(coalesce(e.quantity, 0) * p.price_cents) / 100 AS cart_value
FROM events e JOIN products p ON p.product_id = e.product_id
GROUP BY p.category_id
ORDER BY p.category_id
"""
