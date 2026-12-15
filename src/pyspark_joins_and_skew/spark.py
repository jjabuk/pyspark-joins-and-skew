"""The PySpark session: a Spark Connect client of the Spark 4 server in the stack."""

import logging
from collections.abc import Mapping

from pyspark.sql import SparkSession

# The client logs every failed query as a JSON record with the server's whole JVM stack trace,
# on top of the exception it raises. The exception is enough.
logging.getLogger("SQLQueryContextLogger").setLevel(logging.CRITICAL)


def session(env: Mapping[str, str]) -> SparkSession:
    return SparkSession.builder.remote(
        env.get("SPARK_REMOTE", "sc://localhost:15022")
    ).getOrCreate()
