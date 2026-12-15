"""Command line: what the tasks of the last query on the Spark server did.

python -m pyspark_joins_and_skew tasks
"""

import argparse

from pyspark_joins_and_skew import eventlog


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="pyspark-joins-and-skew")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("tasks", help="stages and final joins of the last query, from the event log")
    parser.parse_args(argv)

    r = eventlog.report(wait_s=0)
    print(f"query (SQL execution {r.execution_id}), one row per stage:")
    print(r.stages.to_string(index=False))
    print("\nfinal plan, joins and shuffle reads:")
    print("\n".join(f"  {line}" for line in r.joins) or "  (none)")


if __name__ == "__main__":
    main()
