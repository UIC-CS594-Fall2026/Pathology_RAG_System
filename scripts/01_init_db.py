#!/usr/bin/env python3
"""
Step 5 -- create the database schema.

    python scripts/01_init_db.py            # safe: refuses if data present
    python scripts/01_init_db.py --force    # reset tables even if populated
    python scripts/01_init_db.py --status   # inspect only, change nothing

Applies sql/schema.sql to the `pathrag` database. The schema file resets
the project tables, so this script refuses to run when any of them
already holds rows unless --force is given. That guard exists because
re-running it after a long embedding job would otherwise silently discard
hours of work.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pathrag import db  # noqa: E402


def print_status(conn) -> dict[str, int]:
    present = db.existing_tables(conn)
    print(f"  pgvector        : {db.pgvector_version(conn)}")
    print(f"  tables present  : {', '.join(present) if present else '(none)'}")

    counts: dict[str, int] = {}
    if len(present) == len(db.ALL_TABLES):
        counts = db.table_counts(conn)
        print("  row counts      :")
        for table, n in counts.items():
            print(f"      {table:<18} {n:>9,}")
    return counts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true",
                    help="reset tables even if they contain rows")
    ap.add_argument("--status", action="store_true",
                    help="report current state and exit without changing anything")
    args = ap.parse_args()

    print(f"\nDSN: {db.dsn()}")

    try:
        conn = db.connect()
    except Exception as e:
        print(f"\nERROR: cannot connect -- {type(e).__name__}: {e}")
        print("Is Postgres running?  brew services start postgresql@19")
        return 1

    with conn:
        print("\nBefore:")
        counts = print_status(conn)

        if args.status:
            print()
            return 0

        populated = {t: n for t, n in counts.items() if n > 0}
        if populated and not args.force:
            print("\nREFUSING to apply schema: these tables already hold data:")
            for t, n in populated.items():
                print(f"      {t:<18} {n:>9,} rows")
            print("\nApplying the schema would delete them. Re-run with --force "
                  "if that is what you want.")
            return 2

        if db.SCHEMA_PATH.exists() is False:
            print(f"\nERROR: schema file not found at {db.SCHEMA_PATH}")
            return 1

        print(f"\nApplying {db.SCHEMA_PATH.relative_to(db.PROJECT_ROOT)} ...")
        db.apply_schema(conn)
        print("  done.")

        print("\nAfter:")
        print_status(conn)
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
