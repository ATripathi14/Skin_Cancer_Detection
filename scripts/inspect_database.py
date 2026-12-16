"""Print the tables, columns and row counts of the SQLite database (read-only).

Usage: python scripts/inspect_database.py [path/to/skin_cancer.db]
"""
import sqlite3
import sys
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "backend" / "skin_cancer.db"
path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PATH

if not path.exists():
    sys.exit(f"No database at {path}. Start the API once to create it.")

connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
tables = connection.execute(
    "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
).fetchall()

print("Database:", path)
for (table_name,) in tables:
    count = connection.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()[0]
    print(f"\n--- {table_name} ({count} rows) ---")
    for column in connection.execute(f'PRAGMA table_info("{table_name}")'):
        print(" ", column)

connection.close()
