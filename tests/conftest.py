import sqlite3

import pytest


@pytest.fixture
def singer_db(tmp_path):
    """A tiny database stored like Spider's: <root>/singer/singer.sqlite."""
    folder = tmp_path / "singer"
    folder.mkdir()
    path = folder / "singer.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE singer (id INTEGER PRIMARY KEY, name TEXT, country TEXT, age INTEGER)")
    con.executemany(
        "INSERT INTO singer VALUES (?, ?, ?, ?)",
        [(1, "Joe", "France", 52), (2, "Tim", "France", 32), (3, "Rose", "India", 41)],
    )
    con.commit()
    con.close()
    return str(path)
