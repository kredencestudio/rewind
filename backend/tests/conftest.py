import psycopg
import pytest

from rewind.config import Settings
from rewind.db.connection import connect


@pytest.fixture
def conn():
    """A connection to an empty throwaway database, so tests never touch real footage records."""
    url = Settings().database_url
    try:
        admin = psycopg.connect(url, autocommit=True, connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("database not running: docker compose up -d --wait")
    with admin:
        admin.execute("DROP DATABASE IF EXISTS rewind_test")
        admin.execute("CREATE DATABASE rewind_test")
        test_conn = connect(psycopg.conninfo.make_conninfo(url, dbname="rewind_test"))
        yield test_conn
        test_conn.close()
        admin.execute("DROP DATABASE rewind_test")
