import sqlite3
from contextlib import closing
import logging

logger = logging.getLogger(__name__)
DB_PATH = "chatlog.db"
DB_TIMEOUT = 5  # seconds

def _connect():
    # enable WAL and foreign keys; set timeout
    conn = sqlite3.connect(DB_PATH, timeout=DB_TIMEOUT, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    try:
        with closing(_connect()) as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS interactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    user_input TEXT NOT NULL,
                    bot_response TEXT NOT NULL,
                    ts DATETIME DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
    except Exception as e:
        logger.exception("Failed to initialize DB: %s", e)
        raise

def log_interaction(user_input: str, bot_response: str, session_id: str = "default"):
    try:
        with closing(_connect()) as conn, conn:
            conn.execute(
                "INSERT INTO interactions (session_id, user_input, bot_response) VALUES (?, ?, ?)",
                (session_id, user_input, bot_response),
            )
    except Exception as e:
        logger.exception("Failed to log interaction: %s", e)
        # re-raise if you prefer, but our app currently swallows DB errors at API layer
