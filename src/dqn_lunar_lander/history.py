"""One byte per action. The experiment snapshot supplies the environment."""

import sqlite3
from contextlib import closing


class History:
    def __init__(self, run):
        self.path = run / "logs" / "flights.sqlite3"
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS flights (
                    id INTEGER PRIMARY KEY, source TEXT, episode INTEGER,
                    side TEXT, seed INTEGER, reward REAL, status TEXT, actions BLOB
                );
                CREATE UNIQUE INDEX IF NOT EXISTS training_episode
                ON flights(episode) WHERE source='training';
                CREATE INDEX IF NOT EXISTS ranking ON flights(reward DESC);
            """)

    def save(self, source, episode, context, reward, decision, actions):
        status = (
            "success"
            if decision.target_success
            else "miss"
            if decision.safe_landing
            else "crash"
            if decision.crash
            else "failure"
        )
        row = (
            source,
            episode,
            context.target_side.value,
            int(context.reset_seed),
            float(reward),
            status,
            bytes(actions),
        )
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                """INSERT OR REPLACE INTO flights
                (source,episode,side,seed,reward,status,actions) VALUES (?,?,?,?,?,?,?)""",
                row,
            )

    def ranked(self):
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            return [
                dict(row)
                for row in db.execute("""
                SELECT id, source, episode, side, reward, status, length(actions) AS steps
                FROM flights ORDER BY reward DESC, id DESC
            """)
            ]

    def get(self, key):
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            return db.execute("SELECT * FROM flights WHERE id=?", (key,)).fetchone()
