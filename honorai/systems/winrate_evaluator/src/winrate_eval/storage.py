"""Bounded local SQLite history and restart-safe latest-match checkpoints."""
import json,sqlite3,threading
from pathlib import Path

class HistoryStore:
    def __init__(self,path,maximum_rows=20000,history_interval_ms=500,maximum_matches=64):
        if not 100<=maximum_rows<=1000000 or not 0<=history_interval_ms<=60000 or not 1<=maximum_matches<=1024:raise ValueError('Invalid history budget')
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        self.connection=sqlite3.connect(path,check_same_thread=False,timeout=3)
        self.lock=threading.RLock();self.maximum_rows=maximum_rows;self.interval=history_interval_ms;self.maximum_matches=maximum_matches
        with self.connection:
            self.connection.execute('PRAGMA journal_mode=WAL')
            self.connection.execute('PRAGMA cache_size=-1024')
            self.connection.execute('PRAGMA journal_size_limit=4194304')
            self.connection.execute('CREATE TABLE IF NOT EXISTS latest(match_id TEXT PRIMARY KEY,at_ms INTEGER,report TEXT)')
            self.connection.execute('CREATE TABLE IF NOT EXISTS history(id INTEGER PRIMARY KEY,match_id TEXT,sequence INTEGER,at_ms INTEGER,report TEXT,snapshot TEXT,UNIQUE(match_id,sequence))')
            if 'snapshot' not in {row[1] for row in self.connection.execute('PRAGMA table_info(history)')}:
                self.connection.execute('ALTER TABLE history ADD COLUMN snapshot TEXT')
            self.connection.execute('CREATE INDEX IF NOT EXISTS history_match ON history(match_id,id)')
        self.history_count=self.connection.execute('SELECT COUNT(*) FROM history').fetchone()[0]
    def append(self,report,*,snapshot=None):
        raw=json.dumps(report,separators=(',',':'),ensure_ascii=False,allow_nan=False);match=report['match_id'];at=report['evaluated_at_ms']
        original=json.dumps(snapshot,separators=(',',':'),ensure_ascii=False,allow_nan=False) if snapshot is not None else None
        with self.lock:
            count=self.history_count
            with self.connection:
                row=self.connection.execute('SELECT at_ms,report FROM history WHERE match_id=? ORDER BY id DESC LIMIT 1',(match,)).fetchone()
                previous=json.loads(row[1]) if row else None
                if row is None or at-row[0]>=self.interval or previous['status']!=report['status'] or report['phase']=='ended':
                    cursor=self.connection.execute('INSERT OR IGNORE INTO history(match_id,sequence,at_ms,report,snapshot) VALUES(?,?,?,?,?)',(match,report['sequence'],at,raw,original))
                    count+=cursor.rowcount
                self.connection.execute('INSERT INTO latest VALUES(?,?,?) ON CONFLICT(match_id) DO UPDATE SET at_ms=excluded.at_ms,report=excluded.report',(match,at,raw))
                self.connection.execute('DELETE FROM latest WHERE match_id IN (SELECT match_id FROM latest ORDER BY at_ms DESC,match_id LIMIT -1 OFFSET ?)',(self.maximum_matches,))
                excess=max(0,count-self.maximum_rows)
                if excess:
                    self.connection.execute('DELETE FROM history WHERE id IN (SELECT id FROM history ORDER BY id LIMIT ?)',(excess,));count-=excess
            self.history_count=count
    def latest(self,match):
        with self.lock:row=self.connection.execute('SELECT report FROM latest WHERE match_id=?',(match,)).fetchone()
        return json.loads(row[0]) if row else None
    def matches(self):
        with self.lock:rows=self.connection.execute('SELECT match_id,at_ms FROM latest ORDER BY at_ms DESC,match_id').fetchall()
        return [dict(match_id=m,updated_at_ms=t) for m,t in rows]
    def history(self,match,limit=100):
        if type(limit) is not int or not 1<=limit<=1000:raise ValueError('History limit must be 1..1000')
        with self.lock:rows=self.connection.execute('SELECT report FROM history WHERE match_id=? ORDER BY id DESC LIMIT ?',(match,limit)).fetchall()
        return [json.loads(row[0]) for row in reversed(rows)]
    def replay_entries(self,match,limit=100):
        if type(limit) is not int or not 1<=limit<=1000:raise ValueError('Replay limit must be 1..1000')
        with self.lock:rows=self.connection.execute('SELECT snapshot,at_ms FROM history WHERE match_id=? AND snapshot IS NOT NULL ORDER BY id DESC LIMIT ?',(match,limit)).fetchall()
        return [dict(schema='winrate.replay-entry.v1',snapshot=json.loads(raw),evaluated_at_ms=at) for raw,at in reversed(rows)]
    def close(self):
        with self.lock:self.connection.close()

