import sqlite3, json
from pathlib import Path
import pandas as pd

class Store:
    def __init__(self):
        self.path=Path(__file__).parent/'biodiscover.db'
        with self.connect() as c:
            c.execute('''CREATE TABLE IF NOT EXISTS observations (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, modality TEXT, status TEXT, novelty REAL, priority REAL, explanation TEXT, embedding TEXT, location TEXT, source TEXT, review TEXT DEFAULT 'Pending Review', timestamp TEXT DEFAULT CURRENT_TIMESTAMP)''')
    def connect(self): return sqlite3.connect(self.path,timeout=20)
    def save(self,r,demo=False):
        with self.connect() as c:
            c.execute('INSERT INTO observations(name,modality,status,novelty,priority,explanation,embedding,location,source) VALUES(?,?,?,?,?,?,?,?,?)',(r['name'],r['modality'],r['status'],r['novelty'],r['priority'],r['explanation'],json.dumps(r['embedding']),r.get('location','Demo station' if demo else 'Unknown'),'DEMO' if demo else 'UPLOAD'))
    def all(self):
        with self.connect() as c: return pd.read_sql_query('SELECT * FROM observations ORDER BY id DESC',c)
    def clear_demo(self):
        with self.connect() as c: c.execute("DELETE FROM observations WHERE source='DEMO'")
    def review(self,oid,status):
        with self.connect() as c: c.execute('UPDATE observations SET review=? WHERE id=?',(status,int(oid)))
