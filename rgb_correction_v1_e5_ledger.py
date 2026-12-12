"""Durable attempt accounting and immutable observation checkpoints for E5."""
import contextlib
import fcntl
import json
import os
import sqlite3
import tempfile
from pathlib import Path


class ExecutionStop(RuntimeError):
    pass


@contextlib.contextmanager
def run_lock(root):
    with (root / 'run.lock').open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write(path, writer, *, immutable=False, binary=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode='wb' if binary else 'w', delete=False) as f:
        temp = Path(f.name)
        try:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
            if immutable:
                os.link(temp, path)
            else:
                os.replace(temp, path)
            sync_dir(path.parent)
        finally:
            temp.unlink(missing_ok=True)


def durable_json(path, value, *, immutable=False):
    atomic_write(path, lambda f: json.dump(value, f, indent=2, allow_nan=False), immutable=immutable)


class Ledger:
    def __init__(self, path, spec, rules):
        self.spec = spec
        self.rules = rules
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.executescript('''
          CREATE TABLE IF NOT EXISTS attempts (
            id INTEGER PRIMARY KEY AUTOINCREMENT, phase TEXT NOT NULL, run TEXT NOT NULL,
            step INTEGER NOT NULL, source TEXT NOT NULL, batch TEXT NOT NULL,
            created TEXT DEFAULT CURRENT_TIMESTAMP);
          CREATE INDEX IF NOT EXISTS attempts_run ON attempts(phase, run);
          CREATE TABLE IF NOT EXISTS events (
            sequence INTEGER PRIMARY KEY AUTOINCREMENT, attempt INTEGER NOT NULL REFERENCES attempts(id),
            kind TEXT NOT NULL, detail TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(attempt, kind));
        ''')
        self.db.execute('PRAGMA foreign_keys=ON')
        sync_dir(Path(path).parent)

    def counts(self, phase=None, run=None):
        query = 'SELECT COUNT(*),COUNT(e.attempt) FROM attempts a LEFT JOIN events e ON e.attempt=a.id AND e.kind=\'completed\''
        if phase is not None:
            query += ' WHERE a.phase=?'
            if run is not None:
                query += ' AND a.run=?'
        args = () if phase is None else (phase,) if run is None else (phase, run)
        charged, completed = self.db.execute(query, args).fetchone()
        return dict(charged_updates=charged, completed_optimizer_updates=completed,
                    uncertain_optimizer_attempts=charged-completed)

    def reserve(self, phase, run, current, end, source, batch, base):
        run_charged = self.counts(phase, run)['charged_updates']
        phase_charged = self.counts(phase)['charged_updates']
        total = self.counts()['charged_updates']
        stage = self.spec['stages'][phase]
        cap = stage['actual_charged_cap_per_seed' if phase == 'E5_A' else 'actual_charged_cap_per_run']
        remaining = end-current
        if (run_charged + remaining > cap or phase_charged + remaining > stage['actual_charged_cap_total']
                or total + remaining > self.spec['budget_accounting']['new_A_plus_B_max_charged']
                or not self.rules.can_reserve_update(phase, run_charged, phase_charged, total, current, base, self.spec)):
            raise ExecutionStop(f'execution_budget_exhausted: {phase}/{run}, step {current}, target {end}')
        with self.db:
            return self.db.execute('INSERT INTO attempts(phase,run,step,source,batch) VALUES (?,?,?,?,?)',
                                   (phase, run, current+1, source, batch)).lastrowid

    def event(self, event_id, kind, detail=None):
        with self.db:
            self.db.execute('INSERT INTO events(attempt,kind,detail) VALUES (?,?,?)',
                            (event_id, kind, None if detail is None else json.dumps(detail, allow_nan=False)))

    def get(self, event_id):
        return self.db.execute('SELECT * FROM attempts WHERE id=?', (event_id,)).fetchone()

    def events(self, event_id):
        return {r['kind']: r['detail'] for r in self.db.execute('SELECT kind,detail FROM events WHERE attempt=?', (event_id,))}

    def reconcile(self, phase, run, payload):
        last = payload.get('last_event_id')
        if last is not None:
            step = payload['step']
            row = self.get(last)
            if (row is None or (row['phase'], row['run'], row['step'], row['batch']) !=
                    (phase, run, step, payload['last_batch']['full_z_hash'])):
                raise ExecutionStop('unreconciled_ledger: checkpoint attempt identity mismatch')
            events = self.events(last)
            if 'discarded' in events or payload.get('audit_failure'):
                raise ExecutionStop(payload.get('audit_failure') or 'unreconciled_ledger: discarded checkpoint')
            if 'completed' not in events:
                self.event(last, 'completed', {'recovered_from_checkpoint': True})
            if 'retained' not in events:
                self.event(last, 'retained', payload['last_batch'])
        tail = self.db.execute('SELECT id,step FROM attempts WHERE phase=? AND run=? AND id>? ORDER BY id',
                               (phase, run, last or 0)).fetchall()
        for row in tail:
            events = self.events(row['id'])
            if 'retained' in events or row['step'] != payload['step']+1:
                raise ExecutionStop('unreconciled_ledger: committed update missing or invalid tail')
            if 'discarded' not in events:
                self.event(row['id'], 'discarded', {'checkpoint_missing': True, 'confirmed_call': 'completed' in events})

    def logs(self, phase, run):
        return [json.loads(r[0]) for r in self.db.execute('''
            SELECT e.detail FROM attempts a JOIN events e ON a.id=e.attempt
            WHERE a.phase=? AND a.run=? AND e.kind='retained' ORDER BY a.step
        ''', (phase, run))]
