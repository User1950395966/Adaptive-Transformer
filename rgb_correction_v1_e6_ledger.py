"""Enforce the E6 segment budget and reject uncertain or unretained updates."""
from rgb_correction_v1_e5_ledger import ExecutionStop, Ledger


class E6Ledger(Ledger):
    def admit(self, run, floor, current, end, authorized_cap, payload):
        if not (floor <= current <= end <= authorized_cap and end-floor == 500):
            raise ExecutionStop('invalid segment bounds')
        rows = self.db.execute('''SELECT a.id,a.step,a.batch,
            SUM(CASE WHEN e.kind IN ('completed','retained') THEN 1 ELSE 0 END),COUNT(e.kind)
            FROM attempts a LEFT JOIN events e ON e.attempt=a.id
            WHERE a.phase='E6' AND a.run=? GROUP BY a.id ORDER BY a.id''', (run,)).fetchall()
        if [r[1] for r in rows] != list(range(10501, current+1)) or any(r[3:] != (2,2) for r in rows):
            raise ExecutionStop(f'unreconciled or uncertain updates: {run}, {current}')
        if rows and (rows[-1][0] != payload['last_event_id'] or rows[-1][2] != payload['last_batch']['full_z_hash']):
            raise ExecutionStop(f'ledger/checkpoint mismatch: {run}')
        count = self.counts()
        if count['uncertain_optimizer_attempts'] or count['charged_updates']+end-current > 12*(authorized_cap-10500):
            raise ExecutionStop('uncertain recording or E6 budget exceeded')
        self.window = run, current, end, count['charged_updates'], 12*(authorized_cap-10500)

    def charge(self, run, step, source, batch):
        active, current, end, charged, cap = self.window
        if run != active or step != current+1 or step > end or charged >= cap:
            raise ExecutionStop('update outside authorized window')
        with self.db:
            key = self.db.execute('INSERT INTO attempts(phase,run,step,source,batch) VALUES(?,?,?,?,?)',
                                  ('E6',run,step,source,batch)).lastrowid
        self.window = run, step, end, charged+1, cap
        return key
