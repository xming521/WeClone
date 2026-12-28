-- The interaction layer: when a run may start generating and when its first message is due, why a run waits for
-- the owner, and the indexes the message loop looks up what is due by.

ALTER TABLE reply_runs ADD COLUMN start_after TEXT;
ALTER TABLE reply_runs ADD COLUMN reply_at TEXT;
ALTER TABLE reply_runs ADD COLUMN review_reason TEXT CHECK (review_reason IN ('draft', 'leak', 'handoff'));
CREATE INDEX reply_runs_due_idx ON reply_runs (status, start_after);
CREATE INDEX messages_due_idx ON messages (status, due_at);
CREATE INDEX messages_run_idx ON messages (run_id);
