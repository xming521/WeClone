-- Whether the clone says that it is AI before its first message to each contact of a channel (ai_notice.py).

ALTER TABLE channels ADD COLUMN ai_notice INTEGER NOT NULL DEFAULT 1;
