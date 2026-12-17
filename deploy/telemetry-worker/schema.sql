-- The telemetry Worker's tables (`wrangler d1 execute finesub-telemetry --remote --file schema.sql`).
-- `seq` is the export cursor; `record_id` UNIQUE is what makes a resent batch harmless. No other index:
-- D1 counts every index entry an insert or a delete touches as a row written.
CREATE TABLE IF NOT EXISTS records (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  record_id TEXT NOT NULL UNIQUE,
  install_id TEXT NOT NULL,
  received_at TEXT NOT NULL,
  schema_version INTEGER NOT NULL,
  entry TEXT,
  body TEXT NOT NULL
);
-- The bytes of the stored bodies (the Worker's storage guard): SQLite does not shrink its file on DELETE.
CREATE TABLE IF NOT EXISTS stats (id INTEGER PRIMARY KEY CHECK (id = 1), live_bytes INTEGER NOT NULL);
INSERT OR IGNORE INTO stats (id, live_bytes) VALUES (1, 0);
