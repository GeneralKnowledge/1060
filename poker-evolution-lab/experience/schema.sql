-- M3 experience store. Purposes and seed ranges: experience/seeds.py.
CREATE TABLE IF NOT EXISTS runs (
  run_id INTEGER PRIMARY KEY,
  created TEXT NOT NULL,
  purpose TEXT NOT NULL CHECK (purpose IN ('dev', 'confirm', 'heldout', 'monitor', 'train')),
  manifest_json TEXT NOT NULL            -- git sha, code hash, requirements hash, config, agent fingerprints
);
CREATE TABLE IF NOT EXISTS agents (
  agent_key TEXT PRIMARY KEY,            -- spec + '@' + artifact hash (checkpoint/blueprint) + probe fingerprint
  spec TEXT NOT NULL,                    -- e.g. "mathematical", "neural:training/checkpoints/bc.npz"
  artifact TEXT NOT NULL,                -- sha of the checkpoint file / served blueprint identity, '-' for code-only agents
  fingerprint TEXT NOT NULL,             -- behaviour hash from a fixed probe match
  provenance TEXT NOT NULL CHECK (provenance IN
    ('e1a', 'imitation', 'ppo', 'mccfr', 'champion', 'population', 'fixture', 'heldout', 'outcome', 'historical', 'solver', 'external'))
);
CREATE TABLE IF NOT EXISTS jobs (
  job_id INTEGER PRIMARY KEY,
  run_id INTEGER NOT NULL REFERENCES runs(run_id),
  lineup_json TEXT NOT NULL,
  record_json TEXT NOT NULL,             -- seats (lineup indices) whose decisions are recorded, teacher K
  seed INTEGER NOT NULL,
  deck_start INTEGER NOT NULL,
  deck_stop INTEGER NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'running', 'done', 'failed')),
  lease_until REAL,
  attempts INTEGER NOT NULL DEFAULT 0,
  result_hash TEXT,                      -- hash of the job's hands + decisions: equal on any replay
  UNIQUE (run_id, lineup_json, record_json, seed, deck_start)
);
CREATE TABLE IF NOT EXISTS hands (
  job_id INTEGER NOT NULL REFERENCES jobs(job_id),
  deck INTEGER NOT NULL,
  rotation INTEGER NOT NULL,
  payoffs_json TEXT NOT NULL,            -- by lineup index (not seat)
  adjusted_json TEXT NOT NULL,
  digest TEXT NOT NULL,                  -- hash of the full action history + payoffs
  PRIMARY KEY (job_id, deck, rotation)
);
CREATE TABLE IF NOT EXISTS shards (
  shard_id INTEGER PRIMARY KEY,
  job_id INTEGER NOT NULL REFERENCES jobs(job_id),
  lineup_index INTEGER NOT NULL,         -- which agent of the lineup made these decisions
  agent_key TEXT NOT NULL REFERENCES agents(agent_key),
  target_kind TEXT NOT NULL CHECK (target_kind IN ('sampled_action', 'action_distribution')),
  path TEXT NOT NULL,
  n_rows INTEGER NOT NULL,
  sha256 TEXT NOT NULL
);
