# Queue durability and failover contract

Long-running AI jobs (`queue_system.py`) must survive process restarts and
have a recoverable failure path. This document is the production contract
and the operator runbook for replay / dead-letter handling (#867).

## Production configuration (mandatory)

```bash
ENVIRONMENT=production
QUEUE_STORE=redis
REDIS_URL=redis://<host>:6379/0   # durable Redis, persistence enabled (AOF/RDB)
QUEUE_LEASE_SECONDS=300           # worker claim lease; see below
```

Rules enforced in code (`create_job_store`, `JobQueue.__init__`):

- In production the job queue **refuses to start** without `REDIS_URL`, and
  refuses `QUEUE_STORE=memory` outright. There is no silent in-memory
  fallback and no silent `redis://localhost` default in production.
- Outside production, unset configuration means Redis when `REDIS_URL` is
  set and an in-memory store otherwise, with a loud startup warning. The
  in-memory store is for development and tests only; jobs are lost on
  restart.
- Worker startup health-checks the store and fails closed if it is
  unreachable. A store outage *after* startup never degrades to in-memory:
  workers log the error type, back off, and keep retrying the durable
  store; submissions raise to the caller instead of being accepted into
  volatile memory.

Redis itself must be operated durably (AOF or RDB persistence, backups);
the queue cannot survive a Redis that loses its dataset.

## Claim / lease semantics

- A worker claims the highest-priority due job **atomically** (a single Lua
  script in Redis; a lock in the in-memory store). Two workers — in one
  process or across replicas — cannot claim the same job.
- The claim is a lease: `claimed_by` + `claim_expires_at`
  (`QUEUE_LEASE_SECONDS`, default 300). The worker renews the lease while
  the job runs, so long jobs are not recovered underneath a live worker.
  Set the lease comfortably above the store's worst-case latency, not above
  job duration — renewal handles duration.
- If a worker process is terminated, its lease expires and any surviving
  worker recovers the job back to `pending` (logged, counted in
  `total_recovered`). Delivery is therefore **at-least-once**: a job
  interrupted mid-execution runs again. **Handlers must be idempotent.**
- Completion/failure transitions are compare-and-swap on
  `status=running` + the claiming worker, so a stale worker whose lease
  was recovered cannot overwrite the new attempt's outcome, and duplicate
  failure reports cannot double-count or resurrect a job.

## Retries, dead letters, idempotency

- Failures retry with exponential backoff (`RetryConfig`) up to the
  handler's `max_retries`, then transition to `dead` **in the store** —
  the dead-letter queue survives restarts and is visible to every replica.
- Submissions may pass `idempotency_key`: a duplicate submission returns
  the original job instead of enqueueing a copy. Use a stable key per
  logical operation (e.g. `embedding:<document_id>:<version>`).
- Every transition is logged with the job id; `JobQueue.get_stats()`
  exposes per-process counters plus `store_durable`, `lease_seconds`,
  `store_errors`, and `last_store_error` (error type only — messages can
  embed connection URLs).

## Operator runbook

All operations go through the store, never process memory:

```bash
# What is dead-lettered right now?
python scripts/queue_admin.py list --status dead --limit 50

# Inspect one job (payload/result redacted unless --show-payload)
python scripts/queue_admin.py inspect <job_id>

# Hold a job so it is never claimed (e.g. poison payload) until replayed
python scripts/queue_admin.py quarantine <job_id> --reason "bad payload, see incident 123"

# Replay a dead/failed/quarantined job back to pending
python scripts/queue_admin.py replay <job_id>            # resets retry count
python scripts/queue_admin.py replay <job_id> --keep-retry-count
```

Safety properties:

- Replay and quarantine are single compare-and-swap transitions and
  idempotent: replaying a pending/running/completed job is a no-op
  (exit 1), re-quarantining is a no-op (exit 0). Two operators racing the
  same job cannot both move it.
- A **running** job cannot be quarantined or replayed; wait for it to
  finish or for its lease to expire and be recovered, then act.
- Before replaying, check the job's `error` and payload, fix the cause
  (deploy, config, downstream outage), and confirm the handler is
  idempotent for this job — replay is a deliberate duplicate delivery.
- Quarantine first when a job is actively harming downstream systems;
  replay from quarantine once fixed. Quarantined jobs are never claimed
  and never expire on their own.
- The CLI uses the same configuration contract as the service: in
  production it requires `REDIS_URL` and talks to the live queue, or
  refuses (exit 2). Payloads are redacted by default; treat
  `--show-payload` output as sensitive.

## Failure modes

| Scenario | Behavior |
| --- | --- |
| Worker process killed mid-job | Lease expires → job recovered to pending → re-executed (at-least-once) |
| Whole service restart | Pending/retrying/dead jobs persist in Redis; expired running claims recovered on startup |
| Duplicate submission (same idempotency key) | Original job returned, no second copy |
| Duplicate delivery after recovery | Stale worker's completion/failure transition is rejected; handler idempotency covers side effects |
| Redis unreachable at startup (production) | Startup fails closed; no in-memory degradation |
| Redis outage mid-run | Workers log + back off + retry; submissions raise; jobs already claimed recover after lease expiry once Redis returns |
| Handler keeps failing | Backoff retries, then durable `dead` state for operator replay/quarantine |
| No handler registered for a job type | Job dead-letters immediately (replayable after the handler ships) |

## Deployment / migration note

The Redis layout is `dnb:jobs:v2:*` (hash per job plus pending/status/
idempotency indexes, mutated by Lua scripts). Jobs written by the previous
layout (`dnb:jobs:<id>` JSON strings) are **not** picked up by v2 workers.
Drain or manually inspect the old keys before deploying, or accept that
pre-upgrade pending jobs need manual re-submission. Rollback is a plain
code revert, but jobs claimed under v2 leases will only be recovered by a
v2 worker — drain the queue before rolling back as well.

## Verification

Failure-injection tests live in `tests/test_queue_durability.py` and run
against fakeredis (real Lua execution) plus the in-memory store: restart
(new queue over the same store), duplicate delivery / atomic claim,
expired-lease recovery, store outage (failing client: startup fails
closed, workers back off without falling back), idempotent submission,
and operator replay/quarantine. They do not replace a staging test
against real Redis with persistence enabled.
