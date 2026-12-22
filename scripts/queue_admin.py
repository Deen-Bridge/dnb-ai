#!/usr/bin/env python3
"""Operator CLI for the durable job queue (#867).

Inspect, list, replay, and quarantine jobs in the configured store without
starting workers. Uses the same configuration contract as the service
(``create_job_store``): in production ``REDIS_URL`` is mandatory, so this
tool talks to the live durable queue or refuses to run.

Payloads and results are redacted unless ``--show-payload`` is given.

Usage:
    python scripts/queue_admin.py inspect JOB_ID [--show-payload]
    python scripts/queue_admin.py list [--status dead] [--limit 50]
    python scripts/queue_admin.py replay JOB_ID [--keep-retry-count]
    python scripts/queue_admin.py quarantine JOB_ID --reason "..."

Exit codes: 0 success, 1 job not found / transition not applicable,
2 configuration or store error. See docs/queue-durability.md.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from typing import Any

# Allow running from the repo root without installing the package.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from queue_system import (  # noqa: E402
    JobQueue,
    JobStatus,
    QueueConfigurationError,
    create_job_store,
)


def _redacted(job_dict: dict[str, Any], show_payload: bool) -> dict[str, Any]:
    if show_payload:
        return job_dict
    return {**job_dict, "payload": "<redacted>", "result": "<redacted>" if job_dict.get("result") else None}


async def _run(args: argparse.Namespace) -> int:
    store = create_job_store()
    if not store.durable:
        print(
            "warning: configured store is in-memory; this process cannot see another process's jobs",
            file=sys.stderr,
        )
    queue = JobQueue(store=store)
    if args.command == "inspect":
        job = await queue.inspect_job(args.job_id)
        if job is None:
            print(f"job not found: {args.job_id}", file=sys.stderr)
            return 1
        print(json.dumps(_redacted(job, args.show_payload), indent=2, default=str))
        return 0
    if args.command == "list":
        jobs = await queue.list_jobs_by_status(JobStatus(args.status), limit=args.limit)
        for listed in jobs:
            print(
                json.dumps(
                    {
                        "id": listed.id,
                        "job_type": listed.job_type,
                        "status": listed.status.value,
                        "retry_count": listed.retry_count,
                        "created_at": listed.created_at,
                        "claimed_by": listed.claimed_by,
                        "claim_expires_at": listed.claim_expires_at,
                        "error": listed.error,
                    },
                    default=str,
                )
            )
        print(f"{len(jobs)} job(s) with status {args.status}", file=sys.stderr)
        return 0
    if args.command == "replay":
        replayed = await queue.replay_job(args.job_id, reset_retry_count=not args.keep_retry_count)
        print(f"replayed {args.job_id}" if replayed else f"not replayable: {args.job_id}", file=sys.stderr)
        return 0 if replayed else 1
    if args.command == "quarantine":
        quarantined = await queue.quarantine_job(args.job_id, reason=args.reason)
        print(
            f"quarantined {args.job_id}" if quarantined else f"not quarantinable: {args.job_id}",
            file=sys.stderr,
        )
        return 0 if quarantined else 1
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    inspect = sub.add_parser("inspect", help="Show one job (payload redacted by default)")
    inspect.add_argument("job_id")
    inspect.add_argument("--show-payload", action="store_true")

    listing = sub.add_parser("list", help="List jobs by status, oldest first")
    listing.add_argument("--status", default=JobStatus.DEAD.value, choices=[s.value for s in JobStatus])
    listing.add_argument("--limit", type=int, default=50)

    replay = sub.add_parser("replay", help="Move a dead/failed/quarantined job back to pending")
    replay.add_argument("job_id")
    replay.add_argument("--keep-retry-count", action="store_true")

    quarantine = sub.add_parser("quarantine", help="Hold a job so it is never claimed until replayed")
    quarantine.add_argument("job_id")
    quarantine.add_argument("--reason", default="")

    args = parser.parse_args(argv)
    try:
        return asyncio.run(_run(args))
    except QueueConfigurationError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # Store outage etc.; type only, messages can embed URLs.
        print(f"store error: {type(exc).__name__}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
