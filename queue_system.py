"""Queue System for Heavy Operations (#215, durability contract #867)

A robust queue system for managing heavy computational operations, batch processing,
and long-running tasks with priority-based management, progress monitoring, and
configurable retry mechanisms.

Durability contract (see docs/queue-durability.md):
- Production (``ENVIRONMENT=production``) requires a durable store: Redis via
  ``REDIS_URL``. Selecting the in-memory store in production fails closed at
  startup instead of silently losing jobs on restart.
- Workers claim jobs atomically under a lease (``QUEUE_LEASE_SECONDS``). A
  claim that expires — e.g. the worker process was terminated — is recovered
  back to pending by any surviving worker, so delivery is at-least-once and
  handlers must be idempotent.
- Submissions may carry an idempotency key; a duplicate submission returns
  the original job instead of enqueueing a second copy.
- Retries use exponential backoff; after the retry budget a job lands in the
  dead-letter state in the store (not process memory), where operators can
  inspect, replay, or quarantine it.

Architecture:
- JobQueue: Main queue management
- Job: Individual job representation
- Worker: Job execution
- JobStore: Persistence layer (Redis in production, in-memory for dev/tests)
"""

import asyncio
import copy
import json
import logging
import os
import socket
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_LEASE_SECONDS = 300.0


class QueueConfigurationError(RuntimeError):
    """Raised when the queue store configuration is unsafe or invalid."""


def _is_production(env: Mapping[str, str] | None = None) -> bool:
    values = os.environ if env is None else env
    return values.get("ENVIRONMENT", "").strip().lower() in {"production", "prod"}


class JobStatus(str, Enum):
    """Status of a job in the queue."""

    PENDING = "pending"
    SCHEDULED = "scheduled"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    RETRYING = "retrying"
    DEAD = "dead"  # In dead letter queue
    CANCELLED = "cancelled"
    QUARANTINED = "quarantined"  # Operator-held; never claimed until replayed


class JobPriority(int, Enum):
    """Priority levels for jobs."""

    LOW = 0
    NORMAL = 50
    HIGH = 100
    CRITICAL = 200


@dataclass
class JobResult:
    """Result of a job execution."""

    success: bool
    data: Any | None = None
    error: str | None = None
    duration_ms: float = 0


@dataclass
class JobProgress:
    """Progress information for a running job."""

    job_id: str
    percent: float = 0
    current_step: str = ""
    total_steps: int = 0
    current_step_num: int = 0
    estimated_remaining_ms: float | None = None


@dataclass
class ResourceConstraints:
    """Resource constraints for a job type."""

    max_memory_mb: int = 512
    max_cpu_percent: float = 100
    max_concurrent: int = 10
    timeout_seconds: int = 300


@dataclass
class RetryConfig:
    """Retry configuration with exponential backoff."""

    max_retries: int = 3
    initial_delay_seconds: float = 1.0
    max_delay_seconds: float = 300.0
    exponential_base: float = 2.0
    jitter: bool = True

    def get_delay(self, attempt: int) -> float:
        """Calculate delay for a given retry attempt."""
        delay = self.initial_delay_seconds * (self.exponential_base**attempt)
        delay = min(delay, self.max_delay_seconds)
        if self.jitter:
            import random

            delay *= 0.5 + random.random()
        return delay


@dataclass
class Job:
    """Represents a job in the queue."""

    id: str
    job_type: str
    payload: dict[str, Any]
    priority: JobPriority = JobPriority.NORMAL
    status: JobStatus = JobStatus.PENDING
    created_at: float = field(default_factory=time.time)
    scheduled_at: float | None = None
    started_at: float | None = None
    completed_at: float | None = None
    retry_count: int = 0
    max_retries: int = 3
    error: str | None = None
    result: Any | None = None
    progress: float = 0
    progress_message: str = ""
    parent_job_id: str | None = None
    depends_on: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    idempotency_key: str | None = None
    claimed_by: str | None = None
    claim_expires_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "job_type": self.job_type,
            "payload": self.payload,
            "priority": self.priority.value,
            "status": self.status.value,
            "created_at": self.created_at,
            "scheduled_at": self.scheduled_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "retry_count": self.retry_count,
            "max_retries": self.max_retries,
            "error": self.error,
            "result": self.result,
            "progress": self.progress,
            "progress_message": self.progress_message,
            "parent_job_id": self.parent_job_id,
            "depends_on": self.depends_on,
            "metadata": self.metadata,
            "idempotency_key": self.idempotency_key,
            "claimed_by": self.claimed_by,
            "claim_expires_at": self.claim_expires_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Job":
        # Tolerate JSON round-trips through stores that encode empty
        # containers ambiguously (e.g. Lua cjson): payload/metadata are
        # dicts, depends_on is a list.
        payload = data.get("payload") or {}
        if not isinstance(payload, dict):
            payload = {}
        metadata = data.get("metadata") or {}
        if not isinstance(metadata, dict):
            metadata = {}
        depends_on = data.get("depends_on") or []
        if isinstance(depends_on, dict):
            depends_on = list(depends_on.values())
        return cls(
            id=data["id"],
            job_type=data["job_type"],
            payload=payload,
            priority=JobPriority(data.get("priority", JobPriority.NORMAL.value)),
            status=JobStatus(data.get("status", JobStatus.PENDING.value)),
            created_at=data.get("created_at", time.time()),
            scheduled_at=data.get("scheduled_at"),
            started_at=data.get("started_at"),
            completed_at=data.get("completed_at"),
            retry_count=data.get("retry_count", 0),
            max_retries=data.get("max_retries", 3),
            error=data.get("error"),
            result=data.get("result"),
            progress=data.get("progress", 0),
            progress_message=data.get("progress_message", ""),
            parent_job_id=data.get("parent_job_id"),
            depends_on=list(depends_on),
            metadata=metadata,
            idempotency_key=data.get("idempotency_key"),
            claimed_by=data.get("claimed_by"),
            claim_expires_at=data.get("claim_expires_at"),
        )


class JobHandler(ABC):
    """Abstract base class for job handlers.

    Delivery is at-least-once: a job whose worker dies mid-execution is
    recovered and executed again. Handlers must therefore be idempotent.
    """

    @property
    @abstractmethod
    def job_type(self) -> str:
        """The job type this handler processes."""
        pass

    @property
    def constraints(self) -> ResourceConstraints:
        """Resource constraints for this job type."""
        return ResourceConstraints()

    @property
    def retry_config(self) -> RetryConfig:
        """Retry configuration for this job type."""
        return RetryConfig()

    @abstractmethod
    async def execute(
        self,
        job: Job,
        progress_callback: Callable[[float, str], Any] | None = None,
    ) -> JobResult:
        """Execute the job and return result."""
        pass


def _apply_updates(job: Job, updates: Mapping[str, Any]) -> None:
    for key, value in updates.items():
        if not hasattr(job, key):
            raise ValueError(f"Unknown job field: {key}")
        if key == "status" and isinstance(value, str):
            value = JobStatus(value)
        elif key == "priority" and isinstance(value, int) and not isinstance(value, JobPriority):
            value = JobPriority(value)
        setattr(job, key, copy.deepcopy(value))


def _claim_expired(job: Job, now: float, lease_seconds: float) -> bool:
    if job.status != JobStatus.RUNNING:
        return False
    if job.claim_expires_at is not None:
        return job.claim_expires_at <= now
    # Legacy running jobs recorded no lease; recover them once they have
    # been running longer than a full lease.
    return job.started_at is not None and job.started_at + lease_seconds <= now


class JobStore(ABC):
    """Abstract base class for job persistence.

    ``durable`` states whether jobs survive a process restart. Production
    refuses non-durable stores. The claim/transition/recovery defaults here
    are correct for a single process; stores shared between processes must
    override them with atomic implementations (as RedisJobStore does).
    """

    durable: bool = False

    @abstractmethod
    async def save_job(self, job: Job) -> None:
        """Save a job to storage."""
        pass

    @abstractmethod
    async def get_job(self, job_id: str) -> Job | None:
        """Get a job by ID."""
        pass

    @abstractmethod
    async def get_pending_jobs(self, limit: int = 100) -> list[Job]:
        """Get pending jobs ordered by priority."""
        pass

    @abstractmethod
    async def get_jobs_by_status(self, status: JobStatus, limit: int = 100) -> list[Job]:
        """Get jobs by status."""
        pass

    @abstractmethod
    async def delete_job(self, job_id: str) -> bool:
        """Delete a job."""
        pass

    async def health_check(self) -> bool:
        """Return True when the store is reachable."""
        return True

    async def find_by_idempotency_key(self, idempotency_key: str) -> Job | None:
        for status in JobStatus:
            for job in await self.get_jobs_by_status(status, limit=1000):
                if job.idempotency_key == idempotency_key:
                    return job
        return None

    async def create_job(self, job: Job) -> tuple[Job, bool]:
        """Insert ``job`` unless its idempotency key already exists.

        Returns ``(job, created)``; on a duplicate key the existing job is
        returned with ``created=False``.
        """
        if job.idempotency_key:
            existing = await self.find_by_idempotency_key(job.idempotency_key)
            if existing is not None:
                return existing, False
        await self.save_job(job)
        return job, True

    async def transition_job(
        self,
        job_id: str,
        expected_statuses: set[JobStatus],
        updates: Mapping[str, Any],
        expected_claimed_by: str | None = None,
    ) -> Job | None:
        """Apply ``updates`` only if the job is in an expected state.

        This compare-and-swap is what makes retries, dead-letter
        transitions, replay, and quarantine idempotent under duplicate
        delivery: exactly one caller wins, the rest observe ``None``.
        """
        job = await self.get_job(job_id)
        if job is None or job.status not in expected_statuses:
            return None
        if expected_claimed_by is not None and job.claimed_by != expected_claimed_by:
            return None
        _apply_updates(job, updates)
        await self.save_job(job)
        return job

    async def claim_next(
        self,
        worker_id: str,
        lease_seconds: float,
        now: float | None = None,
    ) -> Job | None:
        """Atomically claim the next claimable job under a lease."""
        now = time.time() if now is None else now
        for candidate in await self.get_pending_jobs(limit=100):
            claimed = await self.transition_job(
                candidate.id,
                {JobStatus.PENDING, JobStatus.RETRYING},
                {
                    "status": JobStatus.RUNNING,
                    "claimed_by": worker_id,
                    "claim_expires_at": now + lease_seconds,
                    "started_at": now,
                },
            )
            if claimed is not None:
                return claimed
        return None

    async def renew_claim(
        self,
        job_id: str,
        worker_id: str,
        lease_seconds: float,
        now: float | None = None,
    ) -> bool:
        now = time.time() if now is None else now
        renewed = await self.transition_job(
            job_id,
            {JobStatus.RUNNING},
            {"claim_expires_at": now + lease_seconds},
            expected_claimed_by=worker_id,
        )
        return renewed is not None

    async def recover_expired_claims(
        self,
        lease_seconds: float,
        now: float | None = None,
    ) -> list[str]:
        """Return jobs whose worker lease expired to pending."""
        now = time.time() if now is None else now
        recovered: list[str] = []
        for job in await self.get_jobs_by_status(JobStatus.RUNNING, limit=1000):
            if not _claim_expired(job, now, lease_seconds):
                continue
            moved = await self.transition_job(
                job.id,
                {JobStatus.RUNNING},
                {
                    "status": JobStatus.PENDING,
                    "claimed_by": None,
                    "claim_expires_at": None,
                    "scheduled_at": now,
                },
                expected_claimed_by=job.claimed_by,
            )
            if moved is not None:
                recovered.append(job.id)
        return recovered


class InMemoryJobStore(JobStore):
    """In-memory job store for development/testing. Lost on restart."""

    durable = False

    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._idempotency: dict[str, str] = {}
        self._lock = asyncio.Lock()

    def _index_locked(self, job: Job) -> None:
        old = self._jobs.get(job.id)
        if old is not None and old.idempotency_key and old.idempotency_key != job.idempotency_key:
            if self._idempotency.get(old.idempotency_key) == job.id:
                del self._idempotency[old.idempotency_key]
        self._jobs[job.id] = copy.deepcopy(job)
        if job.idempotency_key:
            self._idempotency[job.idempotency_key] = job.id

    def _claimable_locked(self, now: float) -> list[Job]:
        pending = [
            j
            for j in self._jobs.values()
            if j.status in (JobStatus.PENDING, JobStatus.RETRYING)
            and (j.scheduled_at is None or j.scheduled_at <= now)
            and all(
                self._jobs.get(dep) is not None and self._jobs[dep].status == JobStatus.COMPLETED
                for dep in j.depends_on
            )
        ]
        pending.sort(key=lambda j: (-j.priority.value, j.created_at))
        return pending

    async def save_job(self, job: Job) -> None:
        async with self._lock:
            self._index_locked(job)

    async def create_job(self, job: Job) -> tuple[Job, bool]:
        async with self._lock:
            if job.idempotency_key:
                existing_id = self._idempotency.get(job.idempotency_key)
                if existing_id is not None and existing_id in self._jobs:
                    return copy.deepcopy(self._jobs[existing_id]), False
            self._index_locked(job)
            return copy.deepcopy(job), True

    async def get_job(self, job_id: str) -> Job | None:
        async with self._lock:
            job = self._jobs.get(job_id)
            return copy.deepcopy(job) if job is not None else None

    async def find_by_idempotency_key(self, idempotency_key: str) -> Job | None:
        async with self._lock:
            job_id = self._idempotency.get(idempotency_key)
            job = self._jobs.get(job_id) if job_id else None
            return copy.deepcopy(job) if job is not None else None

    async def get_pending_jobs(self, limit: int = 100) -> list[Job]:
        async with self._lock:
            return [copy.deepcopy(j) for j in self._claimable_locked(time.time())[:limit]]

    async def get_jobs_by_status(self, status: JobStatus, limit: int = 100) -> list[Job]:
        async with self._lock:
            jobs = [j for j in self._jobs.values() if j.status == status]
            jobs.sort(key=lambda j: j.created_at)
            return [copy.deepcopy(j) for j in jobs[:limit]]

    async def delete_job(self, job_id: str) -> bool:
        async with self._lock:
            job = self._jobs.pop(job_id, None)
            if job is None:
                return False
            if job.idempotency_key and self._idempotency.get(job.idempotency_key) == job_id:
                del self._idempotency[job.idempotency_key]
            return True

    async def transition_job(
        self,
        job_id: str,
        expected_statuses: set[JobStatus],
        updates: Mapping[str, Any],
        expected_claimed_by: str | None = None,
    ) -> Job | None:
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status not in expected_statuses:
                return None
            if expected_claimed_by is not None and job.claimed_by != expected_claimed_by:
                return None
            updated = copy.deepcopy(job)
            _apply_updates(updated, updates)
            self._index_locked(updated)
            return copy.deepcopy(updated)

    async def claim_next(
        self,
        worker_id: str,
        lease_seconds: float,
        now: float | None = None,
    ) -> Job | None:
        now = time.time() if now is None else now
        async with self._lock:
            claimable = self._claimable_locked(now)
            if not claimable:
                return None
            job = claimable[0]
            job.status = JobStatus.RUNNING
            job.claimed_by = worker_id
            job.claim_expires_at = now + lease_seconds
            job.started_at = now
            return copy.deepcopy(job)

    async def recover_expired_claims(
        self,
        lease_seconds: float,
        now: float | None = None,
    ) -> list[str]:
        now = time.time() if now is None else now
        async with self._lock:
            recovered = []
            for job in self._jobs.values():
                if _claim_expired(job, now, lease_seconds):
                    job.status = JobStatus.PENDING
                    job.claimed_by = None
                    job.claim_expires_at = None
                    job.scheduled_at = now
                    recovered.append(job.id)
            return recovered


# Redis layout (v2): each job is a hash at ``dnb:jobs:v2:<id>`` whose fields
# are the Job fields, each JSON-encoded separately, so Lua scripts only ever
# touch scalar fields and never re-encode payloads. Indexes: a ``pending``
# sorted set (priority, then creation time), one ``status:<status>`` set per
# status, and ``idempotency:<key>`` -> job id. All multi-key mutations run
# as single Lua scripts, which Redis executes atomically.
_REDIS_INDEX_LUA = """
local function reindex(prefix, job_id, old_status, old_idem)
  local key = prefix .. job_id
  local status = cjson.decode(redis.call('HGET', key, 'status'))
  if old_status and old_status ~= status then
    redis.call('SREM', prefix .. 'status:' .. old_status, job_id)
  end
  redis.call('SADD', prefix .. 'status:' .. status, job_id)
  if status == 'pending' or status == 'retrying' then
    local priority = cjson.decode(redis.call('HGET', key, 'priority'))
    local created = cjson.decode(redis.call('HGET', key, 'created_at'))
    redis.call('ZADD', prefix .. 'pending', -priority * 1e10 + created, job_id)
  else
    redis.call('ZREM', prefix .. 'pending', job_id)
  end
  local idem_raw = redis.call('HGET', key, 'idempotency_key')
  local idem = nil
  if idem_raw and idem_raw ~= 'null' then idem = cjson.decode(idem_raw) end
  if old_idem and old_idem ~= idem then
    if redis.call('GET', prefix .. 'idempotency:' .. old_idem) == job_id then
      redis.call('DEL', prefix .. 'idempotency:' .. old_idem)
    end
  end
  if idem then
    redis.call('SET', prefix .. 'idempotency:' .. idem, job_id)
  end
end
local function old_index_values(prefix, job_id)
  local key = prefix .. job_id
  local status_raw = redis.call('HGET', key, 'status')
  local idem_raw = redis.call('HGET', key, 'idempotency_key')
  local status = nil
  local idem = nil
  if status_raw then status = cjson.decode(status_raw) end
  if idem_raw and idem_raw ~= 'null' then idem = cjson.decode(idem_raw) end
  return status, idem
end
"""

_REDIS_SAVE_SCRIPT = (
    _REDIS_INDEX_LUA
    + """
-- ARGV: job_id, field_count, field, json_value, ...
local prefix = KEYS[1]
local job_id = ARGV[1]
local old_status, old_idem = old_index_values(prefix, job_id)
redis.call('DEL', prefix .. job_id)
local n = tonumber(ARGV[2])
for i = 1, n do
  redis.call('HSET', prefix .. job_id, ARGV[2 + i * 2 - 1], ARGV[2 + i * 2])
end
reindex(prefix, job_id, old_status, old_idem)
return 1
"""
)

_REDIS_CREATE_SCRIPT = (
    _REDIS_INDEX_LUA
    + """
-- ARGV: job_id, idempotency_key ('' for none), field_count, field, json_value, ...
local prefix = KEYS[1]
local job_id = ARGV[1]
local idem = ARGV[2]
if idem ~= '' then
  local existing = redis.call('GET', prefix .. 'idempotency:' .. idem)
  if existing and redis.call('EXISTS', prefix .. existing) == 1 then
    return {existing, 0}
  end
end
local n = tonumber(ARGV[3])
for i = 1, n do
  redis.call('HSET', prefix .. job_id, ARGV[3 + i * 2 - 1], ARGV[3 + i * 2])
end
reindex(prefix, job_id, nil, nil)
return {job_id, 1}
"""
)

_REDIS_CLAIM_SCRIPT = (
    _REDIS_INDEX_LUA
    + """
-- ARGV: now, worker_id_json, lease_seconds, scan_limit
local prefix = KEYS[1]
local now = tonumber(ARGV[1])
local lease = tonumber(ARGV[3])
local ids = redis.call('ZRANGE', prefix .. 'pending', 0, tonumber(ARGV[4]) - 1)
for _, job_id in ipairs(ids) do
  local key = prefix .. job_id
  local status_raw = redis.call('HGET', key, 'status')
  if not status_raw then
    redis.call('ZREM', prefix .. 'pending', job_id)
  else
    local status = cjson.decode(status_raw)
    if status ~= 'pending' and status ~= 'retrying' then
      redis.call('ZREM', prefix .. 'pending', job_id)
    else
      local scheduled_raw = redis.call('HGET', key, 'scheduled_at')
      local due = true
      if scheduled_raw and scheduled_raw ~= 'null' then
        due = cjson.decode(scheduled_raw) <= now
      end
      if due then
        local deps = cjson.decode(redis.call('HGET', key, 'depends_on') or '[]')
        local ready = true
        for _, dep in ipairs(deps) do
          if redis.call('HGET', prefix .. dep, 'status') ~= '"completed"' then
            ready = false
            break
          end
        end
        if ready then
          redis.call('HSET', key, 'status', '"running"')
          redis.call('HSET', key, 'claimed_by', ARGV[2])
          redis.call('HSET', key, 'claim_expires_at', tostring(now + lease))
          redis.call('HSET', key, 'started_at', tostring(now))
          reindex(prefix, job_id, status, nil)
          return job_id
        end
      end
    end
  end
end
return false
"""
)

_REDIS_TRANSITION_SCRIPT = (
    _REDIS_INDEX_LUA
    + """
-- ARGV: job_id, expected_statuses_json, expected_claimed_by_json ('' for any),
--       update_count, field, json_value, ...
local prefix = KEYS[1]
local job_id = ARGV[1]
local key = prefix .. job_id
local status_raw = redis.call('HGET', key, 'status')
if not status_raw then return false end
local status = cjson.decode(status_raw)
local expected = cjson.decode(ARGV[2])
local allowed = false
for _, candidate in ipairs(expected) do
  if candidate == status then allowed = true end
end
if not allowed then return false end
if ARGV[3] ~= '' then
  if redis.call('HGET', key, 'claimed_by') ~= ARGV[3] then return false end
end
local old_status, old_idem = old_index_values(prefix, job_id)
local n = tonumber(ARGV[4])
for i = 1, n do
  redis.call('HSET', key, ARGV[4 + i * 2 - 1], ARGV[4 + i * 2])
end
reindex(prefix, job_id, old_status, old_idem)
return 1
"""
)

_REDIS_RECOVER_SCRIPT = (
    _REDIS_INDEX_LUA
    + """
-- ARGV: now, lease_seconds
local prefix = KEYS[1]
local now = tonumber(ARGV[1])
local lease = tonumber(ARGV[2])
local recovered = {}
local ids = redis.call('SMEMBERS', prefix .. 'status:running')
for _, job_id in ipairs(ids) do
  local key = prefix .. job_id
  if redis.call('HGET', key, 'status') ~= '"running"' then
    redis.call('SREM', prefix .. 'status:running', job_id)
  else
    local expiry_raw = redis.call('HGET', key, 'claim_expires_at')
    local expired = false
    if expiry_raw and expiry_raw ~= 'null' then
      expired = cjson.decode(expiry_raw) <= now
    else
      local started_raw = redis.call('HGET', key, 'started_at')
      if started_raw and started_raw ~= 'null' then
        expired = cjson.decode(started_raw) + lease <= now
      end
    end
    if expired then
      redis.call('HSET', key, 'status', '"pending"')
      redis.call('HSET', key, 'claimed_by', 'null')
      redis.call('HSET', key, 'claim_expires_at', 'null')
      redis.call('HSET', key, 'scheduled_at', tostring(now))
      reindex(prefix, job_id, 'running', nil)
      table.insert(recovered, job_id)
    end
  end
end
return recovered
"""
)

_REDIS_DELETE_SCRIPT = """
-- ARGV: job_id
local prefix = KEYS[1]
local job_id = ARGV[1]
local key = prefix .. job_id
local status_raw = redis.call('HGET', key, 'status')
if not status_raw then return 0 end
local status = cjson.decode(status_raw)
local idem_raw = redis.call('HGET', key, 'idempotency_key')
if idem_raw and idem_raw ~= 'null' then
  local idem = cjson.decode(idem_raw)
  if redis.call('GET', prefix .. 'idempotency:' .. idem) == job_id then
    redis.call('DEL', prefix .. 'idempotency:' .. idem)
  end
end
redis.call('SREM', prefix .. 'status:' .. status, job_id)
redis.call('ZREM', prefix .. 'pending', job_id)
redis.call('DEL', key)
return 1
"""


class RedisJobStore(JobStore):
    """Redis-backed durable job store. Mandatory in production."""

    durable = True

    def __init__(self, redis_url: str | None = None, client: Any | None = None) -> None:
        self._redis_url = redis_url or os.getenv("REDIS_URL", "redis://localhost:6379")
        self._redis: Any = client
        self._prefix = "dnb:jobs:v2:"

    async def _get_redis(self) -> Any:
        if self._redis is None:
            try:
                import redis.asyncio as aioredis
            except ImportError as err:
                raise RuntimeError("redis package not installed") from err
            # from_url returns a client; it is not a coroutine.
            self._redis = aioredis.from_url(self._redis_url, decode_responses=True)
        return self._redis

    async def health_check(self) -> bool:
        redis = await self._get_redis()
        return bool(await redis.ping())

    @staticmethod
    def _field_args(data: Mapping[str, Any]) -> list[Any]:
        args: list[Any] = [len(data)]
        for key, value in data.items():
            args.extend([key, json.dumps(value)])
        return args

    async def _load(self, redis: Any, job_id: str) -> Job | None:
        raw = await redis.hgetall(f"{self._prefix}{job_id}")
        if not raw:
            return None
        return Job.from_dict({key: json.loads(value) for key, value in raw.items()})

    async def save_job(self, job: Job) -> None:
        redis = await self._get_redis()
        await redis.eval(_REDIS_SAVE_SCRIPT, 1, self._prefix, job.id, *self._field_args(job.to_dict()))

    async def create_job(self, job: Job) -> tuple[Job, bool]:
        redis = await self._get_redis()
        result = await redis.eval(
            _REDIS_CREATE_SCRIPT,
            1,
            self._prefix,
            job.id,
            job.idempotency_key or "",
            *self._field_args(job.to_dict()),
        )
        existing_id, created = result[0], bool(result[1])
        stored = await self._load(redis, existing_id)
        if stored is None:  # Deleted between create and load; report the job we tried to create.
            return job, created
        return stored, created

    async def get_job(self, job_id: str) -> Job | None:
        redis = await self._get_redis()
        return await self._load(redis, job_id)

    async def find_by_idempotency_key(self, idempotency_key: str) -> Job | None:
        redis = await self._get_redis()
        job_id = await redis.get(f"{self._prefix}idempotency:{idempotency_key}")
        if not job_id:
            return None
        job = await self._load(redis, job_id)
        return job if job is not None and job.idempotency_key == idempotency_key else None

    async def get_pending_jobs(self, limit: int = 100) -> list[Job]:
        redis = await self._get_redis()
        now = time.time()
        job_ids = await redis.zrange(f"{self._prefix}pending", 0, 999)
        jobs: list[Job] = []
        for job_id in job_ids:
            job = await self._load(redis, job_id)
            if job is None or job.status not in (JobStatus.PENDING, JobStatus.RETRYING):
                await redis.zrem(f"{self._prefix}pending", job_id)
                continue
            if job.scheduled_at is not None and job.scheduled_at > now:
                continue
            deps_ready = True
            for dep in job.depends_on:
                dep_job = await self._load(redis, dep)
                if dep_job is None or dep_job.status != JobStatus.COMPLETED:
                    deps_ready = False
                    break
            if deps_ready:
                jobs.append(job)
        jobs.sort(key=lambda j: (-j.priority.value, j.created_at))
        return jobs[:limit]

    async def get_jobs_by_status(self, status: JobStatus, limit: int = 100) -> list[Job]:
        redis = await self._get_redis()
        job_ids = await redis.smembers(f"{self._prefix}status:{status.value}")
        jobs: list[Job] = []
        for job_id in job_ids:
            job = await self._load(redis, job_id)
            if job is None or job.status != status:
                await redis.srem(f"{self._prefix}status:{status.value}", job_id)
                continue
            jobs.append(job)
        jobs.sort(key=lambda j: j.created_at)
        return jobs[:limit]

    async def delete_job(self, job_id: str) -> bool:
        redis = await self._get_redis()
        return bool(await redis.eval(_REDIS_DELETE_SCRIPT, 1, self._prefix, job_id))

    async def transition_job(
        self,
        job_id: str,
        expected_statuses: set[JobStatus],
        updates: Mapping[str, Any],
        expected_claimed_by: str | None = None,
    ) -> Job | None:
        unknown = set(updates) - set(Job.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown job field(s): {sorted(unknown)}")
        redis = await self._get_redis()
        encoded = {key: (value.value if isinstance(value, Enum) else value) for key, value in updates.items()}
        result = await redis.eval(
            _REDIS_TRANSITION_SCRIPT,
            1,
            self._prefix,
            job_id,
            json.dumps(sorted(status.value for status in expected_statuses)),
            json.dumps(expected_claimed_by) if expected_claimed_by is not None else "",
            *self._field_args(encoded),
        )
        if not result:
            return None
        return await self._load(redis, job_id)

    async def claim_next(
        self,
        worker_id: str,
        lease_seconds: float,
        now: float | None = None,
    ) -> Job | None:
        redis = await self._get_redis()
        now = time.time() if now is None else now
        job_id = await redis.eval(
            _REDIS_CLAIM_SCRIPT,
            1,
            self._prefix,
            now,
            json.dumps(worker_id),
            lease_seconds,
            500,
        )
        if not job_id:
            return None
        return await self._load(redis, job_id)

    async def recover_expired_claims(
        self,
        lease_seconds: float,
        now: float | None = None,
    ) -> list[str]:
        redis = await self._get_redis()
        now = time.time() if now is None else now
        recovered = await redis.eval(_REDIS_RECOVER_SCRIPT, 1, self._prefix, now, lease_seconds)
        return list(recovered or [])


class JobQueue:
    """Main job queue manager.

    Workers claim jobs atomically under a lease and renew the lease while a
    job runs. If a worker dies, the lease expires and another worker
    recovers the job to pending: delivery is at-least-once, so handlers
    must be idempotent. Store outages never fall back to in-memory state;
    workers log, back off, and keep retrying the durable store.
    """

    def __init__(
        self,
        store: JobStore | None = None,
        max_workers: int = 4,
        lease_seconds: float | None = None,
        poll_interval_seconds: float = 0.1,
    ) -> None:
        self._store = store or InMemoryJobStore()
        if _is_production() and not self._store.durable:
            raise QueueConfigurationError(
                "ENVIRONMENT=production requires a durable job store (Redis via REDIS_URL); "
                "refusing to run the job queue on a non-durable store that loses jobs on restart."
            )
        if lease_seconds is None:
            raw_lease = os.getenv("QUEUE_LEASE_SECONDS", "").strip()
            try:
                lease_seconds = float(raw_lease) if raw_lease else DEFAULT_LEASE_SECONDS
            except ValueError as err:
                raise QueueConfigurationError("QUEUE_LEASE_SECONDS must be a number.") from err
        if lease_seconds <= 0:
            raise QueueConfigurationError("QUEUE_LEASE_SECONDS must be positive.")
        self._lease_seconds = lease_seconds
        self._poll_interval = poll_interval_seconds
        self._handlers: dict[str, JobHandler] = {}
        self._max_workers = max_workers
        self._workers: list[asyncio.Task] = []
        self._running = False
        self._instance_id = uuid.uuid4().hex[:8]
        self._progress_callbacks: dict[str, Callable[[JobProgress], None]] = {}
        # Per-process counters; durable truth lives in the store.
        self._stats = {
            "total_processed": 0,
            "total_failed": 0,
            "total_retried": 0,
            "total_recovered": 0,
            "store_errors": 0,
        }
        self._last_store_error: str | None = None

    @property
    def store(self) -> JobStore:
        return self._store

    def register_handler(self, handler: JobHandler) -> None:
        """Register a job handler."""
        self._handlers[handler.job_type] = handler
        logger.info("Registered handler for job type: %s", handler.job_type)

    def _note_store_error(self, operation: str, exc: Exception) -> None:
        self._stats["store_errors"] += 1
        # Type only: store error messages can embed connection URLs.
        self._last_store_error = type(exc).__name__
        logger.error("Job store %s failed (%s); no in-memory fallback", operation, type(exc).__name__)

    async def submit(
        self,
        job_type: str,
        payload: dict[str, Any],
        priority: JobPriority = JobPriority.NORMAL,
        scheduled_at: datetime | None = None,
        depends_on: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> Job:
        """Submit a new job to the queue.

        With ``idempotency_key``, a duplicate submission returns the
        original job instead of enqueueing a second copy.
        """
        if job_type not in self._handlers:
            raise ValueError(f"No handler registered for job type: {job_type}")
        if idempotency_key is not None:
            idempotency_key = idempotency_key.strip()
            if not idempotency_key or len(idempotency_key) > 200:
                raise ValueError("idempotency_key must be 1-200 characters")

        job = Job(
            id=str(uuid.uuid4()),
            job_type=job_type,
            payload=payload,
            priority=priority,
            scheduled_at=scheduled_at.timestamp() if scheduled_at else None,
            depends_on=depends_on or [],
            metadata=metadata or {},
            max_retries=self._handlers[job_type].retry_config.max_retries,
            idempotency_key=idempotency_key,
        )
        try:
            stored, created = await self._store.create_job(job)
        except Exception as exc:
            self._note_store_error("submit", exc)
            raise
        if created:
            logger.info("Job submitted: %s (type=%s, priority=%s)", stored.id, job_type, priority.name)
        else:
            logger.info(
                "Duplicate submission suppressed by idempotency key; returning job %s (type=%s)",
                stored.id,
                stored.job_type,
            )
        return stored

    async def submit_batch(
        self,
        jobs: list[dict[str, Any]],
        parent_job_id: str | None = None,
    ) -> list[Job]:
        """Submit multiple jobs as a batch."""
        created_jobs = []
        for job_spec in jobs:
            job = await self.submit(
                job_type=job_spec["job_type"],
                payload=job_spec["payload"],
                priority=job_spec.get("priority", JobPriority.NORMAL),
                depends_on=job_spec.get("depends_on"),
                metadata={"parent_job_id": parent_job_id, **job_spec.get("metadata", {})},
                idempotency_key=job_spec.get("idempotency_key"),
            )
            created_jobs.append(job)
        return created_jobs

    async def get_job(self, job_id: str) -> Job | None:
        """Get a job by ID."""
        return await self._store.get_job(job_id)

    async def inspect_job(self, job_id: str) -> dict[str, Any] | None:
        """Operator view of one job, including claim/lease state."""
        job = await self._store.get_job(job_id)
        return job.to_dict() if job is not None else None

    async def list_jobs_by_status(self, status: JobStatus, limit: int = 100) -> list[Job]:
        """Operator listing of jobs in one status, oldest first."""
        return await self._store.get_jobs_by_status(status, limit=limit)

    async def cancel_job(self, job_id: str) -> bool:
        """Cancel a job that has not started. Idempotent: a second call
        (or a job already running/finished) returns False."""
        cancelled = await self._store.transition_job(
            job_id,
            {JobStatus.PENDING, JobStatus.SCHEDULED, JobStatus.RETRYING},
            {
                "status": JobStatus.CANCELLED,
                "completed_at": time.time(),
                "claimed_by": None,
                "claim_expires_at": None,
            },
        )
        return cancelled is not None

    async def get_progress(self, job_id: str) -> JobProgress | None:
        """Get progress for a running job."""
        job = await self._store.get_job(job_id)
        if job:
            return JobProgress(
                job_id=job.id,
                percent=job.progress,
                current_step=job.progress_message,
            )
        return None

    def on_progress(self, job_id: str, callback: Callable[[JobProgress], None]) -> None:
        """Register a progress callback for a job."""
        self._progress_callbacks[job_id] = callback

    async def _update_progress(self, job: Job, worker_id: str, percent: float, message: str) -> None:
        updated = await self._store.transition_job(
            job.id,
            {JobStatus.RUNNING},
            {"progress": percent, "progress_message": message},
            expected_claimed_by=worker_id,
        )
        if updated is None:
            logger.warning("Progress update for job %s ignored: claim no longer held", job.id)
            return
        job.progress = percent
        job.progress_message = message
        if job.id in self._progress_callbacks:
            progress = JobProgress(
                job_id=job.id,
                percent=percent,
                current_step=message,
            )
            self._progress_callbacks[job.id](progress)

    async def _renew_lease_loop(self, job_id: str, worker_id: str) -> None:
        interval = max(0.01, self._lease_seconds / 3)
        while True:
            await asyncio.sleep(interval)
            try:
                renewed = await self._store.renew_claim(job_id, worker_id, self._lease_seconds)
            except Exception as exc:  # Store outage: keep trying until the lease lapses.
                self._note_store_error("lease renewal", exc)
                continue
            if not renewed:
                logger.warning("Lease for job %s lost; another worker may recover it", job_id)
                return

    async def _execute_job(self, job: Job, worker_id: str) -> None:
        """Execute a job this worker has already claimed."""
        handler = self._handlers.get(job.job_type)
        if not handler:
            moved = await self._store.transition_job(
                job.id,
                {JobStatus.RUNNING},
                {
                    "status": JobStatus.DEAD,
                    "error": f"No handler for job type: {job.job_type}",
                    "completed_at": time.time(),
                    "claimed_by": None,
                    "claim_expires_at": None,
                },
                expected_claimed_by=worker_id,
            )
            if moved is not None:
                self._stats["total_failed"] += 1
                logger.error("Job %s dead-lettered: no handler for type %s", job.id, job.job_type)
            return

        renew_task = asyncio.create_task(self._renew_lease_loop(job.id, worker_id))
        try:

            async def progress_cb(percent: float, message: str) -> None:
                await self._update_progress(job, worker_id, percent, message)

            timeout = handler.constraints.timeout_seconds
            result = await asyncio.wait_for(
                handler.execute(job, progress_cb),
                timeout=timeout,
            )
            if not result.success:
                raise Exception(result.error or "Job failed")
        except TimeoutError:
            await self._handle_failure(
                job, handler, worker_id, f"Job timed out after {handler.constraints.timeout_seconds}s"
            )
        except asyncio.CancelledError:
            # Worker is being terminated; leave the claim to expire so
            # another worker recovers the job instead of losing it.
            logger.warning("Worker %s cancelled during job %s; claim will expire for recovery", worker_id, job.id)
            raise
        except Exception as e:
            await self._handle_failure(job, handler, worker_id, str(e))
        else:
            completed = await self._store.transition_job(
                job.id,
                {JobStatus.RUNNING},
                {
                    "status": JobStatus.COMPLETED,
                    "result": result.data,
                    "progress": 100,
                    "completed_at": time.time(),
                    "claimed_by": None,
                    "claim_expires_at": None,
                },
                expected_claimed_by=worker_id,
            )
            if completed is not None:
                self._stats["total_processed"] += 1
            else:
                logger.warning(
                    "Completion of job %s ignored: claim was recovered by another worker (duplicate delivery)",
                    job.id,
                )
        finally:
            renew_task.cancel()
            await asyncio.gather(renew_task, return_exceptions=True)
            self._progress_callbacks.pop(job.id, None)

    async def _handle_failure(self, job: Job, handler: JobHandler, worker_id: str, error: str) -> None:
        """Retry with backoff, or dead-letter. Exactly one transition wins,
        so duplicate failure reports cannot double-count or resurrect."""
        retry_config = handler.retry_config
        if job.retry_count < retry_config.max_retries:
            delay = retry_config.get_delay(job.retry_count + 1)
            moved = await self._store.transition_job(
                job.id,
                {JobStatus.RUNNING},
                {
                    "status": JobStatus.RETRYING,
                    "retry_count": job.retry_count + 1,
                    "error": error,
                    "scheduled_at": time.time() + delay,
                    "claimed_by": None,
                    "claim_expires_at": None,
                },
                expected_claimed_by=worker_id,
            )
            if moved is not None:
                self._stats["total_retried"] += 1
                logger.warning(
                    "Job %s failed, scheduling retry %d/%d in %.1fs",
                    job.id,
                    job.retry_count + 1,
                    retry_config.max_retries,
                    delay,
                )
        else:
            moved = await self._store.transition_job(
                job.id,
                {JobStatus.RUNNING},
                {
                    "status": JobStatus.DEAD,
                    "error": error,
                    "completed_at": time.time(),
                    "claimed_by": None,
                    "claim_expires_at": None,
                },
                expected_claimed_by=worker_id,
            )
            if moved is not None:
                self._stats["total_failed"] += 1
                logger.error(
                    "Job %s dead-lettered after %d retries; inspect/replay/quarantine via scripts/queue_admin.py",
                    job.id,
                    job.retry_count,
                )

    async def _worker(self, worker_index: int) -> None:
        """Worker coroutine that claims and processes jobs."""
        worker_id = f"{socket.gethostname()}:{os.getpid()}:{self._instance_id}:{worker_index}"
        logger.info("Worker %s started", worker_id)
        recover_interval = min(30.0, max(1.0, self._lease_seconds / 2))
        last_recovery = 0.0
        consecutive_store_errors = 0
        while self._running:
            try:
                now = time.monotonic()
                if now - last_recovery >= recover_interval or last_recovery == 0.0:
                    last_recovery = now
                    recovered = await self._store.recover_expired_claims(self._lease_seconds)
                    if recovered:
                        self._stats["total_recovered"] += len(recovered)
                        logger.warning(
                            "Recovered %d job(s) with expired worker leases: %s",
                            len(recovered),
                            ", ".join(recovered),
                        )
                job = await self._store.claim_next(worker_id, self._lease_seconds)
                consecutive_store_errors = 0
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # Store outage: never fall back to in-memory, never die
                # silently. Back off and keep retrying the durable store.
                consecutive_store_errors += 1
                self._note_store_error("claim/recovery", exc)
                await asyncio.sleep(min(5.0, self._poll_interval * (2 ** min(consecutive_store_errors, 6))))
                continue
            if job is not None:
                await self._execute_job(job, worker_id)
            else:
                await asyncio.sleep(self._poll_interval)
        logger.info("Worker %s stopped", worker_id)

    async def start(self) -> None:
        """Start the job queue workers. Fails closed if the store is
        unreachable instead of degrading to in-memory operation."""
        if self._running:
            return
        try:
            reachable = await self._store.health_check()
        except Exception as exc:
            self._note_store_error("startup health check", exc)
            raise
        if not reachable:
            raise QueueConfigurationError("Job store health check failed; refusing to start workers.")
        self._running = True
        for i in range(self._max_workers):
            task = asyncio.create_task(self._worker(i))
            self._workers.append(task)
        logger.info(
            "Job queue started with %d workers (store=%s, durable=%s, lease=%.0fs)",
            self._max_workers,
            type(self._store).__name__,
            self._store.durable,
            self._lease_seconds,
        )

    async def stop(self, wait: bool = True) -> None:
        """Stop the job queue workers."""
        self._running = False
        if wait:
            await asyncio.gather(*self._workers, return_exceptions=True)
        else:
            for task in self._workers:
                task.cancel()
            await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()
        logger.info("Job queue stopped")

    def get_stats(self) -> dict[str, Any]:
        """Per-process queue statistics plus store durability state.

        Counters reset on restart; the store is the durable truth (use
        list_jobs_by_status / scripts/queue_admin.py for current depth).
        """
        return {
            **self._stats,
            # Back-compat key: per-process dead-lettered count. Durable
            # dead-letter depth is len(await get_dead_letter_jobs()).
            "dead_letter_count": self._stats["total_failed"],
            "worker_count": len(self._workers),
            "is_running": self._running,
            "store": type(self._store).__name__,
            "store_durable": self._store.durable,
            "lease_seconds": self._lease_seconds,
            "last_store_error": self._last_store_error,
        }

    async def get_dead_letter_jobs(self, limit: int = 100) -> list[Job]:
        """Dead-lettered jobs from the store (survives restarts)."""
        return await self._store.get_jobs_by_status(JobStatus.DEAD, limit=limit)

    async def replay_job(self, job_id: str, reset_retry_count: bool = True) -> bool:
        """Operator replay: move a dead/failed/quarantined job back to
        pending. Idempotent — replaying a job that is already pending,
        running, or completed returns False and changes nothing."""
        job = await self._store.get_job(job_id)
        if job is None:
            return False
        metadata = {
            **job.metadata,
            "replayed_at": time.time(),
            "replay_count": int(job.metadata.get("replay_count", 0)) + 1,
        }
        updates: dict[str, Any] = {
            "status": JobStatus.PENDING,
            "error": None,
            "scheduled_at": None,
            "completed_at": None,
            "claimed_by": None,
            "claim_expires_at": None,
            "progress": 0,
            "progress_message": "",
            "metadata": metadata,
        }
        if reset_retry_count:
            updates["retry_count"] = 0
        moved = await self._store.transition_job(
            job_id,
            {JobStatus.DEAD, JobStatus.FAILED, JobStatus.QUARANTINED},
            updates,
        )
        if moved is not None:
            logger.warning("Operator replayed job %s (type=%s) from %s", job_id, job.job_type, job.status.value)
            return True
        return False

    async def quarantine_job(self, job_id: str, reason: str = "") -> bool:
        """Operator quarantine: hold a job so it is never claimed until
        replayed. Running jobs cannot be quarantined (wait for the lease
        or let it finish). Re-quarantining is a no-op returning True."""
        job = await self._store.get_job(job_id)
        if job is None:
            return False
        if job.status == JobStatus.QUARANTINED:
            return True
        metadata = {
            **job.metadata,
            "quarantine_reason": reason,
            "quarantined_at": time.time(),
        }
        moved = await self._store.transition_job(
            job_id,
            {JobStatus.DEAD, JobStatus.FAILED, JobStatus.PENDING, JobStatus.RETRYING, JobStatus.SCHEDULED},
            {
                "status": JobStatus.QUARANTINED,
                "scheduled_at": None,
                "claimed_by": None,
                "claim_expires_at": None,
                "metadata": metadata,
            },
        )
        if moved is not None:
            logger.warning(
                "Operator quarantined job %s (type=%s): %s", job_id, job.job_type, reason or "no reason given"
            )
            return True
        return False

    async def retry_dead_letter_job(self, job_id: str) -> bool:
        """Retry a job from the dead letter queue (see replay_job)."""
        return await self.replay_job(job_id)


# ─────────────────────────────────────────────────────────────────────────────
# Example handlers
# ─────────────────────────────────────────────────────────────────────────────


class EmbeddingGenerationHandler(JobHandler):
    """Handler for batch embedding generation."""

    @property
    def job_type(self) -> str:
        return "embedding_generation"

    @property
    def constraints(self) -> ResourceConstraints:
        return ResourceConstraints(
            max_memory_mb=1024,
            max_concurrent=5,
            timeout_seconds=600,
        )

    async def execute(
        self,
        job: Job,
        progress_callback: Callable[[float, str], Any] | None = None,
    ) -> JobResult:
        texts = job.payload.get("texts", [])
        total = len(texts)
        embeddings = []

        for i, _text in enumerate(texts):
            # Simulate embedding generation
            await asyncio.sleep(0.1)
            embeddings.append([0.1] * 768)  # Mock embedding

            if progress_callback:
                percent = (i + 1) / total * 100
                res = progress_callback(percent, f"Processing {i + 1}/{total}")
                if asyncio.iscoroutine(res):
                    await res

        return JobResult(success=True, data={"embeddings": embeddings})


class IndexBuildHandler(JobHandler):
    """Handler for building search indices."""

    @property
    def job_type(self) -> str:
        return "index_build"

    @property
    def constraints(self) -> ResourceConstraints:
        return ResourceConstraints(
            max_memory_mb=2048,
            max_concurrent=2,
            timeout_seconds=1800,
        )

    async def execute(
        self,
        job: Job,
        progress_callback: Callable[[float, str], Any] | None = None,
    ) -> JobResult:
        index_name = job.payload.get("index_name", "default")

        if progress_callback:
            res1 = progress_callback(10, "Loading data")
            if asyncio.iscoroutine(res1):
                await res1
        await asyncio.sleep(0.5)

        if progress_callback:
            res2 = progress_callback(50, "Building index")
            if asyncio.iscoroutine(res2):
                await res2
        await asyncio.sleep(0.5)

        if progress_callback:
            res3 = progress_callback(90, "Saving index")
            if asyncio.iscoroutine(res3):
                await res3
        await asyncio.sleep(0.2)

        return JobResult(success=True, data={"index_name": index_name, "document_count": 1000})


# ─────────────────────────────────────────────────────────────────────────────
# Factory and singleton
# ─────────────────────────────────────────────────────────────────────────────


def create_job_store(env: Mapping[str, str] | None = None) -> JobStore:
    """Resolve the queue store from configuration, failing closed in prod.

    - ``QUEUE_STORE=redis|memory`` selects explicitly; unset means Redis
      when ``REDIS_URL`` is set, in-memory otherwise (development only).
    - In production (``ENVIRONMENT=production``) Redis is mandatory and
      ``REDIS_URL`` must be set explicitly: the in-memory store and the
      localhost Redis default are both refused, so a production worker can
      never silently lose pending jobs on restart.
    """
    values = os.environ if env is None else env
    kind = values.get("QUEUE_STORE", "").strip().lower()
    redis_url = values.get("REDIS_URL", "").strip()
    if kind in {"inmemory", "in-memory"}:
        kind = "memory"
    if kind not in {"", "redis", "memory"}:
        raise QueueConfigurationError(f"QUEUE_STORE must be 'redis' or 'memory', got {kind!r}.")
    if _is_production(values):
        if kind == "memory":
            raise QueueConfigurationError(
                "QUEUE_STORE=memory is refused in production: pending jobs would be lost on restart. "
                "Set QUEUE_STORE=redis and REDIS_URL to a durable Redis."
            )
        if not redis_url:
            raise QueueConfigurationError(
                "REDIS_URL must be set in production for the durable job queue; "
                "refusing to fall back to an in-memory queue."
            )
        return RedisJobStore(redis_url)
    if kind == "redis":
        if not redis_url:
            logger.warning("QUEUE_STORE=redis without REDIS_URL; using redis://localhost:6379 (development only)")
        return RedisJobStore(redis_url or None)
    if kind == "memory":
        logger.warning("Job queue using in-memory store (QUEUE_STORE=memory); jobs are lost on restart")
        return InMemoryJobStore()
    if redis_url:
        return RedisJobStore(redis_url)
    logger.warning("Job queue using in-memory store (no REDIS_URL); jobs are lost on restart — development only")
    return InMemoryJobStore()


_queue: JobQueue | None = None


def get_job_queue() -> JobQueue:
    """Get or create the singleton job queue instance."""
    global _queue
    if _queue is None:
        _queue = JobQueue(store=create_job_store())
        # Register default handlers
        _queue.register_handler(EmbeddingGenerationHandler())
        _queue.register_handler(IndexBuildHandler())

    return _queue


async def init_queue() -> JobQueue:
    """Initialize and start the job queue."""
    queue = get_job_queue()
    await queue.start()
    return queue
