"""Queue durability / failover tests (#867).

Failure-injection coverage for the production contract in
docs/queue-durability.md: production cannot silently select an in-memory
queue, claims are atomic and recover after worker termination, retries and
dead-letter transitions are idempotent and observable, operators can
inspect/replay/quarantine, and restart / duplicate delivery / store outage
/ recovery are exercised end to end. Redis tests run the real Lua scripts
against fakeredis.
"""

import asyncio
import os
import subprocess
import sys
import time

import pytest

from queue_system import (
    InMemoryJobStore,
    Job,
    JobHandler,
    JobPriority,
    JobQueue,
    JobResult,
    JobStatus,
    QueueConfigurationError,
    RedisJobStore,
    ResourceConstraints,
    RetryConfig,
    create_job_store,
)

fakeredis = pytest.importorskip("fakeredis.aioredis", reason="fakeredis[lua] is in requirements-dev.txt")


class CountingHandler(JobHandler):
    def __init__(self, should_fail: bool = False, delay: float = 0.0, max_retries: int = 0):
        self.executions = 0
        self.should_fail = should_fail
        self.delay = delay
        self._max_retries = max_retries

    @property
    def job_type(self) -> str:
        return "counting_job"

    @property
    def constraints(self) -> ResourceConstraints:
        return ResourceConstraints(timeout_seconds=5)

    @property
    def retry_config(self) -> RetryConfig:
        return RetryConfig(max_retries=self._max_retries, initial_delay_seconds=0.01, jitter=False)

    async def execute(self, job, progress_callback=None):
        self.executions += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.should_fail:
            return JobResult(success=False, error="boom")
        return JobResult(success=True, data={"executions": self.executions})


def redis_store() -> RedisJobStore:
    return RedisJobStore(client=fakeredis.FakeRedis(decode_responses=True))


async def wait_for_status(queue: JobQueue, job_id: str, status: JobStatus, timeout: float = 5.0) -> Job:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = await queue.get_job(job_id)
        if job is not None and job.status == status:
            return job
        await asyncio.sleep(0.02)
    raise AssertionError(f"job {job_id} did not reach {status} (last: {job.status if job else None})")


class TestProductionConfiguration:
    def test_production_without_redis_url_fails_closed(self):
        with pytest.raises(QueueConfigurationError, match="REDIS_URL"):
            create_job_store({"ENVIRONMENT": "production"})

    def test_production_memory_store_refused_even_when_explicit(self):
        with pytest.raises(QueueConfigurationError, match="refused in production"):
            create_job_store({"ENVIRONMENT": "production", "QUEUE_STORE": "memory", "REDIS_URL": "redis://cache:6379"})

    def test_production_with_redis_url_selects_durable_store(self):
        store = create_job_store({"ENVIRONMENT": "production", "REDIS_URL": "redis://cache:6379"})
        assert isinstance(store, RedisJobStore)
        assert store.durable is True

    def test_development_defaults_to_memory_with_no_redis(self):
        assert isinstance(create_job_store({}), InMemoryJobStore)

    def test_invalid_queue_store_rejected(self):
        with pytest.raises(QueueConfigurationError, match="QUEUE_STORE"):
            create_job_store({"QUEUE_STORE": "carrier-pigeon"})

    def test_job_queue_refuses_non_durable_store_in_production(self, monkeypatch):
        monkeypatch.setenv("ENVIRONMENT", "production")
        with pytest.raises(QueueConfigurationError, match="durable"):
            JobQueue(store=InMemoryJobStore())
        # A durable store is accepted (no connection is made at construction).
        JobQueue(store=RedisJobStore("redis://cache:6379"))

    def test_operator_cli_fails_closed_in_production_without_redis(self):
        env = {k: v for k, v in os.environ.items() if k not in {"REDIS_URL", "QUEUE_STORE"}}
        env["ENVIRONMENT"] = "production"
        proc = subprocess.run(
            [sys.executable, "scripts/queue_admin.py", "list", "--status", "dead"],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
        )
        assert proc.returncode == 2
        assert "REDIS_URL" in proc.stderr


class TestAtomicClaims:
    @pytest.mark.parametrize("make_store", [InMemoryJobStore, redis_store], ids=["memory", "redis"])
    async def test_concurrent_claims_have_exactly_one_winner(self, make_store):
        store = make_store()
        await store.save_job(Job(id="job-1", job_type="counting_job", payload={}))
        claims = await asyncio.gather(*(store.claim_next(f"worker-{i}", lease_seconds=60) for i in range(10)))
        winners = [c for c in claims if c is not None]
        assert len(winners) == 1
        assert winners[0].status == JobStatus.RUNNING
        assert winners[0].claimed_by is not None
        assert winners[0].claim_expires_at is not None

    async def test_redis_claim_respects_priority_schedule_and_dependencies(self):
        store = redis_store()
        now = time.time()
        await store.save_job(Job(id="low", job_type="t", payload={}, priority=JobPriority.LOW, created_at=now))
        await store.save_job(
            Job(id="future", job_type="t", payload={}, priority=JobPriority.CRITICAL, scheduled_at=now + 3600)
        )
        await store.save_job(Job(id="blocked", job_type="t", payload={}, priority=JobPriority.HIGH, depends_on=["low"]))
        claimed = await store.claim_next("w1", lease_seconds=60)
        assert claimed is not None and claimed.id == "low"
        # Blocked job is not claimable until its dependency completes.
        assert await store.claim_next("w2", lease_seconds=60) is None
        await store.transition_job("low", {JobStatus.RUNNING}, {"status": JobStatus.COMPLETED})
        claimed = await store.claim_next("w2", lease_seconds=60)
        assert claimed is not None and claimed.id == "blocked"


class TestRestartAndRecovery:
    async def test_pending_job_survives_restart_via_durable_store(self):
        store = redis_store()
        handler = CountingHandler()
        queue_before = JobQueue(store=store, max_workers=1)
        queue_before.register_handler(handler)
        job = await queue_before.submit("counting_job", {"n": 1})
        # "Restart": a brand-new queue/workers over the same durable store.
        queue_after = JobQueue(store=store, max_workers=1)
        queue_after.register_handler(handler)
        await queue_after.start()
        try:
            done = await wait_for_status(queue_after, job.id, JobStatus.COMPLETED)
            assert done.result == {"executions": 1}
            assert handler.executions == 1
        finally:
            await queue_after.stop()

    async def test_expired_lease_recovered_after_worker_termination(self):
        store = redis_store()
        handler = CountingHandler()
        queue = JobQueue(store=store, max_workers=1, lease_seconds=30)
        queue.register_handler(handler)
        job = await queue.submit("counting_job", {})
        # A worker claims the job and dies before executing it.
        claimed = await store.claim_next("dead-worker", lease_seconds=0.05)
        assert claimed is not None and claimed.id == job.id
        await asyncio.sleep(0.08)
        await queue.start()
        try:
            await wait_for_status(queue, job.id, JobStatus.COMPLETED)
            assert handler.executions == 1
            assert queue.get_stats()["total_recovered"] == 1
        finally:
            await queue.stop()

    async def test_unexpired_lease_is_not_recovered(self):
        store = redis_store()
        await store.save_job(Job(id="job-1", job_type="t", payload={}))
        claimed = await store.claim_next("live-worker", lease_seconds=600)
        assert claimed is not None
        assert await store.recover_expired_claims(lease_seconds=600) == []
        job = await store.get_job("job-1")
        assert job is not None and job.status == JobStatus.RUNNING

    async def test_lease_renewal_prevents_recovery_of_long_job(self):
        store = InMemoryJobStore()
        handler = CountingHandler(delay=0.4)
        queue = JobQueue(store=store, max_workers=2, lease_seconds=0.15, poll_interval_seconds=0.01)
        queue.register_handler(handler)
        await queue.start()
        try:
            job = await queue.submit("counting_job", {})
            await wait_for_status(queue, job.id, JobStatus.COMPLETED)
            assert handler.executions == 1
        finally:
            await queue.stop()


class TestDuplicateDelivery:
    async def test_stale_worker_cannot_overwrite_recovered_attempt(self):
        store = redis_store()
        await store.save_job(Job(id="job-1", job_type="t", payload={}))
        first = await store.claim_next("worker-a", lease_seconds=0.01)
        assert first is not None
        await asyncio.sleep(0.03)
        assert await store.recover_expired_claims(lease_seconds=0.01) == ["job-1"]
        second = await store.claim_next("worker-b", lease_seconds=60)
        assert second is not None and second.claimed_by == "worker-b"
        # Worker A finally finishes and tries to record its outcome.
        stale = await store.transition_job(
            "job-1",
            {JobStatus.RUNNING},
            {"status": JobStatus.COMPLETED, "result": "stale"},
            expected_claimed_by="worker-a",
        )
        assert stale is None
        fresh = await store.transition_job(
            "job-1",
            {JobStatus.RUNNING},
            {"status": JobStatus.COMPLETED, "result": "fresh"},
            expected_claimed_by="worker-b",
        )
        assert fresh is not None and fresh.result == "fresh"

    @pytest.mark.parametrize("make_store", [InMemoryJobStore, redis_store], ids=["memory", "redis"])
    async def test_idempotent_submission_returns_original_job(self, make_store):
        store = make_store()
        handler = CountingHandler()
        queue = JobQueue(store=store, max_workers=1)
        queue.register_handler(handler)
        first = await queue.submit("counting_job", {"n": 1}, idempotency_key="op-123")
        duplicate = await queue.submit("counting_job", {"n": 999}, idempotency_key="op-123")
        assert duplicate.id == first.id
        assert duplicate.payload == {"n": 1}
        assert len(await store.get_pending_jobs()) == 1


class TestDeadLetterAndOperatorOps:
    async def test_dead_letter_persists_and_replay_quarantine_are_idempotent(self):
        store = redis_store()
        handler = CountingHandler(should_fail=True)
        queue = JobQueue(store=store, max_workers=1, poll_interval_seconds=0.01)
        queue.register_handler(handler)
        await queue.start()
        try:
            job = await queue.submit("counting_job", {"bad": True})
            dead = await wait_for_status(queue, job.id, JobStatus.DEAD)
            assert dead.error == "boom"
        finally:
            await queue.stop()

        # Dead letter is in the store, visible after a restart.
        operator = JobQueue(store=store, max_workers=1, poll_interval_seconds=0.01)
        operator.register_handler(handler)
        assert [j.id for j in await operator.get_dead_letter_jobs()] == [job.id]
        inspected = await operator.inspect_job(job.id)
        assert inspected is not None and inspected["status"] == "dead"

        # Quarantine holds it; replay releases it exactly once.
        assert await operator.quarantine_job(job.id, reason="poison payload") is True
        assert await operator.quarantine_job(job.id, reason="again") is True
        assert await operator.replay_job(job.id) is True
        assert await operator.replay_job(job.id) is False  # already pending
        assert await operator.quarantine_job(job.id, reason="hold again") is True

        handler.should_fail = False
        await operator.start()
        try:
            await asyncio.sleep(0.15)
            held = await operator.get_job(job.id)
            assert held is not None and held.status == JobStatus.QUARANTINED
            executions_before = handler.executions
            assert await operator.replay_job(job.id) is True
            await wait_for_status(operator, job.id, JobStatus.COMPLETED)
            assert handler.executions == executions_before + 1
            # Completed jobs cannot be replayed or quarantined.
            assert await operator.replay_job(job.id) is False
            assert await operator.quarantine_job(job.id) is False
        finally:
            await operator.stop()

    async def test_retry_then_dead_letter_counts_once(self):
        store = InMemoryJobStore()
        handler = CountingHandler(should_fail=True, max_retries=2)
        queue = JobQueue(store=store, max_workers=1, poll_interval_seconds=0.01)
        queue.register_handler(handler)
        await queue.start()
        try:
            job = await queue.submit("counting_job", {})
            dead = await wait_for_status(queue, job.id, JobStatus.DEAD)
            assert dead.retry_count == 2
            assert handler.executions == 3
            stats = queue.get_stats()
            assert stats["total_retried"] == 2
            assert stats["total_failed"] == 1
            assert stats["store_durable"] is False
        finally:
            await queue.stop()


class FailingStore(InMemoryJobStore):
    """Store whose every operation fails, simulating an outage."""

    durable = True

    async def health_check(self) -> bool:
        raise ConnectionError("redis://user:secret@cache:6379 unreachable")


class FlakyClaimStore(InMemoryJobStore):
    """Claim/recovery fail a few times, then the store recovers."""

    durable = True

    def __init__(self, failures: int):
        super().__init__()
        self.failures_left = failures

    async def claim_next(self, worker_id, lease_seconds, now=None):
        if self.failures_left > 0:
            self.failures_left -= 1
            raise ConnectionError("store outage")
        return await super().claim_next(worker_id, lease_seconds, now=now)


class TestStoreOutage:
    async def test_startup_fails_closed_when_store_unreachable(self):
        queue = JobQueue(store=FailingStore(), max_workers=1)
        with pytest.raises(ConnectionError):
            await queue.start()
        assert queue.get_stats()["is_running"] is False
        assert queue.get_stats()["store_errors"] == 1
        # Only the error type is recorded, never the URL/credentials.
        assert queue.get_stats()["last_store_error"] == "ConnectionError"

    async def test_worker_backs_off_and_recovers_without_fallback(self):
        store = FlakyClaimStore(failures=3)
        handler = CountingHandler()
        queue = JobQueue(store=store, max_workers=1, poll_interval_seconds=0.01)
        queue.register_handler(handler)
        await queue.start()
        try:
            job = await queue.submit("counting_job", {})
            await wait_for_status(queue, job.id, JobStatus.COMPLETED)
            assert handler.executions == 1
            assert queue.get_stats()["store_errors"] == 3
        finally:
            await queue.stop()

    async def test_submission_raises_during_outage_instead_of_buffering(self):
        class SubmitFailingStore(InMemoryJobStore):
            durable = True

            async def create_job(self, job):
                raise ConnectionError("store outage")

        queue = JobQueue(store=SubmitFailingStore(), max_workers=1)
        queue.register_handler(CountingHandler())
        with pytest.raises(ConnectionError):
            await queue.submit("counting_job", {})
        assert queue.get_stats()["store_errors"] == 1
