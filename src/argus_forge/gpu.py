"""Training's GPU lease, through argus-cortex's coordinator (argus-iris, the suite's GPU broker).

A run takes one lease for the whole of ``train.sh``: kind ``train``, ``background``
priority, not preemptible, pinned to morpheus, and sized to fill the card so no
other tenant is admitted beside it (an exclusive whole-card lease). The kind is
declared in the committed ``gpu-tenant.yaml``; ``tests/test_gpu.py`` keeps the
constants here and the manifest in step.

Which coordinator is the environment's (:func:`argus_cortex.gpu.coordinator_from_env`):
``ARGUS_GPU_BROKER_URL`` (with ``ARGUS_GPU_BROKER_TOKEN``) alone selects the broker,
whose tenant comes from ``gpu-tenant.yaml`` in the working directory or at
``/app/gpu-tenant.yaml``, where the image ships it; with no URL and no
``ARGUS_GPU_COORDINATOR`` it is ``none``, so a run starts at once exactly as it did
before the broker existed. With the broker, iris decides when the run may start
(the operator's schedule window for ``argus-forge`` sets its class); when iris is
unreachable the lease comes from ``ARGUS_GPU_BROKER_FALLBACK`` instead. The server
registers the tenant at startup (:func:`keep_registered`); the CLI with its lease.

Peak VRAM is sampled through NVML (``argus-cortex[gpu]``) as the drop in the card's
free memory below what was free at launch; the lease is whole-card, so that drop is
the trainer's. Without NVML nothing is reported and the broker keeps its own estimate.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
from collections.abc import AsyncIterator

import structlog
from argus_cortex.gpu import GpuCoordinator, GpuLease, aregistered, coordinator_from_env, free_vram_mb
from argus_cortex.gpu_wire import GpuConstraints

from argus_forge.declared import GPU_DEVICE, GPU_VRAM_MB

logger = structlog.get_logger()

TENANT = "argus-forge"
LEASE_KIND_TRAIN = "train"
LEASE_PRIORITY = "background"
LEASE_NODE = "morpheus"
# Whole card on morpheus's RTX 3090 (24576 MiB) less iris's per-node headroom and
# the driver's own use: large enough that nothing else the suite declares fits
# beside it, small enough that iris (and the local `lease` fallback, which waits
# for this much free) can actually admit it.
DEFAULT_TRAIN_VRAM_MB = 22000
VRAM_ENV = GPU_VRAM_MB.name
DEVICE_ENV = GPU_DEVICE.name
PEAK_SAMPLE_S = 5.0


class LeaseNotGranted(RuntimeError):
    """The coordinator would not grant the run a GPU (timed out, refused, the broker rejected the request, or
    the coordinator could not be built or could not take its lock)."""


def train_vram_mb() -> int:
    """The lease's footprint: ``ARGUS_FORGE_GPU_VRAM_MB`` if set to a positive integer, else the whole-card default."""
    raw = GPU_VRAM_MB.get() or ""
    if not raw:
        return DEFAULT_TRAIN_VRAM_MB
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value <= 0:
        logger.warning("gpu_vram_env_ignored", env=VRAM_ENV, value=raw, default=DEFAULT_TRAIN_VRAM_MB)
        return DEFAULT_TRAIN_VRAM_MB
    return value


@functools.cache
def _cached_coordinator() -> GpuCoordinator:
    return coordinator_from_env()


def coordinator() -> GpuCoordinator:
    """The process's coordinator, built once so the broker registers the tenant manifest once.

    Raises :class:`LeaseNotGranted` when the environment names no usable coordinator
    (an unknown ``ARGUS_GPU_COORDINATOR``, a bad lease timeout), so a run reports it
    as its terminal ``error`` instead of crashing.
    """
    try:
        return _cached_coordinator()
    except Exception as exc:
        raise LeaseNotGranted(f"no usable GPU coordinator: {exc}") from exc


@contextlib.asynccontextmanager
async def keep_registered() -> AsyncIterator[None]:
    """Keep the process's coordinator registered with the GPU broker for the body (the
    server's lifetime) and sign off at the end, so iris knows argus-forge before its
    first run. A no-op for the local coordinators; never blocks startup on the broker,
    and an unusable environment is logged here and reported by the first run instead.
    """
    try:
        coord: GpuCoordinator | None = coordinator()
    except LeaseNotGranted as exc:
        logger.warning("gpu_register_skipped", error=str(exc))
        coord = None
    if coord is None:
        yield
        return
    async with aregistered(coord):
        yield


def _device(lease: GpuLease) -> int:
    if lease.device is not None:
        return lease.device
    try:
        # Through cortex's settings, as its coordinator reads the same variable.
        return int(GPU_DEVICE.get() or 0)
    except ValueError:
        return 0


async def _sample_peak(lease: GpuLease, device: int, baseline: int, interval_s: float) -> None:
    """Report the largest drop in free VRAM below *baseline* until cancelled."""
    while True:
        await asyncio.sleep(interval_s)
        free = await asyncio.to_thread(free_vram_mb, device)
        if free is not None:
            lease.report_peak_vram(max(0, baseline - free))


@contextlib.asynccontextmanager
async def lease_training(
    coord: GpuCoordinator, run_id: str, *, sample_s: float | None = None
) -> AsyncIterator[GpuLease]:
    """Hold the training lease for the body; raise :class:`LeaseNotGranted` if it is not granted.

    An exception from the body reaches the coordinator, which reports the run's
    outcome (``failed``, ``oom``, ``cancelled``) to the broker on release.
    """
    try:
        cm = coord.alease(
            caller=f"argus-forge run {run_id}",
            min_vram_mb=train_vram_mb(),
            kind=LEASE_KIND_TRAIN,
            priority=LEASE_PRIORITY,
            preemptible=False,
            constraints=GpuConstraints(node=LEASE_NODE),
        )
        lease = await cm.__aenter__()
    except Exception as exc:
        # Not only a timeout, refusal or BrokerError: an unusable lock path (OSError,
        # a planted symlink), a broker without the [remote] extra (RuntimeError) —
        # anything that stops the lease — ends the run in an `error` event rather than
        # escaping astream_run with no terminal event. Cancellation is a BaseException
        # and still propagates.
        raise LeaseNotGranted(str(exc) or type(exc).__name__) from exc

    sampler: asyncio.Task[None] | None = None
    try:
        device = _device(lease)
        baseline = await asyncio.to_thread(free_vram_mb, device)
        if baseline is not None:
            sampler = asyncio.create_task(_sample_peak(lease, device, baseline, sample_s or PEAK_SAMPLE_S))
        yield lease
    except BaseException as exc:
        # The lease is released whatever stopping the sampler does: a skipped
        # __aexit__ would hold a non-preemptible whole-card lease indefinitely.
        try:
            await _stop(sampler)
        finally:
            suppressed = await cm.__aexit__(type(exc), exc, exc.__traceback__)
        if not suppressed:
            raise
    else:
        try:
            await _stop(sampler)
        finally:
            await cm.__aexit__(None, None, None)


async def _stop(task: asyncio.Task[None] | None) -> None:
    """Cancel the sampler and wait for it. Its own errors don't matter; a cancel of the caller does.

    Awaiting a task passes the caller's cancel on to that task, so both cancels arrive here as the
    same CancelledError from a cancelled task. Only the caller's own count tells them apart.
    """
    if task is None:
        return
    caller = asyncio.current_task()
    before = caller.cancelling() if caller else 0
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError, Exception):
        await task
    if caller and caller.cancelling() > before:
        raise asyncio.CancelledError
