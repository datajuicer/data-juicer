"""Backward-compatible imports for the original partition-only worker API."""

from .ray_compute_flow import (
    _ROW_COLUMN,
    RayComputeFlowSession,
    _compiled,
    _PoolUnavailable,
    _ResidentWorker,
    pool_resources,
    segment_rejection,
)

PartitionComputeFlowSession = RayComputeFlowSession
__all__ = [
    "PartitionComputeFlowSession",
    "_ROW_COLUMN",
    "_compiled",
    "_PoolUnavailable",
    "_ResidentWorker",
    "pool_resources",
    "segment_rejection",
]
