import hashlib
import logging
import os
from typing import Dict

import torch

logger = logging.getLogger(__name__)

_BPS_INITIALIZED = False
_BPS_DEBUG = False
_DECLARED_BPS_GROUPS: Dict[str, int] = {}


def initialize_byteps_for_sglang(
    local_rank: int,
    local_size: int,
    debug: bool = False,
) -> None:
    global _BPS_INITIALIZED, _BPS_DEBUG

    _BPS_DEBUG = debug
    os.environ.setdefault("BYTEPS_LOCAL_RANK", str(local_rank))
    os.environ.setdefault("BYTEPS_LOCAL_SIZE", str(local_size))
    os.environ.setdefault("DMLC_ROLE", "worker")
    os.environ.setdefault("DMLC_WORKER_ID", "0")
    os.environ.setdefault("DMLC_NUM_WORKER", "1")
    os.environ.setdefault("DMLC_NUM_SERVER", "0")

    import byteps.torch as bps

    if not _BPS_INITIALIZED:
        bps.init()
        _BPS_INITIALIZED = True

    if bps.local_rank() != local_rank:
        raise RuntimeError(
            "BytePS local rank mismatch during SGLang initialization: "
            f"expected {local_rank}, got {bps.local_rank()}."
        )
    if bps.local_size() != local_size:
        raise RuntimeError(
            "BytePS local size mismatch during SGLang initialization: "
            f"expected {local_size}, got {bps.local_size()}."
        )
    if bps.size() != local_size:
        raise RuntimeError(
            "SGLang BytePS All-Reduce phase 1 supports single-node workers only: "
            f"expected BytePS size {local_size}, got {bps.size()}."
        )

    if _BPS_DEBUG:
        logger.info(
            "BytePS initialized for SGLang: rank=%s local_rank=%s size=%s local_size=%s",
            bps.rank(),
            bps.local_rank(),
            bps.size(),
            bps.local_size(),
        )


def _group_fingerprint(ranks) -> str:
    text = ",".join(str(rank) for rank in ranks)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def build_byteps_group_name(group, logical_name: str) -> str:
    if not logical_name:
        raise ValueError("logical_name must be a stable non-empty string")
    return f"sglang.{group.unique_name}.r{_group_fingerprint(group.ranks)}.{logical_name}"


def declare_and_cache_byteps_group(name: str, expected_workers: int) -> None:
    import byteps.torch as bps

    cached_workers = _DECLARED_BPS_GROUPS.get(name)
    if cached_workers is None:
        bps.declare(name, expected_workers=expected_workers)
        _DECLARED_BPS_GROUPS[name] = expected_workers
        return
    if cached_workers != expected_workers:
        raise RuntimeError(
            f"BytePS tensor name {name} was declared with inconsistent group size: "
            f"{cached_workers} vs {expected_workers}"
        )


def byteps_allreduce_inplace(
    tensor: torch.Tensor,
    group,
    logical_name: str,
) -> torch.Tensor:
    from byteps.torch import ops as bps_ops

    name = build_byteps_group_name(group, logical_name)
    declare_and_cache_byteps_group(name, group.world_size)
    handle = bps_ops.push_pull_async_inplace(
        tensor,
        average=False,
        name=name,
        version=0,
        priority=0,
    )
    bps_ops.synchronize(handle)
    if _BPS_DEBUG:
        logger.debug(
            "BytePS All-Reduce completed: name=%s shape=%s dtype=%s",
            name,
            tuple(tensor.shape),
            tensor.dtype,
        )
    return tensor
