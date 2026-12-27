"""Shared parallel chunking, worker RNG seeding, and columnar IPC helpers."""

from typing import Any, Dict, List, Optional

import numba
import numpy as np

DEFAULT_MIN_PARALLEL_AUGMENT_SAMPLES = 200
DEFAULT_CHUNKS_PER_WORKER = 4
_PACKED_SENTINEL = "__packed_samples__"


@numba.jit(nopython=True, cache=True)
def _seed_numba_rng(seed: int) -> None:
    """Seeds Numba's nopython PRNG state in the current process."""
    np.random.seed(seed)


def _seed_worker_rng(seed: Optional[int]) -> None:
    """Seeds both NumPy and Numba PRNGs for an independent worker batch."""
    if seed is None:
        return
    seed_u32 = int(seed) & 0xFFFFFFFF
    np.random.seed(seed_u32)
    _seed_numba_rng(seed_u32)


def _compute_chunk_sizes(
    total_items: int,
    effective_jobs: int,
    parallel_batch_size: Optional[int] = None,
) -> List[int]:
    """Computes coarse chunk sizes for parallel worker dispatch."""
    if total_items <= 0:
        return []
    if parallel_batch_size is not None:
        if parallel_batch_size <= 0:
            raise ValueError("parallel_batch_size must be a positive integer.")
        batch_size = int(parallel_batch_size)
        full_chunks, remainder = divmod(total_items, batch_size)
        sizes = [batch_size] * full_chunks
        if remainder:
            sizes.append(remainder)
        return sizes

    num_chunks = min(total_items, max(1, effective_jobs * DEFAULT_CHUNKS_PER_WORKER))
    base_size, remainder = divmod(total_items, num_chunks)
    return [base_size + (1 if idx < remainder else 0) for idx in range(num_chunks)]


def _is_packed_samples(obj: Any) -> bool:
    """Returns True if obj is a columnar packed samples payload."""
    return isinstance(obj, dict) and obj.get(_PACKED_SENTINEL) is True


def _pack_samples(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Packs a list of sample dicts into contiguous columnar NumPy buffers for IPC."""
    count = len(samples)
    if count == 0:
        return {_PACKED_SENTINEL: True, "count": 0, "keys": (), "columns": {}}

    first = samples[0]
    if not isinstance(first, dict):
        return {_PACKED_SENTINEL: True, "count": count, "raw": samples}

    keys = tuple(first.keys())
    if not all(isinstance(sample, dict) and tuple(sample.keys()) == keys for sample in samples):
        return {_PACKED_SENTINEL: True, "count": count, "raw": samples}

    columns: Dict[str, Any] = {}
    for key in keys:
        values = [sample[key] for sample in samples]
        first_val = values[0]

        if isinstance(first_val, np.ndarray) and first_val.ndim > 0:
            first_ndim = first_val.ndim
            first_dtype = first_val.dtype
            if all(type(v) is np.ndarray and v.ndim == first_ndim and v.dtype == first_dtype for v in values):
                shapes = np.array([v.shape for v in values], dtype=np.int64)
                ptr = np.empty(count + 1, dtype=np.int64)
                ptr[0] = 0
                if first_ndim == 1:
                    np.cumsum(shapes[:, 0], out=ptr[1:])
                elif first_ndim == 2:
                    np.cumsum(shapes[:, 0] * shapes[:, 1], out=ptr[1:])
                else:
                    np.cumsum(np.prod(shapes, axis=1), out=ptr[1:])
                data = np.concatenate([v.ravel() for v in values])
                columns[key] = ("array", data, shapes, ptr)
                continue

        if isinstance(first_val, (bool, np.bool_)):
            if all(isinstance(v, (bool, np.bool_)) for v in values):
                columns[key] = ("scalar", np.asarray(values, dtype=np.bool_))
                continue
        elif isinstance(first_val, (int, float, np.integer, np.floating)):
            if all(
                isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))
                for v in values
            ):
                arr = np.asarray(values)
                if arr.dtype != object:
                    columns[key] = ("scalar", arr)
                    continue

        columns[key] = ("raw", values)

    return {_PACKED_SENTINEL: True, "count": count, "keys": keys, "columns": columns}


def _unpack_samples(packed: Any) -> List[Dict[str, Any]]:
    """Unpacks a columnar IPC payload back into a list of sample dictionaries."""
    if not _is_packed_samples(packed):
        return packed
    count = packed["count"]
    if count == 0:
        return []
    if "raw" in packed:
        return packed["raw"]

    keys = packed["keys"]
    columns = packed["columns"]
    unpacked_cols: List[List[Any]] = []
    for key in keys:
        col = columns[key]
        kind = col[0]
        if kind == "array":
            _, data, shapes, ptr = col
            ptr_list = ptr.tolist()
            ndim = shapes.shape[1]
            if ndim == 1:
                unpacked_cols.append([data[s:e] for s, e in zip(ptr_list, ptr_list[1:])])
            elif ndim == 2:
                rows = shapes[:, 0].tolist()
                cols = shapes[:, 1].tolist()
                unpacked_cols.append(
                    [data[s:e].reshape(r, c) for s, e, r, c in zip(ptr_list, ptr_list[1:], rows, cols)]
                )
            else:
                shapes_list = shapes.tolist()
                unpacked_cols.append([data[s:e].reshape(sh) for s, e, sh in zip(ptr_list, ptr_list[1:], shapes_list)])
        elif kind == "scalar":
            unpacked_cols.append(col[1].tolist())
        else:
            unpacked_cols.append(col[1])

    return [dict(zip(keys, row)) for row in zip(*unpacked_cols)]
