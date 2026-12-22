"""
Helpers for distributed training.
"""

import io
import os
import socket

import blobfile as bf
#from mpi4py import MPI
import torch as th
import torch.distributed as dist

# Change this to reflect your cluster layout.
# The GPU for a given rank is (rank % GPUS_PER_NODE).
GPUS_PER_NODE = 8

SETUP_RETRY_COUNT = 3
_using_fake_pg = False


def using_fake_process_group():
    return _using_fake_pg


def setup_dist():
    """
    Setup a distributed process group.
    """
    global _using_fake_pg
    if dist.is_initialized():
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = '0'

    port = _find_free_port()
    print('port2', port)

    def _use_fake_process_group():
        global _using_fake_pg
        _using_fake_pg = True
        import torch.distributed.distributed_c10d as _c10d
        from torch._C._distributed_c10d import FakeProcessGroup as _FakePG
        _pg = _FakePG._create_internal(0, 1)
        _c10d._update_default_pg(_pg)
        print("Using single-process FakeProcessGroup (rank=0, world_size=1).")

    # Try nccl/gloo via TCPStore; fall back to FakeProcessGroup on Windows etc.
    backends_to_try = []
    if th.cuda.is_available():
        backends_to_try.append("nccl")
    backends_to_try.append("gloo")

    last_err = None
    for backend in backends_to_try:
        try:
            store = dist.TCPStore("127.0.0.1", port, 1, True, use_libuv=False)
            dist.init_process_group(backend=backend, store=store, rank=0, world_size=1)
            if backend != backends_to_try[0]:
                print(f"Initialized distributed with {backend} backend.")
            return
        except (RuntimeError, dist.DistNetworkError) as e:
            last_err = e
            err = str(e)
            if "NCCL" in err:
                print("NCCL not available; trying gloo backend.")
                continue
            if "unsupported gloo device" in err or "failed to listen" in err or "failed to bind" in err:
                break
            raise

    print(f"Distributed TCP init failed ({last_err}); falling back to FakeProcessGroup.")
    _use_fake_process_group()


def accelerator():
    """Preferred compute device: CUDA, then Apple Metal (MPS), then CPU.

    An NVIDIA GPU wins when both are present so those runs stay on the
    validated CUDA path. Apple Silicon (M-series, including M5) is selected
    only when CUDA is absent and PyTorch was built with MPS.
    """
    if th.cuda.is_available():
        return "cuda"
    mps_backend = getattr(getattr(th, "backends", None), "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return "mps"
    return "cpu"


def dev():
    """
    Get the device to use for training and sampling.
    """
    kind = accelerator()
    if kind == "cpu":
        return th.device("cpu")
    return th.device(kind)


def use_amp():
    """fp16 autocast is the CUDA training path.

    Metal runs in fp32. MPS fp16 still lacks several UNet ops, and GradScaler
    is CUDA-only, so enabling autocast there would not match the CUDA runs.
    """
    return accelerator() == "cuda"


def autocast_device_type():
    """Device type string accepted by ``torch.autocast``."""
    kind = accelerator()
    if kind in ("cuda", "mps"):
        return kind
    return "cpu"


def autocast(enabled=None, dtype=None):
    """Autocast for the active accelerator. Disabled outside CUDA."""
    if enabled is None:
        enabled = use_amp()
    if dtype is None:
        dtype = th.float16
    return th.autocast(autocast_device_type(), dtype=dtype, enabled=enabled)


def grad_scaler():
    """GradScaler that is a no-op when AMP is off (Metal and CPU)."""
    return th.amp.GradScaler("cuda", enabled=use_amp())


def pin_memory():
    """Pinned host memory speeds CUDA copies and errors when CUDA is absent."""
    return accelerator() == "cuda"


def non_blocking_copies():
    """Async host-to-device copies require pinned memory, which is CUDA-only."""
    return accelerator() == "cuda"


def empty_cache():
    kind = accelerator()
    if kind == "cuda":
        th.cuda.empty_cache()
    elif kind == "mps" and hasattr(th, "mps") and hasattr(th.mps, "empty_cache"):
        th.mps.empty_cache()


def reset_peak_memory():
    if accelerator() == "cuda":
        th.cuda.reset_peak_memory_stats()


def max_memory_allocated_gb():
    """Peak bytes since the last reset, or the live MPS allocation.

    Metal has no peak-stats counter, so this is the current allocation there.
    """
    kind = accelerator()
    if kind == "cuda":
        return th.cuda.max_memory_allocated() / 1e9
    if kind == "mps" and hasattr(th, "mps") and hasattr(th.mps, "current_allocated_memory"):
        return th.mps.current_allocated_memory() / 1e9
    return 0.0


def memory_allocated_gb():
    kind = accelerator()
    if kind == "cuda":
        return th.cuda.memory_allocated() / 1e9
    if kind == "mps" and hasattr(th, "mps") and hasattr(th.mps, "current_allocated_memory"):
        return th.mps.current_allocated_memory() / 1e9
    return 0.0


def memory_reserved_gb():
    kind = accelerator()
    if kind == "cuda":
        return th.cuda.memory_reserved() / 1e9
    if kind == "mps" and hasattr(th, "mps") and hasattr(th.mps, "driver_allocated_memory"):
        return th.mps.driver_allocated_memory() / 1e9
    return 0.0


def device_total_memory_gb():
    """CUDA VRAM, or physical RAM on Metal (unified memory)."""
    kind = accelerator()
    if kind == "cuda":
        return th.cuda.get_device_properties(0).total_memory / 1e9
    if kind == "mps":
        try:
            return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1e9
        except (AttributeError, OSError, ValueError):
            return 0.0
    return 0.0


def device_name():
    kind = accelerator()
    if kind == "cuda":
        return th.cuda.get_device_properties(0).name
    if kind == "mps":
        return "Apple MPS"
    return "cpu"


def synchronize():
    kind = accelerator()
    if kind == "cuda":
        th.cuda.synchronize()
    elif kind == "mps" and hasattr(th, "mps") and hasattr(th.mps, "synchronize"):
        th.mps.synchronize()


def load_state_dict(path, **kwargs):
    """
    Load a PyTorch file without redundant fetches across MPI ranks.
    """
    #print('mpicommworldgetrank', MPI.COMM_WORLD.Get_rank())
    mpigetrank=0
   # if MPI.COMM_WORLD.Get_rank() == 0:
    if mpigetrank==0:
        with bf.BlobFile(path, "rb") as f:
            data = f.read()
    else:
        data = None
   # data = MPI.COMM_WORLD.bcast(data)
  #  print('mpibacst', MPI.COMM_WORLD.bcast(data))
    return th.load(io.BytesIO(data), **kwargs)


def sync_params(params):
    """
    Synchronize a sequence of Tensors across ranks from rank 0.
    """
    if using_fake_process_group():
        return
    for p in params:
        with th.no_grad():
            dist.broadcast(p, 0)


def _find_free_port():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("", 0))
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return s.getsockname()[1]
    finally:
        s.close()
