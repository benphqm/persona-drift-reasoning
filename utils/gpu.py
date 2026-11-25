""" GPU selection helpers for a shared server where some GPUs may be unhealthy.

    GPUs are always named by the index nvidia-smi shows. When a GPU is in an error state
    ("Unknown Error" in nvidia-smi), CUDA numbers only the healthy GPUs while NVML keeps
    physical indices, so indices in CUDA_VISIBLE_DEVICES or "cuda:N" can point at the wrong
    (or a dead) card. Everything here goes through the GPU's UUID instead.
"""

import os
import re
import subprocess


def gpu_table() -> dict[int, dict]:
    """ {nvidia-smi index: {"uuid", "used_mib", "total_mib"}} for every GPU nvidia-smi can read. """
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=30).stdout
    return {int(m[1]): {"uuid": m[2], "used_mib": int(m[3]), "total_mib": int(m[4])}
            for m in re.finditer(r"^(\d+), (GPU-[0-9a-f-]+), (\d+), (\d+)$", out, re.M)}


def check_gpu(gpu: int, max_used_mib: int = 1000) -> dict:
    """ Info for one GPU; raises if it's missing/unhealthy, warns if someone else is using it. """
    table = gpu_table()
    if gpu not in table:
        raise RuntimeError(f"GPU {gpu} not found or unhealthy in nvidia-smi (healthy: {sorted(table)})")
    info = table[gpu]
    if info["used_mib"] > max_used_mib:
        print(f"WARNING: GPU {gpu} already has {info['used_mib']} MiB in use (someone else may be on it)")
    return info


def use_gpu(gpu: int) -> str:
    """ Restrict this process to one GPU (by UUID). Call before torch/vLLM touch CUDA.
        Afterwards the GPU is torch's cuda:0. Returns the UUID. """
    uuid = check_gpu(gpu)["uuid"]
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    return uuid


def torch_device(gpu: int) -> str:
    """ torch device string ("cuda:N") for an nvidia-smi index, matched by UUID.
        Use this when CUDA_VISIBLE_DEVICES was not narrowed with use_gpu(). """
    import torch
    try:
        uuid = check_gpu(gpu)["uuid"]
    except (OSError, subprocess.TimeoutExpired):
        print(f"Couldn't query nvidia-smi; using cuda:{gpu}")
        return f"cuda:{gpu}"
    for i in range(torch.cuda.device_count()):
        if "GPU-" + str(torch.cuda.get_device_properties(i).uuid) == uuid:
            return f"cuda:{i}"
    raise RuntimeError(f"GPU {gpu} ({uuid}) is not visible to torch (CUDA_VISIBLE_DEVICES?)")


def vllm_compat():
    """ Workarounds so vLLM starts on a machine with an unhealthy GPU. Call before creating LLM().
        Both are harmless on a healthy machine.

        - vLLM's startup device check (NvmlCudaPlatform.log_warnings) queries NVML for *every*
          physical GPU just to warn about mixed GPU models, and crashes on an unhealthy one.
          It's only a warning, so skip it when it errors.
        - That check also runs in vLLM's separate engine process, before anything could patch
          it there, so run the engine in this process (VLLM_ENABLE_V1_MULTIPROCESSING=0).
          If subprocesses are still used (tensor parallel), spawn them: torch falls back to the
          CUDA runtime to count GPUs when NVML fails, which makes fork unsafe.
    """
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    try:
        from vllm.platforms import cuda as vllm_cuda
    except ImportError:
        return
    cls = getattr(vllm_cuda, "NvmlCudaPlatform", None)
    if cls is None or getattr(cls, "_patched_for_bad_gpus", False):
        return
    original = cls.log_warnings.__func__

    def safe_log_warnings(platform_cls):
        try:
            return original(platform_cls)
        except Exception as e:
            print(f"Skipped vLLM device-name check (NVML error on an unhealthy GPU): {e}")

    cls.log_warnings = classmethod(safe_log_warnings)
    cls._patched_for_bad_gpus = True
