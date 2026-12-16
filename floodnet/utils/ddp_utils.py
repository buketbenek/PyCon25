import os
import sys
import torch
import torch.distributed as dist


def setup():
    """Initialize the DDP environment for each process."""

    # Check GPU availability
    if not torch.cuda.is_available():
        if int(os.environ.get("RANK", 0)) == 0:
            print("CUDA is not available. Exiting.")
        sys.exit(1)

    # Check NCCL backend availability
    if not dist.is_nccl_available():
        if int(os.environ.get("RANK", 0)) == 0:
            print("NCCL backend is not available. Exiting.")
        sys.exit(1)

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl")

    # Set random seeds so training is repeatable and consistent
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)


def cleanup():
    """Cleanly destroy the initialized DDP process group."""

    dist.destroy_process_group()


def log_ddp_environment():
    """Log key details about the DDP environment."""

    if not dist.is_initialized():
        return

    # Global details
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    # Number of nodes: total processes / GPUs per node
    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    node_count = (
        (int(os.environ.get("WORLD_SIZE", world_size)) // gpu_count)
        if gpu_count > 0
        else "N/A"
    )

    if rank == 0:
        print("[DDP Environment:]")
        print(f"  Global World Size   : {world_size}")
        print(f"  Number of Nodes     : {node_count}")
        print(f"  GPUs per Node       : {gpu_count}")
        print(f"  Backend             : {dist.get_backend()}")
        print(f"  LOCAL_RANK (this node): {local_rank}")
        print(f"  RANK (global)       : {rank}")
