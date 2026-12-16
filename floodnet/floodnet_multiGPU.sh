#######################################
#TODO: Update:
#  - Project Code
#  - PATH to Python virtual evironment
#######################################
#!/bin/bash -l
#SBATCH --job-name="floodnet_multigpu"
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --output=%x%j.out
#SBATCH --error=%x%j.err
#SBATCH -p gpu
#SBATCH -q default
#SBATCH --time=00:10:00
#SBATCH -A pxxxxxx

# Set Path to Python virtual evironment
export PATH_TO_VENV=xxxxxxxx
module load env/release/latest Python/3.13.1-GCCcore-14.2.0 CUDA/12.8.0
source $PATH_TO_VENV/.flvenv/bin/activate

torchrun --nproc_per_node=4 --nnodes=1 run.py --batch_size 16 --lr 0.02 --dl_workers 8  --save_model 1 --visualise 1
