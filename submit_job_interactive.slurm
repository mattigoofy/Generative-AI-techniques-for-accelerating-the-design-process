#!/bin/bash
#SBATCH --job-name=slurm-pipeline
#SBATCH --output=slurm.out    # stdout log (%j = job ID)
#SBATCH --error=slurm.err     # stderr log

#SBATCH --partition=interactive 
#SBATCH --time=06:00:00  
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-node=1
#SBATCH --cluster=wice
#SBATCH --account=lp_dtai_brugge

cd /data/leuven/380/vsc38023/code


module load cluster/wice/batch
module load MATLAB/2024b-r5
module load Python/3.12.3-GCCcore-13.3.0
source .venv/bin/activate

printf "Setup\n----------------------------\n"
# python setup_models.py

printf "Run pipeline\n----------------------------\n"
python pipeline.py

printf "Test pipeline\n----------------------------\n"
python phase1.py --run_test
python phase3.py --run_test
python phase4.py --run_test
python phase5.py --run_test
python pipeline.py --run_test

