#!/bin/bash
#SBATCH -J install_things
#SBATCH -c 1
#SBATCH -p dept_cpu

eval "$(conda shell.bash hook)"
#conda activate /net/dali/home/mscbio/username/.conda/envs/conda_env_name

conda env create -f env.yml
conda activate funcmol_oss
pip install -e .

which python
cd funcmol/dataset; python create_data_qm9.py
exit
