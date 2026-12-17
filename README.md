# Flow Matching on Neural Fields for 3D Molecule Generation and Property-Based Guidance
This is the repository for [Flow Matching on Neural Fields](https://openreview.net/forum?id=Jb8tatRa8D), which was presented at AI4DD at NeurIPS 2026. This work, NFFM, generates 3D molecules unconditionally based on voxelized molecules encoded as neural fields. Each molecule can be represented as a vector that is provided as input to the neural field decoder to reconstruct the molecule corresponding to the modulation code (vector). We train a flow matching model to sample new modulation codes that decode to unique, valid molecules.

<img src="figures/mol_gen_traj_tan.png" alt="Molecule generated over many sampling steps.">

This codebase provides code to train the neural field encoder-decoder (courtesy of [Kirchmeyer et al](https://github.com/prescient-design/funcmol)), and NFFM, a flow matching model to generate new molecules as neural field modulation codes. This repo also contains the code to train FuncMol, the original method for cWJS sampling by Kirchmeyer et al that is compared against in Flow Matching on Neural Fields.

## Workflow
Conda or Mamba are required to run this workflow.
Multi GPU support is managed with Pytorch Lightning Fabric.
Configs are managed with Hydra and logging is managed by WandB.

### 1. Install the environment
Install the nffm env and package:
```bash
conda env create -f env.yml
conda activate nffm
pip install -e .
```

### 2. Prepare QM9 and GEOM-drugs data
To preprocess the QM9 data, run:
```bash
cd nffm/dataset; python create_data_qm9.py
```

And to preprocess the GEOM-drugs data, run:
```bash
cd nffm/dataset; python create_data_geom_drugs.py
```

These two scripts will preprocess the QM9 and the GEOM-drugs dataset (it will take dozens of minutes to process the GEOM-drugs dataset). We use the split on the official [MiDi's implementation](https://github.com/cvignac/MiDi).

### 3. Train the neural field (NF)
Prior to training or generating with NFFM, train the neural field encoder and decoder (jointly). We use the auto-encoding setting where the encoder and decoder are trained jointly to optimize the latent space of neural field modulation codes.
To train the neural field-based auto-encoder on QM9, run the following command:
```bash
python train_nf.py --config-name train_nf_qm9
```
To train on GEOM-drugs, use the configs `train_nf_drugs`.
These scripts will save the neural field weights and configs in `exps/neural_field/`

To evaluate the neural field, run:
```bash
python eval_nf.py nf_pretrained_path=$NF_PRETRAINED_PATH
```
where `$NF_PRETRAINED_PATH` is the path where the neural field `model.pt` is saved. This script will save some reconstructed samples (in .sdf file format) on the NF folder.

### 4. NFFM training and sampling

#### 4.1. Train the flow matching model
To train the flow matching model NFFM to generate new QM9-like molecules, run:

```bash
python train_nffm.py --config-name train_nffm_qm9 nf_pretrained_path=$NF_PRETRAINED_PATH dset.batch_size=1024
```
where `$NF_PRETRAINED_PATH` corresponds to the pretrained nf model for QM9 in `exps/neural_field`

For GEOM-drugs, run:
```bash
python train_nffm.py --config-name train_nffm_drugs nf_pretrained_path=$NF_PRETRAINED_PATH dset.batch_size=1024
```

The trained model will be saved in `exps/nffm/` with associated checkpoints and configs. By default, the model is trained with `on_th_fly=True` which means that codes are computed using the trained encoder during training.

For faster training for debugging or limited compute situations, the model can be trained on precomputed codes. First, precompute codes by running:
```bash
python infer_codes.py nf_pretrained_path=$NF_PRETRAINED_PATH split=train n_dataset_iterations=30
```
to precompute codes for the full dataset; run this for splits train, val, and test. This script will generate 30 binary files, each containing the codes for all molecules of the train set with random rotations.
```bash
python train_nffm.py --config-name train_nffm_drugs nf_pretrained_path=$NF_PRETRAINED_PATH dset.batch_size=2048 on_the_fly=False
```

#### 4.2. Sample molecules
Sample new molecules using the trained flow matching model by running:
```bash
python sample_nffm.py --config-name sample_nffm  nffm_pretrained_path=$NFFM_PRETRAINED_PATH num_samples=1000
```
Samples will be saved by default in the directory with the trained model, or you can specify a directory with `dirname=/path/to/nffm_samples`.

### 5. Property predictor and guidance
#### 5.1. Train the property predictor
The above sections describe sampling molecules unconditional; for QM9, you can also generate molecules optimized for certain QM9 property ranges. We provide code to train property predictors for six QM9 properties: alpha, Cv, gap, homo, lumo, and mu.

All property predictors can be trained at once by running:
```bash
python downstream/train_property_predictor.py --config-name train_prop_predictor_qm9  nf_pretrained_path=$NF_PRETRAINED_PATH
```
Update `property_predictor.property_names` in the config to change which properties to train for. The trained checkpoint containing all trained property predictors will be saved by default in `exps/prop_predictor`.

#### 5.2. Guided sampling based on QM9 properties
Once the property predictor is trained, it can be used to guide samples to either maximize or minimize the properties trained for. This will use the same flow matching model trained in Step 4.1. To perform guided sampling, run:
```bash
python sample_nffm_optimized.py --config-name sample_nffm_opt nffm_pretrained_path=$NFFM_PRETRAINED_PATH num_samples=1000 property_name=alpha mode=maximize
```
Guided and refined samples will be saved in the same directory as the trained property predictor under `guided_samples` and `refined_samples`. The refined_samples are property-optimized samples corrected with further sampling steps to correspond to valid molecules.

You can adjust the guidance scale, which controls how strongly guidance is applied, by changing `guidance_scale` in configs/sample_nffm_opt.yaml. Following guidance, refinement runs a smaller number of sampling steps starting from the end result of guidance to correct neural field modulation code samples that drifted off the manifold of valid modulation codes. The amount of refinement can be controlled by config parameters `t0` and `refine_num_steps`.

## Acknowledgements
This repo is originally a fork of [FuncMol](https://github.com/prescient-design/funcmol) by Kirchmeyer et al. Thanks to Matthew Kirchmeyer and the rest of the FuncMol team for releasing the code to train the neural fields and FuncMol denoiser as well as associated documentation.

## License
This repo is originally a fork of [FuncMol](https://github.com/prescient-design/funcmol) which was released under the Genentech Non-Commercial Software License Version 1.0, October 2023. See LICENSE.txt for details. Files in this repository have been modified from the original version; changes primarily include modification of training script for NFFM model, changes to utils files to inlcude additional dataset information for guidance and debugging, and updates to model checkpoint saving and reloading. Full change details can be found in the git history.

The Voxel class in nffm/dataset/field_maker.py is a modified version of https://bitbucket.org/grogdrinker/pyuul/src/master/pyuul/VolumeMaker.py and is covered separately by the LGPLv3 license. See LICENCE_LGPLv3.txt for details.
