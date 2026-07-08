import argparse
import numpy as np
import os
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, rdFingerprintGenerator

def load_sdf(path):
    """Load molecules from an SDF file as a list, skipping None entries."""
    suppl = Chem.SDMolSupplier(path, removeHs=False)
    mols = []
    for i, mol in enumerate(suppl):
        if mol is None:
            print(f"[WARN] Failed to read molecule {i} from {path}, skipping.")
            continue
        mols.append(mol)
    return mols

def compute_fingerprints(mols, radius=2, n_bits=2048):
    """Compute Morgan fingerprints for a list of molecules."""
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    fps = []
    for i, mol in enumerate(mols):
        # fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        fp = mfpgen.GetFingerprint(mol)
        fps.append(fp)
    return fps

def greedy_match(pred_fps, data_fps, threshold):
    """
    For each pred molecule, find the best data molecule (not yet used)
    with Tanimoto similarity >= threshold.

    Returns:
        matches: list of (pred_idx, data_idx, similarity)
        unmatched_pred: list of pred indices with no match
        unmatched_data: list of data indices with no match
    """
    used_data = set()
    matches = []

    for i, fp_pred in enumerate(pred_fps):
        best_j = None
        best_sim = 0.0
        for j, fp_data in enumerate(data_fps):
            if j in used_data:
                continue
            sim = DataStructs.TanimotoSimilarity(fp_pred, fp_data)
            if sim > best_sim:
                best_sim = sim
                best_j = j
        if best_j is not None and best_sim >= threshold:
            matches.append((i, best_j, best_sim))
            used_data.add(best_j)

    matched_pred_indices = {i for i, _, _ in matches}
    matched_data_indices = {j for _, j, _ in matches}

    unmatched_pred = [i for i in range(len(pred_fps)) if i not in matched_pred_indices]
    unmatched_data = [j for j in range(len(data_fps)) if j not in matched_data_indices]

    return matches, unmatched_pred, unmatched_data

def write_aligned_sdfs(
    pred_mols,
    data_mols,
    matches,
    unmatched_pred,
    unmatched_data,
    pred_out_path,
    data_out_path,
):
    """
    Write two SDFs:
      - pred_out_path: pred matches (aligned), then unmatched pred
      - data_out_path: data matches (aligned, same order as pred matches), then unmatched data
    """
    pred_writer = Chem.SDWriter(pred_out_path)
    data_writer = Chem.SDWriter(data_out_path)

    # 1) Write matches (aligned by pred index order)
    matches_sorted = sorted(matches, key=lambda x: x[0])  # sort by pred_idx

    for pred_idx, data_idx, sim in matches_sorted:
        pred_mol = pred_mols[pred_idx]
        data_mol = data_mols[data_idx]

        # Optionally annotate similarity as a property
        pred_mol.SetProp("MatchSimilarity", f"{sim:.3f}")
        data_mol.SetProp("MatchSimilarity", f"{sim:.3f}")

        pred_writer.write(pred_mol)
        data_writer.write(data_mol)

    # 2) Write unmatched pred
    for i in unmatched_pred:
        pred_writer.write(pred_mols[i])

    # 3) Write unmatched data
    for j in unmatched_data:
        data_writer.write(data_mols[j])

    pred_writer.close()
    data_writer.close()

def frac_unbound_atoms(mol):
    if mol is None:
        raise ValueError("Input mol is None")
    
    total_atoms = mol.GetNumAtoms()
    if total_atoms == 0:
        return 0.0
    
    num_unbound = 0
    for atom in mol.GetAtoms():
        if len(atom.GetNeighbors()) == 0:
            num_unbound += 1
    
    return num_unbound / total_atoms
    

def eval_train_samples(
    exp_dir: str
) -> None:
    # exp_dir = "/net/galaxy/home/koes/elf152/funcmol/funcmol/exps/funcmol/fm_qm9_20251125_170314_633204/samples"
    # exp_dir = "/net/galaxy/home/koes/elf152/funcmol/funcmol/exps/funcmol/fm_qm9_20251209_122712_025890/samples"
    pred_sdf = f"{exp_dir}/molecules_obabel_pred.sdf"
    data_sdf = f"{exp_dir}/molecules_obabel_data.sdf"

    preds = load_sdf(pred_sdf)
    data = load_sdf(data_sdf)

    pred_fps = compute_fingerprints(preds)
    data_fps = compute_fingerprints(data)

    print(f"Total Preds: {len(pred_fps)}, Total Data: {len(data_fps)}")

    matches, unm_pred, unm_data = greedy_match(pred_fps, data_fps, 0.8)
    print(f"Num Matches: {len(matches)}, Unmatched Data: {len(unm_data)}, Bad Predictions: {len(unm_pred)}")

    write_aligned_sdfs(preds, data, matches, unm_pred, unm_data, f"{exp_dir}/matched_preds.sdf", f"{exp_dir}/matched_data.sdf")

def eval_unbound_atoms(
    exp_dir: str
) -> None:
    # os.chdir(os.path.dirname(os.getcwd()))
    print("CWD: ", os.getcwd())

    sample_sdf = f"{exp_dir}/molecules_obabel.sdf"

    try:
        mols = load_sdf(sample_sdf)
    except Exception as e:
        print(f"Loading SDF failed with error: {e}")
        # if os.path.getsize(sample_sdf) == 0:
        #     print("Sample sdf is empty.")
        return None, None

    unbound_fracs = []
    for mol in mols:
        unbound_fracs.append(frac_unbound_atoms(mol))
    
    unbound_fracs = np.array(unbound_fracs)
    if len(unbound_fracs) == 0:
        print("Unbound Fracs is empty.")
        return None, None
    print(unbound_fracs)

    print(f"Num Mols w Unbound: {len(np.nonzero(unbound_fracs)[0])}; Avg Frac: {np.mean(unbound_fracs)}, % Mols w Unbounded: {len(np.nonzero(unbound_fracs)[0]) / len(unbound_fracs) * 100}")
    return np.mean(unbound_fracs), (len(np.nonzero(unbound_fracs)[0]) / len(unbound_fracs))

def sample_validity(exp_dir: str) -> float:
    print("CWD: ", os.getcwd())

    sample_sdf = f"{exp_dir}/samples/molecules_obabel.sdf"

    # try:
    #     mols = load_sdf(sample_sdf)
    # except Exception as e:
    #     print(f"Loading SDF failed with error: {e}")
    #     # if os.path.getsize(sample_sdf) == 0:
    #     #     print("Sample sdf is empty.")
    #     return None

    supplier = Chem.SDMolSupplier(sample_sdf, sanitize=True, removeHs = False)

    total = 0
    valid = 0

    for mol in supplier:
        total += 1
        if mol is not None:
            valid += 1
    
    if total == 0:
        print("No molecules found in SDF file.")
        return 0.0
    
    frac_valid = valid / total
    print(f"Total molecules : {total}")
    print(f"Valid molecules : {valid}")
    print(f"Frac Valid: {frac_valid}")
    return frac_valid
    
# exp_dir = "/net/galaxy/home/koes/elf152/funcmol/funcmol/exps/funcmol/nffm_swi_qm9_20260430_163434_242409"
# og_exp_dir = "/net/galaxy/home/koes/elf152/funcmol/funcmol/exps/funcmol/og_fm_qm9_20260418_085252_163366"
# val = sample_validity(exp_dir)
# eval_unbound_atoms(exp_dir)
# eval_train_samples(exp_dir)
