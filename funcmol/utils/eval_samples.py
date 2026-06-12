import argparse
import numpy as np
import os
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, rdFingerprintGenerator
from rdkit.Chem import Descriptors
from rdkit import RDLogger
from scipy.stats import wasserstein_distance
from typing import List
from collections import Counter

RDLogger.DisableLog('rdApp.*')

### Helper functions ###
BOND_TYPE_MAP = {
    Chem.rdchem.BondType.SINGLE:   "SINGLE",
    Chem.rdchem.BondType.DOUBLE:   "DOUBLE",
    Chem.rdchem.BondType.TRIPLE:   "TRIPLE",
    Chem.rdchem.BondType.AROMATIC: "AROMATIC",
}

def _read_mols(sdf_path: str) -> List[Chem.Mol]:
    """Read and fully sanitize all parseable molecules from an SDF."""
    supplier = Chem.SDMolSupplier(sdf_path, sanitize=False, removeHs=False)
    mols = []
    for mol in supplier:
        if mol is None:
            continue
        try:
            Chem.SanitizeMol(mol)
            mols.append(mol)
        except Exception:
            continue
    return mols


def _collect_valencies(mols: List[Chem.Mol]) -> List[int]:
    """Return a flat list of per-atom total valences across all molecules."""
    valencies = []
    for mol in mols:
        for atom in mol.GetAtoms():
            valencies.append(atom.GetTotalValence())
    return valencies


def _collect_atom_types(mols: List[Chem.Mol]) -> Counter:
    """Count occurrences of each element symbol across all molecules."""
    counts = Counter()
    for mol in mols:
        for atom in mol.GetAtoms():
            counts[atom.GetSymbol()] += 1
    return counts


def _collect_bond_types(mols: List[Chem.Mol]) -> Counter:
    """Count occurrences of each bond type across all molecules."""
    counts = Counter()
    for mol in mols:
        for bond in mol.GetBonds():
            bt = BOND_TYPE_MAP.get(bond.GetBondType(), "OTHER")
            counts[bt] += 1
    return counts


def _total_variation(counter_a: Counter, counter_b: Counter) -> float:
    """
    Total variation distance between two (unnormalized) count distributions.
    TV = 0.5 * sum |p(x) - q(x)| over all categories x.
    """
    all_keys = set(counter_a) | set(counter_b)
    total_a = sum(counter_a.values())
    total_b = sum(counter_b.values())
    if total_a == 0 or total_b == 0:
        return float("nan")
    tv = 0.0
    for k in all_keys:
        p = counter_a.get(k, 0) / total_a
        q = counter_b.get(k, 0) / total_b
        tv += abs(p - q)
    return tv / 2.0

def _load_and_complete(sdf_path: str):
    """
    Yields fully sanitized molecules with explicit Hs added.
    Molecules that fail sanitization or H-addition are skipped.
    """
    supplier = Chem.SDMolSupplier(sdf_path, sanitize=False, removeHs=False)
    for mol in supplier:
        if mol is None:
            continue
        try:
            Chem.SanitizeMol(mol)
            # Add missing Hs
            mol = Chem.AddHs(mol)
            Chem.SanitizeMol(mol)
            yield mol
        except Exception:
            continue

def _get_allowed_valences(atomic_num: int) -> set[int]:
    """Use RDKit's own periodic table rather than a hardcoded dict."""
    pt = Chem.GetPeriodicTable()
    valence_list = pt.GetValenceList(atomic_num)
    # GetValenceList returns (-1,) for elements with no fixed valence (e.g. metals)
    if valence_list == (-1,):
        return set()
    return set(valence_list)


def _is_atom_stable(atom: Chem.Atom) -> bool:
    allowed = _get_allowed_valences(atom.GetAtomicNum())
    if not allowed:
        return True  # no valence constraint for this element
    return atom.GetTotalValence() in allowed

### Metric Functions ###

def valency_w1(gen_sdf: str, ref_sdf: str) -> float:
    """
    Wasserstein-1 distance between the valency distributions of the
    generated molecules and the reference (test) set.

    Lower is better; 0 means the distributions are identical.

    Args:
        gen_sdf: Path to SDF of generated molecules.
        ref_sdf: Path to SDF of reference (test set) molecules.

    Returns:
        W1 distance as a float.
    """
    gen_mols = _read_mols(gen_sdf)
    ref_mols = _read_mols(ref_sdf)

    gen_vals = _collect_valencies(gen_mols)
    ref_vals = _collect_valencies(ref_mols)

    if not gen_vals or not ref_vals:
        print("Warning: empty valency list.")
        return float("nan")

    w1 = wasserstein_distance(gen_vals, ref_vals)
    # print(f"Valency W1 : {w1:.4f}")
    return w1


def atoms_tv(gen_sdf: str, ref_sdf: str) -> float:
    """
    Total variation between the atom-type distributions of the generated
    molecules and the reference (test) set.

    Computed as: TV = 0.5 * sum_x |p_gen(x) - p_ref(x)|
    where the sum is over all element types x.

    Lower is better; 0 means identical distributions.

    Args:
        gen_sdf: Path to SDF of generated molecules.
        ref_sdf: Path to SDF of reference (test set) molecules.

    Returns:
        TV distance as a float in [0, 1].
    """
    gen_mols = _read_mols(gen_sdf)
    ref_mols = _read_mols(ref_sdf)

    gen_counts = _collect_atom_types(gen_mols)
    ref_counts = _collect_atom_types(ref_mols)

    tv = _total_variation(gen_counts, ref_counts)
    # print(f"Atoms TV   : {tv:.4f}")
    return tv


def bonds_tv(gen_sdf: str, ref_sdf: str) -> float:
    """
    Total variation between the bond-type distributions of the generated
    molecules and the reference (test) set.

    Bond types: SINGLE, DOUBLE, TRIPLE, AROMATIC.

    Lower is better; 0 means identical distributions.

    Args:
        gen_sdf: Path to SDF of generated molecules.
        ref_sdf: Path to SDF of reference (test set) molecules.

    Returns:
        TV distance as a float in [0, 1].
    """
    gen_mols = _read_mols(gen_sdf)
    ref_mols = _read_mols(ref_sdf)

    gen_counts = _collect_bond_types(gen_mols)
    ref_counts = _collect_bond_types(ref_mols)

    tv = _total_variation(gen_counts, ref_counts)
    return tv

def evaluate_atomic_stability(exp_dir: str) -> float:
    """
    Computes atomic stability following the FlowMol convention:
    molecules are fully sanitized first, then atom.GetTotalValence()
    is checked against RDKit's periodic table valence list.
    Molecules that fail sanitization entirely are skipped (counted as invalid,
    not as unstable atoms).
    """
    sdf_path = f"{exp_dir}/samples/molecules_obabel.sdf"
    supplier = Chem.SDMolSupplier(sdf_path, sanitize=False, removeHs=False)

    total_atoms = 0
    stable_atoms = 0

    for mol in supplier:
        if mol is None:
            continue
        try:
            Chem.SanitizeMol(mol)  # full sanitization — skip mol if this raises
        except Exception:
            continue

        for atom in mol.GetAtoms():
            total_atoms += 1
            if _is_atom_stable(atom):
                stable_atoms += 1

    if total_atoms == 0:
        print("No atoms found.")
        return 0.0

    percent = (stable_atoms / total_atoms) * 100
    # print(f"Total atoms    : {total_atoms}")
    # print(f"Stable atoms   : {stable_atoms}")
    # print(f"Unstable atoms : {total_atoms - stable_atoms}")
    # print(f"Atom stability : {percent:.2f}%")
    return percent


def evaluate_molecular_stability(exp_dir: str) -> float:
    """
    Computes molecular stability following the FlowMol convention:
    a molecule is stable if it passes full sanitization AND every atom's
    GetTotalValence() is in its RDKit periodic-table-allowed valence set.
    Molecules that fail sanitization are invalid, not unstable.
    """
    sdf_path = f"{exp_dir}/samples/molecules_obabel.sdf"
    # supplier = Chem.SDMolSupplier(sdf_path, sanitize=False, removeHs=False)

    total_mols = 0
    stable_mols = 0

    for mol in _load_and_complete(sdf_path):
        if mol is None:
            continue
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            continue  # sanitization failure = invalid, not counted here

        total_mols += 1
        if all(_is_atom_stable(atom) for atom in mol.GetAtoms()):
            stable_mols += 1

    if total_mols == 0:
        print("No molecules found.")
        return 0.0

    percent = (stable_mols / total_mols) * 100
    # print(f"Total molecules    : {total_mols}")
    # print(f"Stable molecules   : {stable_mols}")
    # print(f"Unstable molecules : {total_mols - stable_mols}")
    # print(f"Mol stability      : {percent:.2f}%")
    return percent

def evaluate_uniqueness(exp_dir: str) -> float:
    """
    Computes the percentage of unique molecules among valid samples,
    following the convention used in EDM/FuncMol benchmarks.

    Uniqueness is defined as the fraction of valid molecules whose
    canonical SMILES has not been seen before in the sample set.
    Invalid molecules (None) are excluded from both numerator and denominator.

    Args:
        sdf_path: Path to the input .sdf file.

    Returns:
        Percent unique molecules as a float (0–100).
    """
    sdf_path = f"{exp_dir}/samples/molecules_obabel.sdf"

    supplier = Chem.SDMolSupplier(sdf_path, sanitize=True, removeHs=True)

    valid_smiles = []
    for mol in supplier:
        if mol is not None:
            smiles = Chem.MolToSmiles(mol, canonical=True)
            valid_smiles.append(smiles)

    if not valid_smiles:
        print("No valid molecules found in SDF file.")
        return 0.0

    unique_smiles = set(valid_smiles)
    percent_unique = (len(unique_smiles) / len(valid_smiles)) * 100

    # print(f"Valid molecules  : {len(valid_smiles)}")
    # print(f"Unique molecules : {len(unique_smiles)}")
    # print(f"Duplicate molecules: {len(valid_smiles) - len(unique_smiles)}")
    # print(f"Percent unique   : {percent_unique:.2f}%")

    return percent_unique

def sample_validity(exp_dir: str) -> float:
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
    # print(f"Total molecules : {total}")
    # print(f"Valid molecules : {valid}")
    # print(f"Frac Valid: {frac_valid}")
    return frac_valid

exp_dir = "/net/galaxy/home/koes/elf152/funcmol/funcmol/exps/funcmol/nffm_transformer_qm9_20260504_145714_635534/eval_s1000_ms1000"
# exp_dir = "/net/galaxy/home/koes/elf152/funcmol/funcmol/exps/funcmol/nffm_transformer_qm9_20260513_153326_621630"
og_exp_dir = "/net/galaxy/home/koes/elf152/funcmol/funcmol/exps/funcmol/og_fm_qm9_20260418_085252_163366/eval_s1000_ms1000"
# og_exp_dir = "/net/galaxy/home/koes/elf152/funcmol/funcmol/exps/funcmol/og_fm_qm9_20260504_140751_681784"

dir = exp_dir
val = sample_validity(dir)
mol_stable = evaluate_molecular_stability(dir)
atom_stable = evaluate_atomic_stability(dir)
unique = evaluate_uniqueness(dir)

print(f"Validity: {val}, Mol Stability: {mol_stable}, Atom Stability: {atom_stable}, Uniqueness: {unique}")

samples_sdf_file = f"{dir}/samples/molecules_obabel.sdf"
test_sdf_file = f"/net/galaxy/home/koes/elf152/funcmol/funcmol/dataset/data/qm9/test_data.sdf"

valency = valency_w1(samples_sdf_file, test_sdf_file)
atom_tv = atoms_tv(samples_sdf_file, test_sdf_file)
bond_tv = bonds_tv(samples_sdf_file, test_sdf_file)

print(f"Valency: {valency}, Atoms TV: {atom_tv}, Bonds TV: {bond_tv}")


