import argparse
import numpy as np
import os
import copy
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, rdFingerprintGenerator
from rdkit.Chem import Descriptors
from rdkit.Chem import rdMolTransforms
from collections import defaultdict
from rdkit import RDLogger
from scipy.stats import wasserstein_distance
from scipy.spatial.distance import jensenshannon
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

def _bond_type_key(bond: Chem.Bond) -> str:
    """Canonical bond-type string: sorted atom symbols + bond order.
    e.g. a C=O bond -> 'C-O-DOUBLE', an H-C bond -> 'C-H-SINGLE'
    Sorting ensures (C,O) and (O,C) map to the same key.
    """
    a1 = bond.GetBeginAtom().GetSymbol()
    a2 = bond.GetEndAtom().GetSymbol()
    bt = BOND_TYPE_MAP.get(bond.GetBondType(), "OTHER")
    pair = "-".join(sorted([a1, a2]))
    return f"{pair}-{bt}"

def _angle_key(mol: Chem.Mol, i: int, j: int, k: int) -> str:
    """Canonical angle-type string keyed on the central atom symbol.
    e.g. an H-C-H angle -> center='C'
    The two flanking atoms are sorted for consistency.
    """
    a_i = mol.GetAtomWithIdx(i).GetSymbol()
    a_j = mol.GetAtomWithIdx(j).GetSymbol()  # central atom
    a_k = mol.GetAtomWithIdx(k).GetSymbol()
    flanks = "-".join(sorted([a_i, a_k]))
    return f"{flanks}-{a_j}"

def _collect_bond_lengths(mols: List[Chem.Mol]) -> dict[str, list[float]]:
    """
    Returns a dict mapping bond-type key -> list of bond lengths (Å)
    across all molecules.
    """
    lengths: dict[str, list[float]] = defaultdict(list)
    for mol in mols:
        conf = mol.GetConformer()
        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            length = rdMolTransforms.GetBondLength(conf, i, j)
            key = _bond_type_key(bond)
            lengths[key].append(length)
    return dict(lengths)

def _collect_bond_angles(mols: List[Chem.Mol]) -> dict[str, list[float]]:
    """
    Returns a dict mapping angle-type key -> list of bond angles (degrees)
    across all molecules.

    For each atom j, iterates over all pairs of its bonded neighbours (i, k)
    to enumerate every valence angle i-j-k.
    """
    angles: dict[str, list[float]] = defaultdict(list)
    for mol in mols:
        conf = mol.GetConformer()
        for atom in mol.GetAtoms():
            j = atom.GetIdx()
            neighbours = [nb.GetIdx() for nb in atom.GetNeighbors()]
            # All unique pairs of neighbours form an angle around j
            for idx_a in range(len(neighbours)):
                for idx_b in range(idx_a + 1, len(neighbours)):
                    i = neighbours[idx_a]
                    k = neighbours[idx_b]
                    angle_deg = rdMolTransforms.GetAngleDeg(conf, i, j, k)
                    key = _angle_key(mol, i, j, k)
                    angles[key].append(angle_deg)
    return dict(angles)

def _js_divergence(energies: List[float]) -> float:
        reference_dist_file = "./qm9/energy_dist.npz"
        data = np.load(reference_dist_file)
        bins = data['bins']
        p_ref = data['p']
        counts, _ = np.histogram(energies, bins=bins, density=False)
        p = counts / counts.sum()
        dist = jensenshannon(p, p_ref)
        return dist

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

def evaluate_atomic_stability(sample_sdf: str) -> float:
    """
    Computes atomic stability following the FlowMol convention:
    molecules are fully sanitized first, then atom.GetTotalValence()
    is checked against RDKit's periodic table valence list.
    Molecules that fail sanitization entirely are skipped (counted as invalid,
    not as unstable atoms).
    """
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


def evaluate_molecular_stability(sample_sdf: str) -> float:
    """
    Computes molecular stability following the FlowMol convention:
    a molecule is stable if it passes full sanitization AND every atom's
    GetTotalValence() is in its RDKit periodic-table-allowed valence set.
    Molecules that fail sanitization are invalid, not unstable.
    """
    total_mols = 0
    stable_mols = 0

    for mol in _read_mols(sdf_path):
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

def evaluate_uniqueness(sample_sdf: str) -> float:
    """
    Computes the percentage of unique molecules among valid samples,
    following the convention used in EDM/FuncMol benchmarks.

    Uniqueness is defined as the fraction of valid molecules whose
    canonical SMILES has not been seen before in the sample set.
    Invalid molecules (None) are excluded from both numerator and denominator.

    Args:
        sample_sdf: Path to the input .sdf file.

    Returns:
        Percent unique molecules as a float (0–100).
    """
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

def sample_validity(sample_sdf: str) -> float:
    supplier = Chem.SDMolSupplier(sample_sdf, sanitize=True, removeHs = False)

    total = 0
    valid = 0
    valid_frag = 0

    for mol in supplier:
        total += 1
        if mol is not None:
            valid += 1
            if len(Chem.GetMolFrags(mol)) == 1:
                valid_frag += 1
    
    if total == 0:
        print("No molecules found in SDF file.")
        return 0.0
    
    frac_valid = valid / total
    frac_valid_frag = valid_frag / total
    # print(f"Total molecules : {total}")
    # print(f"Valid molecules : {valid}")
    # print(f"Frac Valid: {frac_valid}")
    return frac_valid, frac_valid_frag

def bond_length_w1(gen_sdf: str, ref_sdf: str) -> float:
    """
    Wasserstein-1 distance between bond length distributions, computed
    per bond type and averaged over bond types — following the MiDi /
    VoxMol / FuncMol convention.

    Only bond types present in BOTH the generated and reference sets
    are included in the average (types exclusive to one set are skipped
    with a warning, matching MiDi behaviour).

    Args:
        gen_sdf: Path to SDF of generated molecules.
        ref_sdf: Path to SDF of reference (test set) molecules.

    Returns:
        Mean W1 bond length distance (Å), averaged over shared bond types.
    """
    gen_mols = _read_mols(gen_sdf)
    ref_mols = _read_mols(ref_sdf)

    gen_lengths = _collect_bond_lengths(gen_mols)
    ref_lengths = _collect_bond_lengths(ref_mols)

    shared_types = set(gen_lengths) & set(ref_lengths)
    gen_only = set(gen_lengths) - set(ref_lengths)
    ref_only = set(ref_lengths) - set(gen_lengths)

    if gen_only:
        print(f"  Bond length: skipping {len(gen_only)} types only in generated set: {gen_only}")
    if ref_only:
        print(f"  Bond length: skipping {len(ref_only)} types only in reference set: {ref_only}")

    if not shared_types:
        print("  Warning: no shared bond types between gen and ref.")
        return float("nan")

    w1_per_type = {}
    for bt in sorted(shared_types):
        w1 = wasserstein_distance(gen_lengths[bt], ref_lengths[bt])
        w1_per_type[bt] = w1

    mean_w1 = float(np.mean(list(w1_per_type.values())))

    # print(f"Bond Length W1 (mean over {len(shared_types)} bond types): {mean_w1:.4f}")
    # print("  Per-type breakdown:")
    for bt, w1 in sorted(w1_per_type.items(), key=lambda x: -x[1]):
        n_gen = len(gen_lengths[bt])
        n_ref = len(ref_lengths[bt])
        # print(f"    {bt:<25} W1={w1:.4f}  (n_gen={n_gen}, n_ref={n_ref})")

    return mean_w1


def bond_angle_w1(gen_sdf: str, ref_sdf: str) -> float:
    """
    Wasserstein-1 distance between bond angle distributions, computed
    per central-atom type and averaged over central-atom types — following
    the MiDi / VoxMol / FuncMol convention.

    Args:
        gen_sdf: Path to SDF of generated molecules.
        ref_sdf: Path to SDF of reference (test set) molecules.

    Returns:
        Mean W1 bond angle distance (degrees), averaged over shared angle types.
    """
    gen_mols = _read_mols(gen_sdf)
    ref_mols = _read_mols(ref_sdf)

    gen_angles = _collect_bond_angles(gen_mols)
    ref_angles = _collect_bond_angles(ref_mols)

    shared_types = set(gen_angles) & set(ref_angles)
    gen_only = set(gen_angles) - set(ref_angles)
    ref_only = set(ref_angles) - set(gen_angles)

    if gen_only:
        print(f"  Bond angle: skipping {len(gen_only)} types only in generated set: {gen_only}")
    if ref_only:
        print(f"  Bond angle: skipping {len(ref_only)} types only in reference set: {ref_only}")

    if not shared_types:
        print("  Warning: no shared angle types between gen and ref.")
        return float("nan")

    w1_per_type = {}
    for at in sorted(shared_types):
        w1 = wasserstein_distance(gen_angles[at], ref_angles[at])
        w1_per_type[at] = w1

    mean_w1 = float(np.mean(list(w1_per_type.values())))

    # print(f"Bond Angle W1 (mean over {len(shared_types)} angle types): {mean_w1:.4f}")
    # print("  Per-type breakdown:")
    for at, w1 in sorted(w1_per_type.items(), key=lambda x: -x[1]):
        n_gen = len(gen_angles[at])
        n_ref = len(ref_angles[at])
        # print(f"    {at:<25} W1={w1:.4f}  (n_gen={n_gen}, n_ref={n_ref})")

    return mean_w1

def compute_mmff_energy(mol: Chem.Mol) -> float:
    """
    Compute the MMFF94 force field energy of a molecule (kcal/mol).
    Returns None if the force field cannot be set up (e.g. unsupported atom types).
    """
    try:
        ff = AllChem.MMFFGetMoleculeForceField(
            mol, AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
        )
        if ff is None:
            return None
        return ff.CalcEnergy()
    except Exception:
        return None

def compute_sample_energies(sdf_path: str) -> List[float]:
    """
    Compute MMFF94 energies for all valid molecules in an SDF file.

    Args:
        sdf_path: Path to the input SDF file.

    Returns:
        List of energies (kcal/mol) for molecules where MMFF94 could be applied.
    """
    supplier = Chem.SDMolSupplier(sdf_path, sanitize=False, removeHs=False)
    energies = []

    for mol in supplier:
        if mol is None:
            continue
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            continue
        energy = compute_mmff_energy(mol)
        if energy is not None:
            energies.append(energy)

    return energies

def compute_energy_divergences(sdf_path: str) -> float:
    ## Compute FF energy of samples
    energies = compute_sample_energies(sdf_path)

    ## Compute Jensen_Shannon divergence btwn sample energy distribution and training energy distribution
    js_div = _js_divergence(energies)

    return js_div

def compute_strain_energy(mol: Chem.Mol, max_iters: int = 2000) -> float:
    """
    Compute MMFF94 strain energy for a single molecule.

    Strain energy = E(input conformation) - E(minimized conformation)

    A positive value means the input conformation is higher energy than the
    local minimum (strained). Negative values indicate the minimization found
    a lower-energy basin, which can happen if the input geometry is unusual.

    Args:
        mol:       RDKit molecule with a 3D conformer.
        max_iters: Maximum minimization steps (default 2000).

    Returns:
        Strain energy in kcal/mol, or None if MMFF94 setup fails.
    """
    if mol.GetNumConformers() == 0:
        return None

    try:
        mmff_props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
        if mmff_props is None:
            return None

        # Single-point energy at the input geometry
        ff_input = AllChem.MMFFGetMoleculeForceField(mol, mmff_props)
        if ff_input is None:
            return None
        e_input = ff_input.CalcEnergy()

        # Minimize a copy so the original coordinates are preserved
        mol_copy = copy.deepcopy(mol)
        mmff_props_copy = AllChem.MMFFGetMoleculeProperties(mol_copy, mmffVariant="MMFF94")
        ff_min = AllChem.MMFFGetMoleculeForceField(mol_copy, mmff_props_copy)
        if ff_min is None:
            return None
        ff_min.Minimize(maxIts=max_iters)
        e_minimized = ff_min.CalcEnergy()

        return e_input - e_minimized

    except Exception:
        return None
    
def compute_avg_strain_energy(sdf_path: str, max_iters: int = 2000) -> float:
    """
    Compute MMFF94 strain energies for all valid molecules in an SDF file
    and report summary statistics.

    Args:
        sdf_path:  Path to the input SDF file.
        max_iters: Maximum MMFF94 minimization iterations (default 2000).

    Returns:
        Dict with keys: mean, median, std, min, max, n_computed, n_failed.
    """
    supplier = Chem.SDMolSupplier(sdf_path, sanitize=False, removeHs=False)

    strain_energies = []
    n_total = 0
    n_failed = 0

    for mol in supplier:
        n_total += 1

        if mol is None:
            n_failed += 1
            continue
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            n_failed += 1
            continue

        strain = compute_strain_energy(mol, max_iters=max_iters)
        if strain is not None:
            strain_energies.append(strain)
        else:
            n_failed += 1

    if not strain_energies:
        print("No strain energies could be computed.")
        return None
    print(f"# Strains Computed: {len(strain_energies)}")

    results = {
        "mean":       float(np.mean(strain_energies)),
        "median":     float(np.median(strain_energies)),
        "std":        float(np.std(strain_energies)),
        "min":        float(np.min(strain_energies)),
        "max":        float(np.max(strain_energies)),
        "n_computed": len(strain_energies),
        "n_failed":   n_failed,
    }

    print(f"Total molecules   : {n_total}")
    print(f"Computed          : {results['n_computed']}")
    print(f"Failed (MMFF94)   : {results['n_failed']}")
    print(f"Mean strain energy: {results['mean']:.3f} kcal/mol")
    print(f"Median            : {results['median']:.3f} kcal/mol")
    print(f"Std               : {results['std']:.3f} kcal/mol")
    print(f"Range             : [{results['min']:.3f}, {results['max']:.3f}] kcal/mol")
    
    return float(np.median(strain_energies))


nffm_dir = "/net/galaxy/home/koes/elf152/funcmol/funcmol/exps/funcmol/nffm_transformer_qm9_20260504_145714_635534/nffm_samples_C"
# exp_dir = "/net/galaxy/home/koes/elf152/funcmol/funcmol/exps/funcmol/nffm_transformer_qm9_20260513_153326_621630"
funcmol_dir = "/net/galaxy/home/koes/elf152/funcmol/funcmol/exps/funcmol/og_fm_qm9_20260418_085252_163366/eval_s1000_ms1000"
# og_exp_dir = "/net/galaxy/home/koes/elf152/funcmol/funcmol/exps/funcmol/og_fm_qm9_20260504_140751_681784"
flowmol_dir = "/net/galaxy/home/koes/elf152/FlowMol/flowmol2/FlowMol-2.0/flowmol2_C.sdf"

### UPDATE THIS FOR EACH METHOD:
method = "nffm"
print(f"Evaluating {method}")

if method == "nffm":
    sdf_path = f"{nffm_dir}/samples/molecules_obabel.sdf"
elif method == "funcmol":
    sdf_path = f"{funcmol_dir}/samples/molecules_obabel.sdf"
elif method == "flowmol":
    sdf_path = flowmol_dir

# val, val_frag = sample_validity(sdf_path)
# mol_stable = evaluate_molecular_stability(sdf_path)
# atom_stable = evaluate_atomic_stability(sdf_path)
# unique = evaluate_uniqueness(sdf_path)
# js_div = compute_energy_divergences(sdf_path)

# print(f"Validity Single Frac: {val}, Mol Stability: {mol_stable}, Atom Stability: {atom_stable}, Uniqueness: {unique}, JS Div: {js_div}")

# samples_sdf_file = f"{dir}/samples/molecules_obabel.sdf"
test_sdf_file = f"/net/galaxy/home/koes/elf152/funcmol/funcmol/dataset/data/qm9/test_data.sdf"

# valency = valency_w1(sdf_path, test_sdf_file)
# atom_tv = atoms_tv(sdf_path, test_sdf_file)
# bond_tv = bonds_tv(sdf_path, test_sdf_file)
# bond_len_w1 = bond_length_w1(sdf_path, test_sdf_file)
# bond_ang_w1 = bond_angle_w1(sdf_path, test_sdf_file)
med_strain = compute_avg_strain_energy(sdf_path)

# print(f"Valency: {valency}, Atoms TV: {atom_tv}, Bonds TV: {bond_tv}, Bond Length W1: {bond_len_w1}, Bond Angle W1: {bond_ang_w1}")
# print(f"{val},{val_frag},{atom_stable},{mol_stable},{unique},{valency},{atom_tv},{bond_tv},{bond_len_w1},{bond_ang_w1},{js_div}, {avg_strain}")
print(f"{med_strain}")

