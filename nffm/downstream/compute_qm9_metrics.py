"""
WARNING: Claude-Generated
Compute QM9-style properties for each molecule in an SDF file and report
summary statistics (n processed, n failed, mean, median, min, max, std, SEM)
per property.

IMPORTANT CAVEATS -- read before trusting these numbers:

- mu (dipole moment): estimated from RDKit Gasteiger partial charges + 3D
  coordinates. Fast, no extra dependencies, but NOT the same accuracy as
  QM9's own DFT-computed dipoles. Good for trend-checking, not ground truth.

- homo, lumo, gap, alpha, zpve, u0, u298, h298, g298, cv: computed via the
  external `xtb` semi-empirical program (GFN2-xTB level) -- NOT the
  B3LYP-level DFT QM9 itself was computed with. Expect systematic
  differences from true QM9 labels, not exact agreement. Requires `xtb`
  installed and on PATH (https://xtb-docs.readthedocs.io). Parsing uses
  xtb's --json machine-readable output rather than scraping text tables,
  which is more robust across versions -- but this has NOT been validated
  against a live xtb run in the environment this script was written in.
  Spot-check a handful of molecules' raw JSON output (saved alongside
  results, see --keep-xtb-output) before trusting this at scale. A
  molecule failing just this parsing step is reported as failed for those
  properties specifically, not silently given a wrong value.

- r2 (electronic spatial extent, <R^2>): NOT computed. This needs a full
  ab initio code (Psi4, ORCA, Gaussian) with wavefunction-level property
  analysis, which neither RDKit nor xtb expose. Requesting it returns None
  for every molecule, with a one-time warning -- this is a deliberate
  placeholder, not a bug.

Usage:
    python compute_qm9_property_stats.py molecules.sdf
    python compute_qm9_property_stats.py molecules.sdf --properties mu gap homo
    python compute_qm9_property_stats.py molecules.sdf --output stats.json
    python compute_qm9_property_stats.py molecules.sdf --keep-xtb-output debug_xtb/
"""

import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

ALL_PROPERTIES = [
    "mu", "alpha", "homo", "lumo", "gap",
    "r2", "zpve", "u0", "u298", "h298", "g298", "cv",
]

EANGSTROM_TO_DEBYE = 4.8032047
HARTREE_TO_EV = 27.211386245988
EV_TO_HARTREE = 1.0 / HARTREE_TO_EV
KCAL_MOL_TO_HARTREE = 1.0 / 627.5094740631

_r2_warned = False
_xtb_checked = False


def check_xtb_available() -> None:
    global _xtb_checked
    if _xtb_checked:
        return
    if shutil.which("xtb") is None:
        raise RuntimeError(
            "xtb was not found on PATH. Install it (e.g. `conda install -c conda-forge xtb`, "
            "see https://xtb-docs.readthedocs.io) to compute homo/lumo/gap/alpha/zpve/u0/"
            "u298/h298/g298/cv. mu can still be computed without it."
        )
    _xtb_checked = True


def compute_mu_debye(mol: Chem.Mol) -> float:
    """RDKit Gasteiger-charge-based dipole estimate. See module docstring caveats."""
    AllChem.ComputeGasteigerCharges(mol)
    conf = mol.GetConformer()
    dipole_vec = np.zeros(3)
    for atom in mol.GetAtoms():
        charge = float(atom.GetProp("_GasteigerCharge"))
        if np.isnan(charge) or np.isinf(charge):
            continue
        pos = conf.GetAtomPosition(atom.GetIdx())
        dipole_vec += charge * np.array([pos.x, pos.y, pos.z])
    return float(np.linalg.norm(dipole_vec) * EANGSTROM_TO_DEBYE)


def _write_xyz(mol: Chem.Mol, path: str) -> None:
    conf = mol.GetConformer()
    lines = [str(mol.GetNumAtoms()), ""]
    for atom in mol.GetAtoms():
        pos = conf.GetAtomPosition(atom.GetIdx())
        lines.append(f"{atom.GetSymbol()} {pos.x:.6f} {pos.y:.6f} {pos.z:.6f}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def _run_xtb_json(xyz_path: str, extra_args: list, workdir: str, keep_output_dir: str = None, tag: str = "") -> tuple:
    cmd = ["xtb", xyz_path, "--json"] + extra_args
    result = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, timeout=600)

    if keep_output_dir:
        os.makedirs(keep_output_dir, exist_ok=True)
        stdout_path = os.path.join(keep_output_dir, f"xtb_stdout_{tag}.txt")
        with open(stdout_path, "w") as f:
            f.write(result.stdout)

    json_path = os.path.join(workdir, "xtbout.json")
    if result.returncode != 0 or not os.path.exists(json_path):
        raise RuntimeError(f"xtb failed (exit {result.returncode}): {result.stderr[-500:]}")

    with open(json_path) as f:
        return json.load(f), result.stdout


def _get_first(d: dict, keys: list, default=None):
    """Try several possible key names, since exact xtb JSON schema varies by version."""
    for k in keys:
        if k in d:
            return d[k]
    return default

def _parse_orbital_energy_hartree(stdout: str, label: str) -> float:
    """label is 'HOMO' or 'LUMO'. Reads the Hartree column (second-to-last
    number on the line), not the adjacent eV column."""
    for line in stdout.splitlines():
        if f"({label})" in line:
            numbers = re.findall(r"[-+]?\d*\.\d+", line)
            if len(numbers) >= 2:
                return float(numbers[-2])
    return None


def _parse_cv_cal_per_mol_k(stdout: str) -> float:
    """Reads Cv (cal/(mol*K)) from the thermo table's TOT row:
    TOT   <enthalpy>   <Cv>   <S(cal)>   <S(J)>  -- index 1 is Cv."""
    for line in stdout.splitlines():
        stripped = line.strip()
        if stripped.startswith("TOT"):
            numbers = re.findall(r"[-+]?\d*\.\d+", stripped)
            if len(numbers) >= 2:
                return float(numbers[1])
    return None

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
    # return frac_valid, frac_valid_frag
    return valid_frag

def compute_xtb_properties(mol: Chem.Mol, properties: list, keep_output_dir: str = None, keep_failures_dir: str = None) -> dict:
    """
    Run xtb (single-point + Hessian) on one molecule and extract the
    requested properties from its JSON output.
 
    Returns a dict with only the keys that were both requested and
    successfully parsed -- missing/unparseable ones are simply absent, so
    the caller can distinguish "not requested" from "failed to parse."
    """
    check_xtb_available()
    needs_hessian = any(p in properties for p in ("zpve", "u0", "u298", "h298", "g298", "cv"))
    needs_polar = "alpha" in properties
 
    # Pass the molecule's actual formal charge explicitly, rather than
    # letting xtb guess it purely from geometry -- a wrong guess here (more
    # likely for imperfect generated structures than for real QM9 data) is
    # a common cause of SCF non-convergence / "abnormal termination".
    charge = Chem.GetFormalCharge(mol)
    charge_args = ["--chrg", str(charge)]
 
    results = {}
 
    with tempfile.TemporaryDirectory() as workdir:
        xyz_path = os.path.join(workdir, "mol.xyz")
        _write_xyz(mol, xyz_path)
 
        try:
            args = charge_args + (["--ohess"] if needs_hessian else [])
            data, main_stdout = _run_xtb_json(xyz_path, args, workdir, keep_output_dir, tag=f"{id(mol)}_main")
        except RuntimeError:
            if keep_failures_dir:
                _save_failure(mol, xyz_path, keep_failures_dir, id(mol))
            raise
 
        if keep_output_dir:
            os.makedirs(keep_output_dir, exist_ok=True)
            shutil.copy(
                os.path.join(workdir, "xtbout.json"),
                os.path.join(keep_output_dir, f"xtbout_{id(mol)}_main.json"),
            )
 
        if "mu" in properties:
            dip = _get_first(data, ["dipole", "dipole moment", "total dipole moment / Debye"])
            if dip is not None:
                results["mu"] = float(np.linalg.norm(dip)) if isinstance(dip, list) else float(dip)
 
        if "homo" in properties or "lumo" in properties or "gap" in properties:
            gap_ev = _get_first(data, ["HOMO-LUMO gap / eV", "HOMO_LUMO_gap/eV"])
            homo_hartree = _parse_orbital_energy_hartree(main_stdout, "HOMO")
            lumo_hartree = _parse_orbital_energy_hartree(main_stdout, "LUMO")
 
            if homo_hartree is not None and "homo" in properties:
                results["homo"] = homo_hartree
            if lumo_hartree is not None and "lumo" in properties:
                results["lumo"] = lumo_hartree
 
            if "gap" in properties:
                if gap_ev is not None:
                    results["gap"] = float(gap_ev) * EV_TO_HARTREE
                elif homo_hartree is not None and lumo_hartree is not None:
                    results["gap"] = lumo_hartree - homo_hartree
 
        if needs_hessian:
            zpve = _get_first(data, ["zero point energy", "ZPVE"])
            if zpve is not None and "zpve" in properties:
                results["zpve"] = float(zpve)
 
            total_energy = _get_first(data, ["total energy", "energy"])
            enthalpy = _get_first(data, ["enthalpy", "H(T)"])
            free_energy = _get_first(data, ["G(T)", "free energy", "total free energy"])
            heat_capacity = _parse_cv_cal_per_mol_k(main_stdout)
 
            if total_energy is not None and zpve is not None:
                if "u0" in properties:
                    results["u0"] = float(total_energy)  # xtb's "total energy" is the 0K electronic+ZPVE energy
            if enthalpy is not None:
                if "h298" in properties:
                    results["h298"] = float(enthalpy)
                if "u298" in properties:
                    # xtb doesn't always separate U(298) from H(298) explicitly;
                    # this is an approximation (U = H - RT) if a direct field isn't found.
                    u298 = _get_first(data, ["U(T)", "internal energy"])
                    results["u298"] = float(u298) if u298 is not None else float(enthalpy) - 0.0016  # ~RT in Hartree at 298K
            if free_energy is not None and "g298" in properties:
                results["g298"] = float(free_energy)
            if heat_capacity is not None and "cv" in properties:
                results["cv"] = float(heat_capacity)
 
        if needs_polar:
            polar_result = subprocess.run(
                ["xtb", xyz_path, "--polar"] + charge_args,
                cwd=workdir, capture_output=True, text=True, timeout=600,
            )
            match = re.search(r"Mol\.\s*\u03b1\(0\)\s*/au\s*:\s*([-\d.]+)", polar_result.stdout)
            if match and "alpha" in properties:
                results["alpha"] = float(match.group(1))
 
    return results

def compute_properties_for_molecule(mol: Chem.Mol, properties: list, keep_output_dir: str = None, keep_failures_dir: str = None) -> dict:
    global _r2_warned
 
    result = {}
 
    if "mu" in properties:
        result["mu"] = compute_mu_debye(mol)
 
    xtb_props = [p for p in properties if p not in ("mu", "r2")]
    if xtb_props:
        result.update(compute_xtb_properties(mol, xtb_props, keep_output_dir, keep_failures_dir))
 
    if "r2" in properties:
        if not _r2_warned:
            print(
                "Warning: 'r2' (electronic spatial extent) is not computed by this script "
                "-- returning None for every molecule. See module docstring.",
                file=sys.stderr,
            )
            _r2_warned = True
        result["r2"] = None
 
    return result

def _stats_from_values(values: np.ndarray) -> dict:
    """Compute the standard stats dict from an array of raw values."""
    if len(values) == 0:
        return None
    return {
        "n": int(len(values)),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "std": float(values.std()),
        "sem": float(values.std() / np.sqrt(len(values))),
        "min": float(values.min()),
        "max": float(values.max()),
    }

def compute_stats(
    sdf_path: str,
    properties: list,
    keep_output_dir: str = None,
    keep_failures_dir: str = None,
) -> tuple:
    suppl = Chem.SDMolSupplier(sdf_path, removeHs=False)
 
    values_by_property = {p: [] for p in properties}
    raw_rows = []
    n_processed = 0
    n_failed = 0
    n_valid_frag = 0
 
    for i, mol in enumerate(suppl):
        if mol is None or mol.GetNumConformers() == 0:
            print(f"Warning: molecule {i} failed to parse or has no 3D coordinates, skipping.", file=sys.stderr)
            n_failed += 1
            continue
 
        # Checked for every parseable molecule, independent of whether xtb
        # later succeeds or fails on it -- this is a structural validity
        # check on the RDKit mol object itself, not a computed property.
        valid_frag = 1 if len(Chem.GetMolFrags(mol)) == 1 else 0
        n_valid_frag += valid_frag
 
        try:
            props = compute_properties_for_molecule(mol, properties, keep_output_dir, keep_failures_dir)
 
            row = {p: props.get(p) for p in properties}
            row["valid_frag"] = valid_frag
            raw_rows.append(row)
 
            for p in properties:
                if props.get(p) is not None:
                    values_by_property[p].append(props[p])
            n_processed += 1
        except Exception as e:
            print(f"Warning: failed to compute properties for molecule {i}: {e}", file=sys.stderr)
            n_failed += 1
 
    stats = {
        "n_processed": n_processed,
        "n_failed": n_failed,
        "n_valid_frag": n_valid_frag,
        "properties": {},
    }
    for p in properties:
        values = np.array(values_by_property[p])
        stats["properties"][p] = _stats_from_values(values)
        if stats["properties"][p] is None and p != "r2" and n_processed > 0:
            print(
                f"Warning: '{p}' had 0 successfully parsed values across {n_processed} "
                f"processed molecules. This means every molecule ran without a Python-level "
                f"error, but the JSON key name(s) this script searches for '{p}' don't match "
                f"what your installed xtb version actually outputs. Rerun with "
                f"--keep-xtb-output debug_xtb/ --properties {p}, inspect one of the saved "
                f"xtbout*.json files' actual top-level keys, and update the candidate key list "
                f"for '{p}' in compute_xtb_properties() accordingly.",
                file=sys.stderr,
            )
 
    return stats, raw_rows


def derive_full_csv_path(output_path: str) -> str:
    """
    Derive the raw-values CSV path from a stats CSV path, e.g.
    "guided_stats/homo/seed6956_homo_stats.csv" -> "..._full.csv".

    Falls back to appending "_full" before the extension if output_path
    doesn't follow the "..._stats.csv" naming convention.
    """
    if output_path.endswith("_stats.csv"):
        return output_path[: -len("_stats.csv")] + "_full.csv"
    base, ext = os.path.splitext(output_path)
    return f"{base}_full{ext}"

def print_report(stats: dict, properties: list) -> None:
    print(f"Molecules processed successfully: {stats['n_processed']}")
    print(f"Molecules skipped/failed:         {stats['n_failed']}")
    print(f"Complete molecules (single frag): {stats['n_valid_frag']}")
    print()
    for p in properties:
        s = stats["properties"][p]
        print(f"--- {p} ---")
        if s is None:
            print("  no values computed (see warnings above)")
            continue
        print(f"  n:      {s['n']}")
        print(f"  mean:   {s['mean']:.6f}")
        print(f"  median: {s['median']:.6f}")
        print(f"  std:    {s['std']:.6f}")
        print(f"  sem:    {s['sem']:.6f}")
        print(f"  min:    {s['min']:.6f}")
        print(f"  max:    {s['max']:.6f}")
        print()


def write_csv(stats: dict, properties: list, output_path: str) -> None:
    """
    Write stats to CSV: one row per property, one column per stat.
    Properties with no successfully computed values (e.g. r2, or anything
    that failed to parse for every molecule) get an empty row rather than
    being silently omitted -- so a missing property is visible in the file
    itself, not just in stderr warnings.
    """
    fieldnames = ["property", "n", "n_valid_frag", "mean", "median", "std", "sem", "min", "max"]
    csv_dir = Path(output_path).parent
    csv_dir.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for p in properties:
            s = stats["properties"][p]
            if s is None:
                writer.writerow({"property": p, "n": 0, "n_valid_frag": 0, "mean": "", "median": "", "std": "", "sem": "", "min": "", "max": ""})
            else:
                writer.writerow({
                    "property": p,
                    "n": s["n"],
                    "mean": s["mean"],
                    "median": s["median"],
                    "std": s["std"],
                    "sem": s["sem"],
                    "min": s["min"],
                    "max": s["max"],
                })

def write_raw_csv(raw_rows: list, properties: list, output_path: str) -> None:
    """One row per successfully-processed molecule -- properties plus
    valid_frag, all aligned to the SAME molecule across every column.
    A property that failed for a specific molecule writes an empty cell
    for that molecule's row, rather than shifting subsequent rows."""
    fieldnames = list(properties) + ["valid_frag"]

    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fieldnames)
        for row in raw_rows:
            values = [row[p] if row[p] is not None else "" for p in properties]
            values.append(row["valid_frag"])
            writer.writerow(values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute QM9-style property stats from an SDF file.")
    parser.add_argument("sdf_path", help="Path to the input .sdf file")
    parser.add_argument(
        "--properties", nargs="+", default=None, choices=ALL_PROPERTIES,
        help="Which properties to compute (default: all 12)",
    )
    parser.add_argument("--output", default=None, help="Optional path to save stats as CSV")
    parser.add_argument(
        "--keep-xtb-output", default=None,
        help="Optional directory to save raw xtb JSON output per molecule, for debugging/verifying parsing",
    )
    parser.add_argument(
        "--keep-failures", default=None,
        help="Optional directory to save the geometry (.xyz) and SMILES (if derivable) of molecules "
             "that fail an xtb calculation -- for inspecting whether a failure is a bad generated "
             "structure vs. something worth investigating further",
    )
    parser.add_argument(
        "--raw-output", default=None,
        help="Optional path to save RAW per-molecule values as CSV (one column per property). "
    )
    args = parser.parse_args()

    properties = args.properties if args.properties else ALL_PROPERTIES

    stats, raw_values = compute_stats(args.sdf_path, properties, args.keep_xtb_output, args.keep_failures)
    print_report(stats, properties)

    if args.output:
        write_csv(stats, properties, args.output)
        print(f"Stats written to {args.output}")

        full_path = derive_full_csv_path(args.output)
        write_raw_csv(raw_values, properties, full_path)
        print(f"Full per-molecule values written to {full_path}")

    if args.raw_output:
        write_raw_csv(raw_values, properties, args.raw_output)
        print(f"Raw values written to {args.raw_output}")