#!/usr/bin/env python3
"""Batch catalytic-geometry RMSD analysis with symmetry-aware atom matching.

Expected usage on Windows:
    cd C:\\Users\\nanae\\RMSDBatch
    python rmsd_batch.py

The script reads atom_mapping.json from the working directory unless another
configuration file is supplied with --config.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from Bio.PDB import PDBParser
from Bio.SVDSuperimposer import SVDSuperimposer


# Each dictionary describes one chemically equivalent atom-name permutation.
# The identity permutation is always tested automatically.
STANDARD_SYMMETRY_PERMUTATIONS: dict[str, list[dict[str, str]]] = {
    "ASP": [{"OD1": "OD2", "OD2": "OD1"}],
    "GLU": [{"OE1": "OE2", "OE2": "OE1"}],
    "ARG": [{"NH1": "NH2", "NH2": "NH1"}],
    "LEU": [{"CD1": "CD2", "CD2": "CD1"}],
    "VAL": [{"CG1": "CG2", "CG2": "CG1"}],
    "PHE": [{"CD1": "CD2", "CD2": "CD1", "CE1": "CE2", "CE2": "CE1"}],
    "TYR": [{"CD1": "CD2", "CD2": "CD1", "CE1": "CE2", "CE2": "CE1"}],
}


@dataclass(frozen=True)
class AtomSpec:
    residue_label: str
    theozyme_atom: str
    chai_atom: str
    use_for_alignment: bool
    include_in_rmsd: bool
    report_individual_deviation: bool

    @property
    def output_label(self) -> str:
        return f"{self.residue_label}_{self.theozyme_atom}"


@dataclass
class CandidateResult:
    fit_rmsd: float
    reported_rmsd: float
    rotation: np.ndarray
    translation: np.ndarray
    deviations: dict[str, float]
    symmetry_description: str
    atom_specs: list[AtomSpec]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Chai PDB predictions with a theozyme using symmetry-aware RMSD."
    )
    parser.add_argument(
        "--config",
        default="atom_mapping.json",
        help="JSON configuration path (default: atom_mapping.json)",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError as exc:
        raise ValueError(f"Configuration file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc

    if "settings" not in data or "residue_mappings" not in data:
        raise ValueError("JSON must contain 'settings' and 'residue_mappings'.")
    return data


def resolve_working_directory(config_path: Path, settings: dict[str, Any]) -> Path:
    configured = settings.get("working_directory", "")
    if configured:
        path = Path(configured)
        if path.exists():
            return path
        # This makes a Windows-authored JSON usable when inspected elsewhere.
        print(
            f"Warning: configured working directory does not exist here: {path}. "
            f"Using the configuration file directory instead.",
            file=sys.stderr,
        )
    return config_path.resolve().parent


def normalize_icode(value: Any) -> str:
    text = "" if value is None else str(value).strip()
    return text if text else " "


def validate_config(config: dict[str, Any]) -> None:
    mappings = config["residue_mappings"]
    if not isinstance(mappings, list) or not mappings:
        raise ValueError("'residue_mappings' must be a non-empty list.")

    labels: set[str] = set()
    alignment_count = 0
    evaluation_count = 0

    for index, mapping in enumerate(mappings, start=1):
        label = str(mapping.get("label", "")).strip()
        if not label:
            raise ValueError(f"Residue mapping #{index} has no label.")
        if label in labels:
            raise ValueError(f"Duplicate residue label: {label}")
        labels.add(label)

        for side in ("theozyme", "chai"):
            residue = mapping.get(side, {})
            chain = str(residue.get("chain", "")).strip()
            number = residue.get("residue_number")
            if not chain or chain.upper() == "PLACEHOLDER":
                raise ValueError(f"{label}: replace the {side} chain placeholder.")
            if not isinstance(number, int) or number <= 0:
                raise ValueError(f"{label}: replace the {side} residue_number placeholder.")

        atoms = mapping.get("atoms", [])
        if not atoms:
            raise ValueError(f"{label}: no atoms were configured.")
        for atom in atoms:
            alignment_count += bool(atom.get("use_for_alignment", False))
            evaluation_count += bool(
                atom.get("include_in_RMSD", atom.get("include_in_rmsd", False))
            )

    if alignment_count < 3:
        raise ValueError("At least three atoms must have use_for_alignment=true.")
    if evaluation_count < 1:
        raise ValueError("At least one atom must have include_in_RMSD=true.")


def parse_structure(path: Path, structure_id: str, model_index: int):
    parser = PDBParser(QUIET=True, PERMISSIVE=True)
    structure = parser.get_structure(structure_id, str(path))
    models = list(structure.get_models())
    if model_index < 0 or model_index >= len(models):
        raise ValueError(
            f"{path.name}: model_index {model_index} is unavailable; file has {len(models)} model(s)."
        )
    return models[model_index]


def get_residue(model, residue_info: dict[str, Any], context: str):
    chain_id = str(residue_info["chain"]).strip()
    residue_number = int(residue_info["residue_number"])
    insertion_code = normalize_icode(residue_info.get("insertion_code", ""))

    if chain_id not in model:
        raise KeyError(f"{context}: chain '{chain_id}' not found.")
    chain = model[chain_id]

    # Standard amino-acid residues use a blank hetero flag.
    residue_id = (" ", residue_number, insertion_code)
    if residue_id not in chain:
        available = [
            f"{res.id[1]}{res.id[2].strip()}" for res in chain.get_residues() if res.id[1] == residue_number
        ]
        suffix = f" Candidates with that number: {available}." if available else ""
        raise KeyError(
            f"{context}: residue {chain_id}:{residue_number}{insertion_code.strip()} not found.{suffix}"
        )
    return chain[residue_id]


def check_residue_name(residue, expected: str, context: str) -> None:
    expected = str(expected or "").strip().upper()
    if expected and residue.get_resname().strip().upper() != expected:
        raise ValueError(
            f"{context}: expected residue name {expected}, found {residue.get_resname().strip()}."
        )


def get_atom_coord(residue, atom_name: str, context: str) -> np.ndarray:
    atom_name = atom_name.strip()
    if atom_name not in residue:
        available = ", ".join(atom.get_name() for atom in residue.get_atoms())
        raise KeyError(f"{context}: atom '{atom_name}' not found. Available atoms: {available}")
    return np.asarray(residue[atom_name].get_coord(), dtype=float)


def identity_permutation() -> dict[str, str]:
    return {}


def permutation_signature(permutation: dict[str, str]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((str(k), str(v)) for k, v in permutation.items()))


def residue_permutations(
    mapping: dict[str, Any], account_for_standard_symmetry: bool
) -> list[dict[str, str]]:
    permutations: list[dict[str, str]] = [identity_permutation()]

    residue_name = str(
        mapping.get("chai", {}).get("residue_name")
        or mapping.get("theozyme", {}).get("residue_name")
        or ""
    ).strip().upper()

    if account_for_standard_symmetry:
        permutations.extend(STANDARD_SYMMETRY_PERMUTATIONS.get(residue_name, []))

    custom = mapping.get("symmetry_permutations", [])
    if custom:
        if not isinstance(custom, list) or not all(isinstance(item, dict) for item in custom):
            raise ValueError(
                f"{mapping.get('label', '<unlabeled>')}: symmetry_permutations must be a list of objects."
            )
        permutations.extend({str(k): str(v) for k, v in item.items()} for item in custom)

    unique: list[dict[str, str]] = []
    seen: set[tuple[tuple[str, str], ...]] = set()
    for permutation in permutations:
        signature = permutation_signature(permutation)
        if signature not in seen:
            unique.append(permutation)
            seen.add(signature)
    return unique


def describe_permutation(label: str, permutation: dict[str, str]) -> str | None:
    changed = [(source, target) for source, target in sorted(permutation.items()) if source != target]
    if not changed:
        return None
    changes = ",".join(f"{source}->{target}" for source, target in changed)
    return f"{label}[{changes}]"


def build_candidate_atoms(
    mappings: list[dict[str, Any]],
    selected_permutations: Iterable[dict[str, str]],
) -> tuple[list[AtomSpec], str]:
    specs: list[AtomSpec] = []
    descriptions: list[str] = []

    for mapping, permutation in zip(mappings, selected_permutations):
        label = str(mapping["label"])
        description = describe_permutation(label, permutation)
        if description:
            descriptions.append(description)

        used_chai_atoms: set[str] = set()
        for atom in mapping["atoms"]:
            base_chai_atom = str(atom.get("chai_atom", atom["theozyme_atom"])).strip()
            chai_atom = permutation.get(base_chai_atom, base_chai_atom)
            if chai_atom in used_chai_atoms:
                raise ValueError(
                    f"{label}: symmetry permutation maps multiple configured atoms to '{chai_atom}'."
                )
            used_chai_atoms.add(chai_atom)

            specs.append(
                AtomSpec(
                    residue_label=label,
                    theozyme_atom=str(atom["theozyme_atom"]).strip(),
                    chai_atom=chai_atom,
                    use_for_alignment=bool(atom.get("use_for_alignment", False)),
                    include_in_rmsd=bool(
                        atom.get("include_in_RMSD", atom.get("include_in_rmsd", False))
                    ),
                    report_individual_deviation=bool(
                        atom.get("report_individual_deviation", False)
                    ),
                )
            )

    return specs, "; ".join(descriptions) if descriptions else "identity"


def fit_coordinates(reference: np.ndarray, mobile: np.ndarray):
    if reference.shape != mobile.shape:
        raise ValueError("Reference and mobile coordinate arrays differ in shape.")
    if reference.shape[0] < 3:
        raise ValueError("At least three alignment atoms are required.")

    sup = SVDSuperimposer()
    sup.set(reference, mobile)
    sup.run()
    rotation, translation = sup.get_rotran()
    transformed = mobile @ rotation + translation
    rmsd = float(np.sqrt(np.mean(np.sum((transformed - reference) ** 2, axis=1))))
    return rotation, translation, rmsd


def rmsd_from_deviations(deviations: Iterable[float]) -> float:
    values = np.asarray(list(deviations), dtype=float)
    if values.size == 0:
        return math.nan
    return float(np.sqrt(np.mean(values**2)))


def analyze_candidate(
    theozyme_residues: dict[str, Any],
    chai_residues: dict[str, Any],
    atom_specs: list[AtomSpec],
    symmetry_description: str,
) -> CandidateResult:
    reference_coords: dict[str, np.ndarray] = {}
    mobile_coords: dict[str, np.ndarray] = {}

    for spec in atom_specs:
        theozyme_residue = theozyme_residues[spec.residue_label]
        chai_residue = chai_residues[spec.residue_label]
        reference_coords[spec.output_label] = get_atom_coord(
            theozyme_residue,
            spec.theozyme_atom,
            f"theozyme {spec.residue_label}",
        )
        mobile_coords[spec.output_label] = get_atom_coord(
            chai_residue,
            spec.chai_atom,
            f"Chai {spec.residue_label}",
        )

    fit_specs = [spec for spec in atom_specs if spec.use_for_alignment]
    reference_fit = np.vstack([reference_coords[spec.output_label] for spec in fit_specs])
    mobile_fit = np.vstack([mobile_coords[spec.output_label] for spec in fit_specs])
    rotation, translation, fit_rmsd = fit_coordinates(reference_fit, mobile_fit)

    deviations: dict[str, float] = {}
    for spec in atom_specs:
        transformed = mobile_coords[spec.output_label] @ rotation + translation
        deviations[spec.output_label] = float(
            np.linalg.norm(transformed - reference_coords[spec.output_label])
        )

    reported_rmsd = rmsd_from_deviations(
        deviations[spec.output_label] for spec in atom_specs if spec.include_in_rmsd
    )

    return CandidateResult(
        fit_rmsd=fit_rmsd,
        reported_rmsd=reported_rmsd,
        rotation=rotation,
        translation=translation,
        deviations=deviations,
        symmetry_description=symmetry_description,
        atom_specs=atom_specs,
    )


def analyze_structure(
    theozyme_model,
    chai_model,
    mappings: list[dict[str, Any]],
    account_for_standard_symmetry: bool,
) -> CandidateResult:
    theozyme_residues: dict[str, Any] = {}
    chai_residues: dict[str, Any] = {}

    for mapping in mappings:
        label = str(mapping["label"])
        theozyme_residue = get_residue(theozyme_model, mapping["theozyme"], f"theozyme {label}")
        chai_residue = get_residue(chai_model, mapping["chai"], f"Chai {label}")
        check_residue_name(
            theozyme_residue, mapping["theozyme"].get("residue_name", ""), f"theozyme {label}"
        )
        check_residue_name(
            chai_residue, mapping["chai"].get("residue_name", ""), f"Chai {label}"
        )
        theozyme_residues[label] = theozyme_residue
        chai_residues[label] = chai_residue

    options = [
        residue_permutations(mapping, account_for_standard_symmetry) for mapping in mappings
    ]

    best: CandidateResult | None = None
    errors: list[str] = []
    for selected in itertools.product(*options):
        try:
            atom_specs, symmetry_description = build_candidate_atoms(mappings, selected)
            candidate = analyze_candidate(
                theozyme_residues,
                chai_residues,
                atom_specs,
                symmetry_description,
            )
        except (KeyError, ValueError) as exc:
            errors.append(str(exc))
            continue

        score = (candidate.fit_rmsd, candidate.reported_rmsd)
        if best is None or score < (best.fit_rmsd, best.reported_rmsd):
            best = candidate

    if best is None:
        unique_errors = list(dict.fromkeys(errors))
        detail = " | ".join(unique_errors[:5])
        raise ValueError(f"No valid symmetry assignment could be evaluated. {detail}")
    return best


def configured_report_labels(mappings: list[dict[str, Any]]) -> list[str]:
    labels: list[str] = []
    for mapping in mappings:
        residue_label = str(mapping["label"])
        for atom in mapping["atoms"]:
            if bool(atom.get("report_individual_deviation", False)):
                labels.append(f"{residue_label}_{str(atom['theozyme_atom']).strip()}")
    return labels


def all_configured_atom_labels(mappings: list[dict[str, Any]]) -> list[str]:
    return [
        f"{mapping['label']}_{str(atom['theozyme_atom']).strip()}"
        for mapping in mappings
        for atom in mapping["atoms"]
    ]


def main() -> int:
    args = parse_args()
    config_path = Path(args.config).expanduser()
    if not config_path.is_absolute():
        config_path = Path.cwd() / config_path

    try:
        config = load_json(config_path)
        validate_config(config)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    settings = config["settings"]
    mappings = config["residue_mappings"]
    working_directory = resolve_working_directory(config_path, settings)
    theozyme_path = working_directory / settings.get("theozyme_pdb", "theozyme.pdb")
    output_path = working_directory / settings.get("output_csv", "rmsd_results.csv")
    pdb_pattern = settings.get("chai_file_pattern", "*.pdb")
    model_index = int(settings.get("model_index", 0))
    account_for_standard_symmetry = bool(
        settings.get("account_for_standard_symmetry", True)
    )

    if not theozyme_path.exists():
        print(f"Theozyme PDB not found: {theozyme_path}", file=sys.stderr)
        return 2

    excluded = {str(name).lower() for name in settings.get("exclude_files", [])}
    excluded.add(theozyme_path.name.lower())
    chai_paths = sorted(
        path
        for path in working_directory.glob(pdb_pattern)
        if path.is_file() and path.name.lower() not in excluded
    )
    if not chai_paths:
        print(
            f"No Chai PDB files matched '{pdb_pattern}' in {working_directory}.",
            file=sys.stderr,
        )
        return 2

    try:
        theozyme_model = parse_structure(theozyme_path, "theozyme", model_index)
    except Exception as exc:
        print(f"Could not parse theozyme: {exc}", file=sys.stderr)
        return 2

    report_labels = configured_report_labels(mappings)
    all_atom_labels = all_configured_atom_labels(mappings)
    fieldnames = [
        "file",
        "status",
        "error",
        "rmsd_angstrom",
        "fit_rmsd_angstrom",
        "max_deviation_angstrom",
        "max_deviation_atom",
        "symmetry_assignment",
        "alignment_atom_count",
        "rmsd_atom_count",
    ] + [f"{label}_deviation_angstrom" for label in report_labels]

    rows: list[dict[str, Any]] = []
    for chai_path in chai_paths:
        row: dict[str, Any] = {name: "" for name in fieldnames}
        row["file"] = chai_path.name
        try:
            chai_model = parse_structure(chai_path, chai_path.stem, model_index)
            result = analyze_structure(
                theozyme_model,
                chai_model,
                mappings,
                account_for_standard_symmetry,
            )
            max_label = max(all_atom_labels, key=lambda label: result.deviations[label])
            row.update(
                {
                    "status": "ok",
                    "rmsd_angstrom": f"{result.reported_rmsd:.4f}",
                    "fit_rmsd_angstrom": f"{result.fit_rmsd:.4f}",
                    "max_deviation_angstrom": f"{result.deviations[max_label]:.4f}",
                    "max_deviation_atom": max_label,
                    "symmetry_assignment": result.symmetry_description,
                    "alignment_atom_count": sum(
                        spec.use_for_alignment for spec in result.atom_specs
                    ),
                    "rmsd_atom_count": sum(spec.include_in_rmsd for spec in result.atom_specs),
                }
            )
            for label in report_labels:
                row[f"{label}_deviation_angstrom"] = f"{result.deviations[label]:.4f}"
            print(
                f"{chai_path.name}: RMSD={result.reported_rmsd:.4f} A; "
                f"max={result.deviations[max_label]:.4f} A ({max_label}); "
                f"symmetry={result.symmetry_description}"
            )
        except Exception as exc:
            row["status"] = "error"
            row["error"] = str(exc)
            print(f"{chai_path.name}: ERROR - {exc}", file=sys.stderr)
        rows.append(row)

    try:
        with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    except OSError as exc:
        print(f"Could not write CSV {output_path}: {exc}", file=sys.stderr)
        return 2

    ok_count = sum(row["status"] == "ok" for row in rows)
    print(f"Wrote {output_path} ({ok_count}/{len(rows)} structures analyzed successfully).")
    return 0 if ok_count else 1


if __name__ == "__main__":
    raise SystemExit(main())
