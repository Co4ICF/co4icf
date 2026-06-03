"""Unified H5 schema definition and migration utilities.

Schema v2 conventions
--------------------
- All datasets live directly under ``shots/<key>/`` (no ``physical_quantities/``
  or ``info/`` sub-groups).
- Scalar time-series are 1-D ``(D,)`` — never ``(1, D)``.
- Vector parameters are 1-D ``(K,)`` — never ``(K, 1)``.
- 2-D spatial fields keep shape ``(N, D)``.
- Single-value scalars are ``(1,)``.
- TIME is in **ns**, LPOWER is in **TW**.
- Every dataset carries ``attrs["unit"]``; simu-derived quantities also carry
  ``attrs["native_unit"]`` and ``attrs["conversion_factor"]`` when the storage
  unit differs from MULTI's native unit.
- A top-level ``schema/`` group records version and per-quantity metadata.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import h5py
import numpy as np

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "2.0"


# ---------------------------------------------------------------------------
# Quantity definition
# ---------------------------------------------------------------------------


class ShapeRule(str, Enum):
    """Shape convention for a quantity inside a shot group."""
    SCALAR_TS = "scalar_ts"      # (D,)  — scalar time-series
    VECTOR = "vector"            # (K,)  — e.g. TARGET (3,)
    FIELD_2D = "field_2d"        # (N, D) — spatial×time matrix
    SCALAR_SINGLE = "scalar_single"  # (1,)  — single number


@dataclass(frozen=True)
class QuantityDef:
    name: str
    shape_rule: ShapeRule
    unit: str                    # unified storage unit
    scale: float                 # normalization divisor for ML training
    description: str
    native_unit: str = ""       # MULTI native unit (empty if same as unit)
    conversion_factor: float = 1.0  # native_unit × factor → unit
    required: bool = True
    simu_only: bool = False


# ---------------------------------------------------------------------------
# Quantity registry
# ---------------------------------------------------------------------------

QUANTITY_DEFS: dict[str, QuantityDef] = {
    # ── Core (present in both real & simu) ──────────────────────────────
    "TIME": QuantityDef(
        name="TIME",
        shape_rule=ShapeRule.SCALAR_TS,
        unit="ns",
        scale=1.0,
        native_unit="s",
        conversion_factor=1e9,
        description="Simulation / experiment time",
    ),
    "LPOWER": QuantityDef(
        name="LPOWER",
        shape_rule=ShapeRule.SCALAR_TS,
        unit="TW",
        scale=1e1,
        native_unit="erg/s",
        conversion_factor=1e-19,
        description="Laser power",
    ),
    "TARGET": QuantityDef(
        name="TARGET",
        shape_rule=ShapeRule.VECTOR,
        unit="cm",
        scale=0.1,
        description="Target parameters [dt_ice, cd_avg, chcl_avg]",
    ),
    # ── MULTI output — scalar time-series ───────────────────────────────
    "NEUTRONS": QuantityDef(
        name="NEUTRONS",
        shape_rule=ShapeRule.SCALAR_TS,
        unit="count",
        scale=1e13,
        description="Neutron count",
        simu_only=True,
    ),
    "RHORDT": QuantityDef(
        name="RHORDT",
        shape_rule=ShapeRule.SCALAR_TS,
        unit="g/cm2",
        scale=1.0,
        description="Areal density",
        simu_only=True,
    ),
    "V_mean": QuantityDef(
        name="V_mean",
        shape_rule=ShapeRule.SCALAR_TS,
        unit="cm/s",
        scale=1e7,
        description="Mean fuel velocity",
        simu_only=True,
    ),
    "RHO_mean": QuantityDef(
        name="RHO_mean",
        shape_rule=ShapeRule.SCALAR_TS,
        unit="g/cc",
        scale=1e1,
        description="Mean fuel density",
        simu_only=True,
    ),
    "TI_mean": QuantityDef(
        name="TI_mean",
        shape_rule=ShapeRule.SCALAR_TS,
        unit="eV",
        scale=1e2,
        description="Mean ion temperature",
        simu_only=True,
    ),
    # ── MULTI output — 2-D spatial fields ───────────────────────────────
    "R": QuantityDef(
        name="R",
        shape_rule=ShapeRule.FIELD_2D,
        unit="g/cc",
        scale=0.0,
        description="Density",
        simu_only=True,
    ),
    "TI": QuantityDef(
        name="TI",
        shape_rule=ShapeRule.FIELD_2D,
        unit="eV",
        scale=0.0,
        description="Ion temperature",
        simu_only=True,
    ),
    "XC": QuantityDef(
        name="XC",
        shape_rule=ShapeRule.FIELD_2D,
        unit="cm",
        scale=0.0,
        description="Position coordinate",
        simu_only=True,
    ),
    "V": QuantityDef(
        name="V",
        shape_rule=ShapeRule.FIELD_2D,
        unit="cm/s",
        scale=0.0,
        description="Velocity",
        simu_only=True,
    ),
    "X": QuantityDef(
        name="X",
        shape_rule=ShapeRule.FIELD_2D,
        unit="cm",
        scale=0.0,
        description="Position",
        simu_only=True,
    ),
    "XC_um": QuantityDef(
        name="XC_um",
        shape_rule=ShapeRule.FIELD_2D,
        unit="um",
        scale=0.0,
        description="Position in micrometers",
        simu_only=True,
    ),
    # ── Ablation quantities ─────────────────────────────────────────────
    "ablation_boundary": QuantityDef(
        name="ablation_boundary",
        shape_rule=ShapeRule.SCALAR_TS,
        unit="dimensionless",
        scale=1e2,
        description="Ablation boundary index",
        simu_only=True,
    ),
    "ablation_boundary_radius": QuantityDef(
        name="ablation_boundary_radius",
        shape_rule=ShapeRule.SCALAR_TS,
        unit="cm",
        scale=0.1,
        description="Radius at ablation boundary",
        simu_only=True,
    ),
    "boundary_ion_temperature": QuantityDef(
        name="boundary_ion_temperature",
        shape_rule=ShapeRule.SCALAR_TS,
        unit="eV",
        scale=1e2,
        description="Ion temperature at ablation boundary",
        simu_only=True,
    ),
    "mass_avg_radius": QuantityDef(
        name="mass_avg_radius",
        shape_rule=ShapeRule.SCALAR_TS,
        unit="cm",
        scale=0.1,
        description="Mass-weighted average radius",
        simu_only=True,
    ),
    "mass_avg_velocity": QuantityDef(
        name="mass_avg_velocity",
        shape_rule=ShapeRule.SCALAR_TS,
        unit="cm/s",
        scale=1e7,
        description="Mass-weighted average velocity",
        simu_only=True,
    ),
    "mass_avg_temperature": QuantityDef(
        name="mass_avg_temperature",
        shape_rule=ShapeRule.SCALAR_TS,
        unit="eV",
        scale=1e2,
        description="Mass-weighted average ion temperature",
        simu_only=True,
    ),
    "mass_avg_density": QuantityDef(
        name="mass_avg_density",
        shape_rule=ShapeRule.SCALAR_TS,
        unit="g/cc",
        scale=1e1,
        description="Mass-weighted average density",
        simu_only=True,
    ),
    "ablation_mass_avg_radius": QuantityDef(
        name="ablation_mass_avg_radius",
        shape_rule=ShapeRule.SCALAR_TS,
        unit="cm",
        scale=0.1,
        description="Ablation region mass-weighted avg radius",
        simu_only=True,
    ),
    "ablation_mass_avg_velocity": QuantityDef(
        name="ablation_mass_avg_velocity",
        shape_rule=ShapeRule.SCALAR_TS,
        unit="cm/s",
        scale=1e7,
        description="Ablation region mass-weighted avg velocity",
        simu_only=True,
    ),
    "ablation_mass_avg_temperature": QuantityDef(
        name="ablation_mass_avg_temperature",
        shape_rule=ShapeRule.SCALAR_TS,
        unit="eV",
        scale=1e2,
        description="Ablation region mass-weighted avg temperature",
        simu_only=True,
    ),
    "ablation_mass_avg_density": QuantityDef(
        name="ablation_mass_avg_density",
        shape_rule=ShapeRule.SCALAR_TS,
        unit="g/cc",
        scale=1e1,
        description="Ablation region mass-weighted avg density",
        simu_only=True,
    ),
    "ablation_mass": QuantityDef(
        name="ablation_mass",
        shape_rule=ShapeRule.SCALAR_TS,
        unit="g",
        scale=1e-4,
        description="Ablation region total mass",
        simu_only=True,
    ),
    # ── Clamped ablation quantities ─────────────────────────────────────
    "new_ablation_boundary": QuantityDef(
        name="new_ablation_boundary",
        shape_rule=ShapeRule.SCALAR_TS,
        unit="dimensionless",
        scale=1e2,
        description="Clamped ablation boundary index",
        simu_only=True,
    ),
    "new_ablation_boundary_radius": QuantityDef(
        name="new_ablation_boundary_radius",
        shape_rule=ShapeRule.SCALAR_TS,
        unit="cm",
        scale=0.1,
        description="Radius at clamped ablation boundary",
        simu_only=True,
    ),
    "new_boundary_ion_temperature": QuantityDef(
        name="new_boundary_ion_temperature",
        shape_rule=ShapeRule.SCALAR_TS,
        unit="eV",
        scale=1e2,
        description="Ion temperature at clamped ablation boundary",
        simu_only=True,
    ),
    "new_ablation_mass": QuantityDef(
        name="new_ablation_mass",
        shape_rule=ShapeRule.SCALAR_TS,
        unit="g",
        scale=1e-4,
        description="Total mass within clamped ablation region",
        simu_only=True,
    ),
    "new_ablation_mass_avg_radius": QuantityDef(
        name="new_ablation_mass_avg_radius",
        shape_rule=ShapeRule.SCALAR_TS,
        unit="cm",
        scale=0.1,
        description="Mass-weighted avg radius (clamped ablation)",
        simu_only=True,
    ),
    "new_ablation_mass_avg_velocity": QuantityDef(
        name="new_ablation_mass_avg_velocity",
        shape_rule=ShapeRule.SCALAR_TS,
        unit="cm/s",
        scale=1e7,
        description="Mass-weighted avg velocity (clamped ablation)",
        simu_only=True,
    ),
    "new_ablation_mass_avg_temperature": QuantityDef(
        name="new_ablation_mass_avg_temperature",
        shape_rule=ShapeRule.SCALAR_TS,
        unit="eV",
        scale=1e2,
        description="Mass-weighted avg temperature (clamped ablation)",
        simu_only=True,
    ),
    "new_ablation_mass_avg_density": QuantityDef(
        name="new_ablation_mass_avg_density",
        shape_rule=ShapeRule.SCALAR_TS,
        unit="g/cc",
        scale=1e1,
        description="Mass-weighted avg density (clamped ablation)",
        simu_only=True,
    ),
    # ── Single-value scalars ────────────────────────────────────────────
    "COLLISION_TIME": QuantityDef(
        name="COLLISION_TIME",
        shape_rule=ShapeRule.SCALAR_SINGLE,
        unit="ns",
        scale=1.0,
        native_unit="ns",
        conversion_factor=1.0,
        description="Collision time",
        simu_only=True,
    ),
    "CONFINEMENT_TIME": QuantityDef(
        name="CONFINEMENT_TIME",
        shape_rule=ShapeRule.SCALAR_SINGLE,
        unit="ns",
        scale=1.0,
        native_unit="ns",
        conversion_factor=1.0,
        description="Confinement time",
        simu_only=True,
    ),
    "layer_mass": QuantityDef(
        name="layer_mass",
        shape_rule=ShapeRule.FIELD_2D,
        unit="g",
        scale=1e-6,
        description="Per-layer mean mass",
        simu_only=True,
    ),
}


# ---------------------------------------------------------------------------
# Global normalization scale (replaces scale.json)
# ---------------------------------------------------------------------------

GLOBAL_SCALE: dict[str, float] = {
    name: qdef.scale for name, qdef in QUANTITY_DEFS.items() if qdef.scale != 0
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _apply_shape(data: np.ndarray, rule: ShapeRule) -> np.ndarray:
    """Squeeze data to match *rule*."""
    if rule == ShapeRule.SCALAR_TS:
        return data.reshape(-1)
    if rule == ShapeRule.VECTOR:
        return data.reshape(-1)
    if rule == ShapeRule.SCALAR_SINGLE:
        return data.reshape(1)
    # FIELD_2D — keep as-is
    return data


def _apply_unit_conversion(
    data: np.ndarray,
    qdef: QuantityDef,
) -> np.ndarray:
    """Convert from native MULTI unit to unified storage unit."""
    if qdef.conversion_factor == 1.0:
        return data
    return (data.astype(np.float64) * qdef.conversion_factor).astype(data.dtype)


def _detect_v1_type(f: h5py.File) -> str:
    """Heuristically detect whether *f* is a v1-real or v1-simu file."""
    if "metadata" in f:
        return "v1_simu"
    if "_noise" in f:
        return "v1_real"
    # Fallback: check first shot for physical_quantities sub-group
    if "shots" in f:
        first_key = next(iter(f["shots"].keys()), None)
        if first_key and "physical_quantities" in f["shots"][first_key]:
            return "v1_simu"
    return "v1_real"


def _v1_shot_group(shot: h5py.Group, v1_type: str) -> h5py.Group:
    """Return the group that holds datasets for a shot in v1 format."""
    if v1_type == "v1_simu" and "physical_quantities" in shot:
        return shot["physical_quantities"]
    return shot


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_h5(path: str | Path) -> list[str]:
    """Validate an H5 file against schema v2.  Returns a list of issues."""
    path = Path(path)
    issues: list[str] = []

    if not path.exists():
        return [f"File not found: {path}"]

    with h5py.File(path, "r") as f:
        # Schema version
        if "schema" not in f:
            issues.append("Missing top-level 'schema' group")
        elif f["schema"].attrs.get("version", "") != SCHEMA_VERSION:
            issues.append(
                f"Schema version mismatch: expected {SCHEMA_VERSION}, "
                f"got {f['schema'].attrs.get('version', '<missing>')}"
            )

        if "shots" not in f:
            issues.append("Missing top-level 'shots' group")
            return issues

        shots = f["shots"]
        for shot_key in shots:
            shot = shots[shot_key]

            # No physical_quantities/ or info/ sub-groups in v2
            if "physical_quantities" in shot:
                issues.append(
                    f"Shot '{shot_key}' has 'physical_quantities/' sub-group "
                    "(should be flat in v2)"
                )
            if "info" in shot:
                issues.append(
                    f"Shot '{shot_key}' has 'info/' sub-group "
                    "(metadata should be in attrs in v2)"
                )

            for ds_name in shot:
                if not isinstance(shot[ds_name], h5py.Dataset):
                    continue
                ds = shot[ds_name]
                qdef = QUANTITY_DEFS.get(ds_name)
                if qdef is None:
                    continue  # unknown quantity — skip shape check

                # Shape check
                if qdef.shape_rule == ShapeRule.SCALAR_TS:
                    if ds.ndim != 1:
                        issues.append(
                            f"Shot '{shot_key}' / {ds_name}: expected 1-D, "
                            f"got shape {ds.shape}"
                        )
                elif qdef.shape_rule == ShapeRule.VECTOR:
                    if ds.ndim != 1:
                        issues.append(
                            f"Shot '{shot_key}' / {ds_name}: expected 1-D vector, "
                            f"got shape {ds.shape}"
                        )
                elif qdef.shape_rule == ShapeRule.SCALAR_SINGLE:
                    if ds.shape != (1,):
                        issues.append(
                            f"Shot '{shot_key}' / {ds_name}: expected (1,), "
                            f"got shape {ds.shape}"
                        )

                # Unit attr
                if "unit" not in ds.attrs:
                    issues.append(
                        f"Shot '{shot_key}' / {ds_name}: missing 'unit' attr"
                    )
                elif ds.attrs["unit"] != qdef.unit:
                    issues.append(
                        f"Shot '{shot_key}' / {ds_name}: unit attr is "
                        f"'{ds.attrs['unit']}', expected '{qdef.unit}'"
                    )

    return issues


# ---------------------------------------------------------------------------
# Migration
# ---------------------------------------------------------------------------


def migrate_h5_v1_to_v2(
    input_path: str | Path,
    output_path: str | Path,
    overwrite: bool = False,
) -> Path:
    """Convert a v1 H5 file (real or simu) to v2 schema."""
    input_path = Path(input_path)
    output_path = Path(output_path)

    if output_path.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output already exists: {output_path} (use overwrite=True)"
            )
        output_path.unlink()

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(input_path, "r") as f_in, \
         h5py.File(output_path, "w") as f_out:

        v1_type = _detect_v1_type(f_in)
        logger.info("Detected v1 type: %s  for %s", v1_type, input_path)

        # ── Write schema/ group ──────────────────────────────────────
        schema_grp = f_out.create_group("schema")
        schema_grp.attrs["version"] = SCHEMA_VERSION
        schema_grp.attrs["source_file"] = str(input_path.resolve())
        schema_grp.attrs["source_v1_type"] = v1_type

        for qname, qdef in QUANTITY_DEFS.items():
            q_grp = schema_grp.create_group(qname)
            q_grp.attrs["type"] = qdef.shape_rule.value
            q_grp.attrs["unit"] = qdef.unit
            q_grp.attrs["description"] = qdef.description
            if qdef.native_unit:
                q_grp.attrs["native_unit"] = qdef.native_unit
                q_grp.attrs["conversion_factor"] = qdef.conversion_factor

        # ── Copy top-level attrs ─────────────────────────────────────
        for k, v in f_in.attrs.items():
            f_out.attrs[k] = v
        f_out.attrs["schema_version"] = SCHEMA_VERSION

        # ── Copy _noise/ as-is (real only) ───────────────────────────
        if "_noise" in f_in:
            f_in.copy("_noise", f_out)

        # ── Migrate shots ────────────────────────────────────────────
        shots_in = f_in["shots"] if "shots" in f_in else f_in
        shots_out = f_out.create_group("shots")

        for shot_key in shots_in:
            src_shot = shots_in[shot_key]
            src_data = _v1_shot_group(src_shot, v1_type)

            dst_shot = shots_out.create_group(shot_key)

            # Copy shot-level attrs
            for k, v in src_shot.attrs.items():
                dst_shot.attrs[k] = v

            # Move info/ attrs into shot attrs (v1_simu)
            if "info" in src_shot:
                info_grp = src_shot["info"]
                for k, v in info_grp.attrs.items():
                    dst_shot.attrs[k] = v

            # Copy datasets with shape/unit conversion
            for ds_name in src_data:
                if not isinstance(src_data[ds_name], h5py.Dataset):
                    continue

                data = np.asarray(src_data[ds_name][...])
                qdef = QUANTITY_DEFS.get(ds_name)

                if qdef is not None:
                    # Only apply unit conversion for simu data — real data
                    # already uses ns/TW and does NOT need conversion.
                    if v1_type == "v1_simu":
                        data = _apply_unit_conversion(data, qdef)
                    data = _apply_shape(data, qdef.shape_rule)
                    # Ensure float32
                    if data.dtype != np.float32:
                        data = data.astype(np.float32)

                ds = dst_shot.create_dataset(
                    ds_name, data=data,
                    compression="gzip", compression_opts=6,
                )

                # Write attrs
                if qdef is not None:
                    ds.attrs["unit"] = qdef.unit
                    if qdef.native_unit:
                        ds.attrs["native_unit"] = qdef.native_unit
                        ds.attrs["conversion_factor"] = qdef.conversion_factor
                    ds.attrs["description"] = qdef.description
                else:
                    # Preserve original attrs for unknown quantities
                    for k, v in src_data[ds_name].attrs.items():
                        ds.attrs[k] = v

    logger.info("Migrated %s → %s  (v1_type=%s)", input_path, output_path, v1_type)
    return output_path
