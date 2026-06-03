import argparse
import glob
import logging
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

from tqdm import tqdm

import h5py
import numpy as np


logger = logging.getLogger(__name__)


class Fort10Reader:
    """Fort.10文件读取器"""

    GAS_BOUNDARY = 61
    FUEL_BOUNDARY = 181

    BASE_QUANTITY_NAMES = [
        'TIME', 'NEUTRONS', 'R', 'TI', 'XC', 'V', 'LPOWER', 'RHORDT', 'X',
    ]

    PHYSICAL_QUANTITIES_CONFIG = {
        'TIME': {'type': 'scalar', 'unit': 's', 'description': 'Simulation Time'},
        'NEUTRONS': {'type': 'scalar', 'unit': 'count', 'description': 'Neutron Count'},
        'R': {'type': 'vector', 'unit': 'g/cc', 'description': 'Density'},
        'TI': {'type': 'vector', 'unit': 'eV', 'description': 'Ion Temperature'},
        'XC': {'type': 'vector', 'unit': 'cm', 'description': 'Position Coordinate'},
        'V': {'type': 'vector', 'unit': 'cm/s', 'description': 'Velocity'},
        'LPOWER': {'type': 'scalar', 'unit': 'erg/s', 'description': 'Laser Power'},
        'RHORDT': {'type': 'scalar', 'unit': 'g/cm²', 'description': 'Areal Density'},
        'X': {'type': 'vector', 'unit': 'cm', 'description': 'Position'},
        # 派生物理量
        'XC_um': {'type': 'vector', 'unit': 'μm', 'description': 'Position in Micrometers'},
        'V_mean': {'type': 'scalar', 'unit': 'cm/s', 'description': 'Mean Fuel Velocity'},
        'RHO_mean': {'type': 'scalar', 'unit': 'g/cm³', 'description': 'Mean Fuel Density'},
        'TI_mean': {'type': 'scalar', 'unit': 'eV', 'description': 'Mean Ion Temperature'},
        'TARGET': {'type': 'vector', 'unit': 'dimensionless', 'description': 'Target Parameters'},
        'ablation_boundary': {'type': 'scalar', 'unit': 'dimensionless', 'description': 'Ablation Boundary Index'},
        'boundary_ion_temperature': {'type': 'scalar', 'unit': 'eV', 'description': 'Ion Temperature at Ablation Boundary'},
        'ablation_boundary_radius': {'type': 'scalar', 'unit': 'cm', 'description': 'Radius at Ablation Boundary'},
        'mass_avg_radius': {'type': 'scalar', 'unit': 'cm', 'description': 'Mass-Weighted Average Radius'},
        'mass_avg_velocity': {'type': 'scalar', 'unit': 'cm/s', 'description': 'Mass-Weighted Average Velocity'},
        'mass_avg_temperature': {'type': 'scalar', 'unit': 'eV', 'description': 'Mass-Weighted Average Ion Temperature'},
        'mass_avg_density': {'type': 'scalar', 'unit': 'g/cc', 'description': 'Mass-Weighted Average Density'},
        'ablation_mass_avg_radius': {'type': 'scalar', 'unit': 'cm', 'description': 'Ablation Region Mass-Weighted Average Radius'},
        'ablation_mass_avg_velocity': {'type': 'scalar', 'unit': 'cm/s', 'description': 'Ablation Region Mass-Weighted Average Velocity'},
        'ablation_mass_avg_temperature': {'type': 'scalar', 'unit': 'eV', 'description': 'Ablation Region Mass-Weighted Average Ion Temperature'},
        'ablation_mass_avg_density': {'type': 'scalar', 'unit': 'g/cc', 'description': 'Ablation Region Mass-Weighted Average Density'},
        'ablation_mass': {'type': 'scalar', 'unit': 'g', 'description': 'Ablation Region Total Mass'},
        'layer_mass': {'type': 'vector', 'unit': 'g', 'description': 'Per-Layer Mean Mass'},
        # new_ablation_boundary = max(ablation_boundary, MIN_BOUNDARY) 派生量
        'new_ablation_boundary': {'type': 'scalar', 'unit': 'dimensionless', 'description': 'Clamped Ablation Boundary Index (lower-bounded)'},
        'new_ablation_boundary_radius': {'type': 'scalar', 'unit': 'cm', 'description': 'Radius at Clamped Ablation Boundary'},
        'new_boundary_ion_temperature': {'type': 'scalar', 'unit': 'eV', 'description': 'Ion Temperature at Clamped Ablation Boundary'},
        'new_ablation_mass': {'type': 'scalar', 'unit': 'g', 'description': 'Total Mass within Clamped Ablation Region'},
        'new_ablation_mass_avg_radius': {'type': 'scalar', 'unit': 'cm', 'description': 'Mass-Weighted Avg Radius (Clamped Ablation)'},
        'new_ablation_mass_avg_velocity': {'type': 'scalar', 'unit': 'cm/s', 'description': 'Mass-Weighted Avg Velocity (Clamped Ablation)'},
        'new_ablation_mass_avg_temperature': {'type': 'scalar', 'unit': 'eV', 'description': 'Mass-Weighted Avg Temperature (Clamped Ablation)'},
        'new_ablation_mass_avg_density': {'type': 'scalar', 'unit': 'g/cc', 'description': 'Mass-Weighted Avg Density (Clamped Ablation)'},
        # ICF 关键时间参数
        'COLLISION_TIME': {'type': 'scalar', 'unit': 'ns', 'description': 'Collision Time'},
        'CONFINEMENT_TIME': {'type': 'scalar', 'unit': 'ns', 'description': 'Confinement Time'},
    }

    def __init__(self, filepath):
        self.filepath = filepath
        self.shot_name = self._extract_shot_name(filepath)
        self.data_info = {}
        self.physical_quantities = {}

    # ── Utility helpers ──────────────────────────────────────────

    def _store_quantity(self, name, data, dtype=None):
        """Store a physical quantity with metadata from PHYSICAL_QUANTITIES_CONFIG."""
        cfg = self.PHYSICAL_QUANTITIES_CONFIG[name]
        data = np.asarray(data)
        if dtype is not None:
            data = data.astype(dtype)
        if cfg['type'] == 'scalar' and data.ndim == 1:
            data = data.reshape(1, -1)
        self.physical_quantities[name] = {
            'data': data,
            'type': cfg['type'],
            'unit': cfg['unit'],
            'description': cfg['description'],
            'shape': data.shape,
        }

    @staticmethod
    def _lookup_at_boundary(field_2d, boundary_indices, n_time=None):
        """Vectorised field_2d[boundary[t], t] with index clamping."""
        if n_time is None:
            n_time = min(field_2d.shape[1], boundary_indices.shape[0])
        else:
            n_time = min(n_time, field_2d.shape[1], boundary_indices.shape[0])
        idx = np.clip(boundary_indices[:n_time].astype(np.int64),
                      0, field_2d.shape[0] - 1)
        return field_2d[idx, np.arange(n_time)].astype(np.float32), n_time

    def _min_time_steps(self, keys):
        """Minimum time-axis length across the given quantity keys."""
        return min(self.physical_quantities[k]['data'].shape[-1]
                   for k in keys if k in self.physical_quantities)

    def _compute_shell_masses(self, n_time):
        """Per-shell mass m_it, cell-centred velocity v_center, usable n_spatial."""
        R = self.physical_quantities['R']['data']
        XC = self.physical_quantities['XC']['data']
        X = self.physical_quantities['X']['data']
        V = self.physical_quantities['V']['data']

        n_spatial = min(R.shape[0], XC.shape[0], X.shape[0] - 1)

        dx = X[1:n_spatial + 1, :n_time] - X[:n_spatial, :n_time]
        m_it = R[:n_spatial, :n_time] * 4.0 * np.pi * (XC[:n_spatial, :n_time] ** 2) * dx

        if V.shape[0] == XC.shape[0] + 1:
            v_center = 0.5 * (V[:-1, :n_time] + V[1:, :n_time])
        else:
            v_center = V[:, :n_time]

        return m_it, v_center, n_spatial

    @staticmethod
    def _mass_weighted_avg(mass, quantity, mask=None):
        """Mass-weighted average along axis 0, returning (average, total_mass).

        Zero total-mass entries are clamped to 1e-10 to avoid division by zero.
        """
        n = min(mass.shape[0], quantity.shape[0])
        if mask is not None:
            n = min(n, mask.shape[0])
        m = mass[:n] if mask is None else mass[:n] * mask[:n]
        total = np.sum(m, axis=0)
        total[total == 0] = 1e-10
        avg = np.sum(m * quantity[:n], axis=0) / total
        return avg, total

    def _compute_masked_mass_averages(self, m_it, v_center, n_spatial, n_time,
                                      boundary_indices, prefix):
        """Mass-weighted averages of XC, V, TI, R within a boundary-defined region.

        Results are stored as ``{prefix}_mass_avg_radius``, ``…_velocity``,
        ``…_temperature``, ``…_density``, and ``{prefix}_mass``.
        """
        n_time_abl = min(n_time, boundary_indices.shape[0])
        if n_time_abl <= 0:
            return

        i_abl = boundary_indices[:n_time_abl].astype(np.int64)
        mask = (np.arange(n_spatial, dtype=np.int64).reshape(-1, 1)
                <= i_abl.reshape(1, -1))

        XC = self.physical_quantities['XC']['data']
        R = self.physical_quantities['R']['data']

        x_avg, total_mass = self._mass_weighted_avg(
            m_it[:, :n_time_abl], XC[:n_spatial, :n_time_abl], mask)
        self._store_quantity(f'{prefix}_mass_avg_radius', x_avg, np.float32)

        n_v = min(m_it.shape[0], v_center.shape[0])
        v_avg, _ = self._mass_weighted_avg(
            m_it[:n_v, :n_time_abl], v_center[:n_v, :n_time_abl], mask[:n_v])
        self._store_quantity(f'{prefix}_mass_avg_velocity', v_avg, np.float32)

        if 'TI' in self.physical_quantities:
            TI = self.physical_quantities['TI']['data']
            n_ti = min(n_spatial, TI.shape[0])
            t_avg, _ = self._mass_weighted_avg(
                m_it[:n_ti, :n_time_abl], TI[:n_ti, :n_time_abl], mask[:n_ti])
            self._store_quantity(f'{prefix}_mass_avg_temperature', t_avg, np.float32)

        n_rho = min(n_spatial, R.shape[0])
        rho_avg, _ = self._mass_weighted_avg(
            m_it[:n_rho, :n_time_abl], R[:n_rho, :n_time_abl], mask[:n_rho])
        self._store_quantity(f'{prefix}_mass_avg_density', rho_avg, np.float32)

        self._store_quantity(f'{prefix}_mass', total_mass, np.float32)

    # ── File / INP parsing ───────────────────────────────────────

    def _extract_shot_name(self, filepath):
        """从文件路径提取shot名称"""
        fort_file = os.path.basename(filepath)

        if fort_file == "fort.10":
            return "default_shot"
        elif '_' in fort_file and fort_file.startswith('fort_'):
            shot_id = fort_file.split('_')[1].split('.')[0]
            return f"shot_{shot_id}"
        else:
            return os.path.splitext(fort_file)[0]

    def _get_corresponding_inp_file(self):
        """获取对应的inp文件路径"""
        parent_dir = os.path.dirname(self.filepath)
        fort_file = os.path.basename(self.filepath)

        if fort_file == "fort.10":
            inp_file = "inp_0.dat"
        elif '_' in fort_file and fort_file.startswith('fort_'):
            shot_id = fort_file.split('_')[1].split('.')[0]
            inp_file = f"inp_{shot_id}.dat"
        else:
            inp_file = "inp_0.dat"

        return os.path.join(parent_dir, inp_file)

    def _extract_target_from_inp(self):
        """从inp文件提取TARGET数据"""
        inp_path = self._get_corresponding_inp_file()

        if not os.path.exists(inp_path):
            return None

        try:
            with open(inp_path, 'r') as f:
                lines = [line.strip() for line in f.readlines() if line.strip()]

            if len(lines) < 3:
                return None

            target_values = []
            for line in lines[-3:]:
                try:
                    target_values.append(float(line))
                except ValueError:
                    return None

            return np.array(target_values).reshape(3, 1)

        except Exception:
            return None

    # ── Core pipeline ────────────────────────────────────────────

    def read_and_parse(self):
        """读取并解析fort.10文件"""
        if not os.path.exists(self.filepath):
            raise FileNotFoundError(f"文件不存在: {self.filepath}")

        with open(self.filepath, 'r') as f:
            raw_data = [line.strip() for line in f.readlines()]

        total_lines = len(raw_data)
        section1_records = int(raw_data[0])
        section2_start = section1_records * 3 + 2
        section2_records = int(raw_data[section1_records * 3 + 1])
        time_steps = (total_lines - section2_start) // section2_records

        self.data_info = {
            'total_lines': total_lines,
            'section1_records': section1_records,
            'section2_records': section2_records,
            'section2_start': section2_start,
            'time_steps': time_steps,
            'raw_data': raw_data,
        }

        return self.data_info

    def extract_physical_quantities(self):
        """提取物理量数据"""
        if not self.data_info:
            raise ValueError("请先调用read_and_parse()方法")

        raw_data = self.data_info['raw_data']
        section2_start = self.data_info['section2_start']
        section2_records = self.data_info['section2_records']
        time_steps = self.data_info['time_steps']

        # section2 is a flat token list: one token per line (either a variable
        # name or a numeric value).  Reshaping to (time_steps, section2_records)
        # then transposing gives data_array[row, time] = token, where each row
        # corresponds to a fixed variable slot that repeats across all time steps.
        section2_data = raw_data[section2_start:]
        data_array = np.reshape(section2_data, (time_steps, section2_records)).T

        for qty_name in self.BASE_QUANTITY_NAMES:
            cfg = self.PHYSICAL_QUANTITIES_CONFIG[qty_name]
            indices = np.where(data_array == qty_name)[0]
            if len(indices) == 0:
                continue
            if cfg['type'] == 'scalar':
                data = data_array[indices[0], 2:].astype(float).reshape(1, -1)
            else:
                data = data_array[indices, 2:].astype(float)
            self._store_quantity(qty_name, data)

        target_data = self._extract_target_from_inp()
        if target_data is not None:
            self._store_quantity('TARGET', target_data)

        # Release the raw string list; it is no longer needed after parsing.
        self.data_info.pop('raw_data', None)

        return self.physical_quantities

    # ── Derived quantities ───────────────────────────────────────

    def compute_derived_quantities(self):
        """计算派生物理量"""
        required = ['XC', 'V', 'R', 'TIME']
        if not all(qty in self.physical_quantities for qty in required):
            return

        self._compute_unit_conversions()
        self._compute_fuel_region_means()
        self._compute_ablation_boundary_quantities()

        if not all(k in self.physical_quantities for k in ['R', 'XC', 'X', 'V']):
            return
        n_time = self._min_time_steps(['R', 'XC', 'X', 'TIME', 'V'])
        if n_time <= 1:
            return
        X = self.physical_quantities['X']['data']
        if X.shape[0] < 2:
            return

        m_it, v_center, n_spatial = self._compute_shell_masses(n_time)
        if n_spatial <= 0:
            return

        self._compute_mass_weighted_quantities(m_it, v_center, n_spatial, n_time)
        self._compute_new_ablation_quantities(m_it, v_center, n_spatial, n_time)

    def _compute_unit_conversions(self):
        if 'XC' in self.physical_quantities:
            self._store_quantity(
                'XC_um', self.physical_quantities['XC']['data'] * 1e4)

    def _compute_fuel_region_means(self):
        V = self.physical_quantities['V']['data']
        R = self.physical_quantities['R']['data']
        gas = self.GAS_BOUNDARY
        fuel = self.FUEL_BOUNDARY

        if V.shape[0] <= fuel or R.shape[0] <= fuel:
            return

        v_fuel = V[gas:fuel, :]
        v_filtered = np.where(v_fuel <= 0, v_fuel, 0)
        self._store_quantity('V_mean', np.mean(v_filtered, axis=0))

        rho_fuel = R[fuel - 119:fuel, :]
        self._store_quantity('RHO_mean', np.mean(rho_fuel, axis=0))

        if 'TI' in self.physical_quantities:
            ti_fuel = self.physical_quantities['TI']['data'][fuel - 119:fuel, :]
            self._store_quantity('TI_mean', np.mean(ti_fuel, axis=0))

    def _compute_ablation_boundary_quantities(self, ablation_threshold=100.0):
        if not all(k in self.physical_quantities for k in ['V', 'XC', 'TIME']):
            return

        V = self.physical_quantities['V']['data']
        XC = self.physical_quantities['XC']['data']

        n_time = self._min_time_steps(['V', 'XC', 'TIME'])
        n_spatial = min(V.shape[0], XC.shape[0])
        if n_time <= 0 or n_spatial <= 0:
            return

        # Vectorised: find highest spatial index where velocity < threshold
        v_below = V[:n_spatial, :n_time] < ablation_threshold
        has_below = np.any(v_below, axis=0)
        last_true_rev = np.argmax(v_below[::-1, :], axis=0)
        i_ablation = np.where(
            has_below, n_spatial - 1 - last_true_rev, 0
        ).astype(np.int32)

        self._store_quantity('ablation_boundary', i_ablation, np.float32)

        if 'TI' in self.physical_quantities:
            TI = self.physical_quantities['TI']['data']
            bnd_ti, _ = self._lookup_at_boundary(TI, i_ablation, n_time)
            self._store_quantity('boundary_ion_temperature', bnd_ti)

        bnd_r, _ = self._lookup_at_boundary(XC, i_ablation, n_time)
        self._store_quantity('ablation_boundary_radius', bnd_r)

    def _compute_mass_weighted_quantities(self, m_it, v_center, n_spatial, n_time):
        XC = self.physical_quantities['XC']['data']
        R = self.physical_quantities['R']['data']

        x_avg, _ = self._mass_weighted_avg(m_it, XC[:n_spatial, :n_time])
        self._store_quantity('mass_avg_radius', x_avg, np.float32)

        n_v = min(n_spatial, v_center.shape[0])
        v_avg, _ = self._mass_weighted_avg(m_it[:n_v], v_center[:n_v, :n_time])
        self._store_quantity('mass_avg_velocity', v_avg, np.float32)

        if 'TI' in self.physical_quantities:
            TI = self.physical_quantities['TI']['data']
            n_ti = min(n_spatial, TI.shape[0])
            t_avg, _ = self._mass_weighted_avg(m_it[:n_ti], TI[:n_ti, :n_time])
            self._store_quantity('mass_avg_temperature', t_avg, np.float32)

        n_rho = min(n_spatial, R.shape[0])
        rho_avg, _ = self._mass_weighted_avg(m_it[:n_rho], R[:n_rho, :n_time])
        self._store_quantity('mass_avg_density', rho_avg, np.float32)

        self._store_quantity('layer_mass', np.mean(m_it, axis=1), np.float32)

        if 'ablation_boundary' in self.physical_quantities:
            i_abl = self.physical_quantities['ablation_boundary']['data'].flatten()
            self._compute_masked_mass_averages(
                m_it, v_center, n_spatial, n_time, i_abl, 'ablation')

    def _compute_new_ablation_quantities(self, m_it, v_center, n_spatial, n_time,
                                         min_boundary=160):
        if 'ablation_boundary' not in self.physical_quantities:
            return

        abl_raw = self.physical_quantities['ablation_boundary']['data'].flatten()
        new_abl = np.maximum(abl_raw, float(min_boundary))
        self._store_quantity('new_ablation_boundary', new_abl, np.float32)

        XC = self.physical_quantities['XC']['data']
        bnd_r, _ = self._lookup_at_boundary(XC, new_abl, n_time)
        self._store_quantity('new_ablation_boundary_radius', bnd_r)

        if 'TI' in self.physical_quantities:
            TI = self.physical_quantities['TI']['data']
            bnd_ti, _ = self._lookup_at_boundary(TI, new_abl, n_time)
            self._store_quantity('new_boundary_ion_temperature', bnd_ti)

        self._compute_masked_mass_averages(
            m_it, v_center, n_spatial, n_time, new_abl, 'new_ablation')

    # ── ICF time parameters ──────────────────────────────────────

    def compute_icf_time_parameters(self) -> dict:
        """
        计算ICF关键时间参数：对撞时刻和约束时间

        对撞时刻：燃料平均速度从负变正（或接近零）的时刻，表示两壳层相遇
        约束时间：燃料密度保持在峰值一定比例以上的持续时间

        Returns:
        --------
        dict: 包含 collision_time 和 confinement_time (单位: ns)
        """
        required = ['TIME', 'V_mean', 'RHO_mean']
        if not all(qty in self.physical_quantities for qty in required):
            logger.warning(f"缺少计算ICF时间参数所需的物理量: {required}")
            return None

        time_ns = self.physical_quantities['TIME']['data'].flatten() * 1e9
        v_mean = self.physical_quantities['V_mean']['data'].flatten()
        rho_mean = self.physical_quantities['RHO_mean']['data'].flatten()

        # === 计算对撞时刻 ===
        collision_time = None
        for i in range(len(v_mean) - 2, -1, -1):
            if v_mean[i] < 0 and v_mean[i + 1] >= 0:
                t0, t1 = time_ns[i], time_ns[i + 1]
                v0, v1 = v_mean[i], v_mean[i + 1]
                collision_time = t0 - v0 * (t1 - t0) / (v1 - v0)
                break

        if collision_time is None:
            collision_time = time_ns[np.argmin(np.abs(v_mean))]

        # === 计算约束时间 ===
        rho_threshold = np.max(rho_mean) * 0.5
        above = rho_mean >= rho_threshold
        if np.any(above):
            idx = np.where(above)[0]
            confinement_time = time_ns[idx[-1]] - time_ns[idx[0]]
        else:
            confinement_time = 0.0

        self._store_quantity('COLLISION_TIME', np.array([collision_time]))
        self._store_quantity('CONFINEMENT_TIME', np.array([confinement_time]))

        return {
            'collision_time': collision_time,
            'confinement_time': confinement_time,
        }


def _parse_one_file(filepath: str) -> dict:
    """Top-level helper so ProcessPoolExecutor can pickle it.

    Returns a lightweight dict instead of the full reader object so that
    IPC serialisation only transfers the final numpy arrays, not the raw
    string buffer or any other transient state.
    """
    reader = Fort10Reader(filepath)
    reader.read_and_parse()
    reader.extract_physical_quantities()
    reader.compute_derived_quantities()
    reader.compute_icf_time_parameters()
    return {
        'shot_name': reader.shot_name,
        'filepath': reader.filepath,
        'data_info': {k: v for k, v in reader.data_info.items() if k != 'raw_data'},
        'physical_quantities': reader.physical_quantities,
    }


class Fort10Database:
    """HDF5数据库管理器"""

    def __init__(self, database_path: str):
        self.database_path = database_path
        os.makedirs(os.path.dirname(os.path.abspath(database_path)), exist_ok=True)

    def save_shot(self, reader_or_dict):
        """Save a single shot to the database using v2 schema.

        Key changes from v1:
        - ``metadata/`` → ``schema/`` with v2 version
        - No ``physical_quantities/`` sub-group — datasets go flat under the shot
        - No ``info/`` sub-group — metadata goes into shot attrs
        - TIME converted from s → ns (×1e9)
        - LPOWER converted from erg/s → TW (×1e-19)
        - Scalar time-series squeezed from (1, T) → (T,)
        - TARGET squeezed from (3, 1) → (3,)
        """
        if isinstance(reader_or_dict, Fort10Reader):
            shot_name = reader_or_dict.shot_name
            filepath = reader_or_dict.filepath
            data_info = reader_or_dict.data_info
            physical_quantities = reader_or_dict.physical_quantities
        else:
            shot_name = reader_or_dict['shot_name']
            filepath = reader_or_dict['filepath']
            data_info = reader_or_dict['data_info']
            physical_quantities = reader_or_dict['physical_quantities']

        if not physical_quantities:
            raise ValueError("没有可保存的数据")

        from src.co4icf.pipeline.schema import (
            SCHEMA_VERSION, QUANTITY_DEFS, _apply_shape, _apply_unit_conversion,
        )

        with h5py.File(self.database_path, 'a') as f:
            # ── Write schema/ group (v2) — once ──────────────────────
            if 'schema' not in f:
                schema_grp = f.create_group('schema')
                schema_grp.attrs['version'] = SCHEMA_VERSION

                for qname, qdef in QUANTITY_DEFS.items():
                    q_grp = schema_grp.create_group(qname)
                    q_grp.attrs['type'] = qdef.shape_rule.value
                    q_grp.attrs['unit'] = qdef.unit
                    q_grp.attrs['description'] = qdef.description
                    if qdef.native_unit:
                        q_grp.attrs['native_unit'] = qdef.native_unit
                        q_grp.attrs['conversion_factor'] = qdef.conversion_factor

                f.attrs['schema_version'] = SCHEMA_VERSION

            # ── Shots ────────────────────────────────────────────────
            if 'shots' not in f:
                shots_group = f.create_group('shots')
            else:
                shots_group = f['shots']

            if shot_name in shots_group:
                del shots_group[shot_name]

            shot_group = shots_group.create_group(shot_name)

            # Shot-level attrs (previously in info/ sub-group)
            shot_group.attrs['source_file'] = filepath
            shot_group.attrs['shot_name'] = shot_name
            shot_group.attrs['time_steps'] = data_info.get('time_steps', 0)

            if 'COLLISION_TIME' in physical_quantities:
                ct_data = physical_quantities['COLLISION_TIME']['data']
                if hasattr(ct_data, 'size') and ct_data.size > 0:
                    shot_group.attrs['collision_time_ns'] = float(ct_data.flatten()[0])

            if 'CONFINEMENT_TIME' in physical_quantities:
                cf_data = physical_quantities['CONFINEMENT_TIME']['data']
                if hasattr(cf_data, 'size') and cf_data.size > 0:
                    shot_group.attrs['confinement_time_ns'] = float(cf_data.flatten()[0])

            # ── Write datasets flat under shot group ─────────────────
            for qty_name, qty_info in physical_quantities.items():
                data = np.asarray(qty_info['data'])
                qdef = QUANTITY_DEFS.get(qty_name)

                # Apply unit conversion (s→ns, erg/s→TW) and shape fixup
                if qdef is not None:
                    data = _apply_unit_conversion(data, qdef)
                    data = _apply_shape(data, qdef.shape_rule)
                    if data.dtype != np.float32:
                        data = data.astype(np.float32)

                dataset = shot_group.create_dataset(
                    qty_name,
                    data=data,
                    compression='gzip',
                    compression_opts=6,
                )

                # Write attrs — prefer v2 schema definition
                if qdef is not None:
                    dataset.attrs['unit'] = qdef.unit
                    dataset.attrs['description'] = qdef.description
                    if qdef.native_unit:
                        dataset.attrs['native_unit'] = qdef.native_unit
                        dataset.attrs['conversion_factor'] = qdef.conversion_factor
                else:
                    dataset.attrs['type'] = qty_info['type']
                    dataset.attrs['unit'] = qty_info['unit']
                    dataset.attrs['description'] = qty_info['description']

    def process_directory(self, input_dir, max_workers: int | None = None,
                          max_inflight: int | None = None):
        """处理目录中的所有fort*.10文件（多进程并行）。

        Parameters
        ----------
        max_workers:
            Worker 进程数，默认由 ProcessPoolExecutor 自动决定。
        max_inflight:
            同时在飞（已提交但未写入 HDF5）的 future 上限，用于控制主进程
            的内存峰值。默认为 max_workers * 2。
        """
        fort10_files = glob.glob(os.path.join(input_dir, "fort*.10"))

        if not fort10_files:
            logger.warning(f"在 {input_dir} 中未找到fort*.10文件")
            return

        logger.info(f"找到 {len(fort10_files)} 个fort*.10文件")

        processed = 0
        failed = 0

        # Parse files in parallel; HDF5 writes are serialised in the main process.
        # We cap the number of in-flight futures so that completed results (which
        # have already been pickled back from worker processes) do not pile up in
        # the main process before being written and released.
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            _max_workers = executor._max_workers  # actual worker count
            _max_inflight = max_inflight if max_inflight is not None else _max_workers * 2

            pending: dict = {}   # future -> filepath
            file_iter = iter(fort10_files)

            with tqdm(total=len(fort10_files), desc="处理文件", ncols=100) as pbar:
                # Seed the initial batch
                for path in file_iter:
                    if len(pending) >= _max_inflight:
                        break
                    pending[executor.submit(_parse_one_file, path)] = path

                while pending:
                    # Wait for any one future to complete
                    done_future = next(as_completed(pending))
                    fort10_path = pending.pop(done_future)

                    try:
                        result = done_future.result()
                        self.save_shot(result)
                        # Explicitly delete to free the numpy arrays immediately
                        del result
                        processed += 1
                    except Exception as e:
                        logger.error(
                            f"处理文件 {os.path.basename(fort10_path)} 失败: {e}"
                        )
                        failed += 1
                    finally:
                        pbar.update(1)

                    # Submit next file to keep workers busy
                    for path in file_iter:
                        pending[executor.submit(_parse_one_file, path)] = path
                        break

        logger.warning(f"处理完成: 成功 {processed}, 失败 {failed}")
        self._print_database_info(processed_count=processed)

    def _print_database_info(self, processed_count=None):
        if not os.path.exists(self.database_path):
            return

        if processed_count is not None:
            shot_count = processed_count
        else:
            with h5py.File(self.database_path, 'r') as f:
                shot_count = len(f['shots'].keys()) if 'shots' in f else 0

        logger.warning(f"数据库信息:"
                    f"\n  路径: {self.database_path}"
                    f"\n  大小: {os.path.getsize(self.database_path) / 1024**2:.2f} MB"
                    f"\n  包含shots: {shot_count} 个")


def fort10_reader():
    parser = argparse.ArgumentParser(
        prog="icf-fort10-reader",
        description="Build an HDF5 database from fort*.10 simulation output files.",
    )
    parser.add_argument(
        "--input-dir", required=True,
        help="Directory containing fort*.10 files.",
    )
    parser.add_argument(
        "--output-h5", required=True,
        help="Absolute path for the output HDF5 file.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s")
    database = Fort10Database(database_path=args.output_h5)
    database.process_directory(args.input_dir)


if __name__ == "__main__":
    fort10_reader()
