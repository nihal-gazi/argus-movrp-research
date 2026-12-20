"""
mdvrp_simulator.py -- Lightweight Standalone Causal Physics, True Adaptive ALNS,
Pre-Flight ETA Predictor & Resumable Sharded Dataset Builder.

Engineered for both local high-efficiency CPU runs (e.g. Ryzen 7 5825U 8C/16T 16GB)
and Google Colab:
  - Worker processes ONLY import stdlib + numpy (torch is lazy-imported strictly in the
    parent process for shard/bundle I/O), cutting per-worker RAM by ~5x (~50 MB vs ~400 MB)
    and slashing Windows/Linux `spawn` startup overhead.
  - Auto-detects cgroup quotas (Linux/Colab), affinity masks, logical cores, and free RAM.
  - Writes atomic checkpoints (`shards/`) and pickle-free `.pt` bundles compatible with
    Exp 29 (`ARGUS-Global` EdgeCloudMOVRPDataset) and `auto-MOVRP` causal physics.
"""

import os
import time
import math
import glob
import json
import multiprocessing as mp
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple

# Pin BLAS/OpenMP libraries to 1 thread per process BEFORE numpy initializes threadpools
for _env_k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_k, "1")

import numpy as np


# ==============================================================================
# 0. STANDARDIZED PRESETS (SINGLE SOURCE OF TRUTH)
# ==============================================================================

PRESET_PLANS: Dict[str, Dict[str, Any]] = {
    "SMOKE_TEST_MINI": {
        "scales": [12, 20, 32, 50, 75, 100],
        "train_counts": {12: 4, 20: 4, 32: 4, 50: 4, 75: 2, 100: 2},
        "val_counts":   {12: 2, 20: 2, 32: 2, 50: 2, 75: 1, 100: 1},
        "test_counts":  {12: 2, 20: 2, 32: 2, 50: 2, 75: 1, 100: 1},
        "train_iters":  {12: 20, 20: 20, 32: 20, 50: 20, 75: 20, 100: 20},
        "test_checkpoints": (0, 10, 20),
        "ood_clustered_counts": {32: 2, 50: 2},
    },
    "MDVRP_6K": {
        "scales": [12, 20, 32, 50, 75, 100],
        "train_counts": {12: 1000, 20: 1000, 32: 1500, 50: 1000, 75: 800, 100: 500},
        "val_counts":   {12: 100,  20: 100,  32: 100,  50: 100,  75: 100, 100: 50},
        "test_counts":  {12: 100,  20: 100,  32: 100,  50: 100,  75: 100, 100: 50},
        "train_iters":  {12: 300, 20: 300, 32: 300, 50: 250, 75: 200, 100: 200},
        "test_checkpoints": (0, 50, 200, 300, 500),
        "ood_clustered_counts": {32: 50, 50: 50},
    },
    "MDVRP_10K": {
        "scales": [12, 20, 32, 50, 75, 100],
        "train_counts": {12: 2000, 20: 2000, 32: 2500, 50: 1500, 75: 1200, 100: 800},
        "val_counts":   {12: 100,  20: 100,  32: 100,  50: 100,  75: 100,  100: 100},
        "test_counts":  {12: 100,  20: 100,  32: 100,  50: 100,  75: 100,  100: 100},
        "train_iters":  {12: 500, 20: 500, 32: 500, 50: 300, 75: 300, 100: 300},
        "test_checkpoints": (0, 50, 200, 300, 500),
        "ood_clustered_counts": {32: 100, 50: 100},
    },
    "MDVRP_15K": {
        "scales": [12, 20, 32, 50, 75, 100],
        "train_counts": {12: 2500, 20: 2500, 32: 4000, 50: 2500, 75: 2000, 100: 1500},
        "val_counts":   {12: 150,  20: 150,  32: 200,  50: 150,  75: 100,  100: 100},
        "test_counts":  {12: 150,  20: 150,  32: 200,  50: 150,  75: 100,  100: 100},
        "train_iters":  {12: 500, 20: 500, 32: 500, 50: 400, 75: 350, 100: 300},
        "test_checkpoints": (0, 50, 200, 300, 500),
        "ood_clustered_counts": {32: 100, 50: 100},
    },
}

# Backward-compatible aliases for preset names used before the IEEE restructure.
LEGACY_PRESET_ALIASES: Dict[str, str] = {
    "ELSEVIER_6K_FAST": "MDVRP_6K",
    "ELSEVIER_10K_STANDARD": "MDVRP_10K",
    "ELSEVIER_15K_MAX": "MDVRP_15K",
}
for _old, _new in LEGACY_PRESET_ALIASES.items():
    PRESET_PLANS[_old] = PRESET_PLANS[_new]


# ==============================================================================
# 1. RESOURCE AUTO-DETECTION (CGROUP v1/v2 + WINDOWS/LINUX RAM + SAFE WORKERS)
# ==============================================================================

def _read_text_safe(path: str) -> Optional[str]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except Exception:
        return None


def _get_windows_memory_gb() -> Optional[Tuple[float, float]]:
    """Queries Win32 GlobalMemoryStatusEx without needing psutil."""
    if os.name != "nt":
        return None
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(stat)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            gib = float(1024 ** 3)
            return stat.ullTotalPhys / gib, stat.ullAvailPhys / gib
    except Exception:
        pass
    return None


def detect_compute_resources(
    mem_per_worker_gb: float = 0.14,
    reserve_ram_gb: float = 1.25,
    headroom_threads: int = 2,
) -> Dict[str, Any]:
    """
    Detects true usable CPU cores (respecting Linux cgroup v1/v2 quotas, affinity, and Windows
    logical CPUs) and available system RAM. Because workers do NOT import torch, each worker
    needs only ~0.06-0.14 GB RAM.
    """
    logical_cpus = os.cpu_count() or 1
    affinity_cpus = logical_cpus
    if hasattr(os, "sched_getaffinity"):
        try:
            affinity_cpus = max(1, len(os.sched_getaffinity(0)))
        except Exception:
            pass

    cgroup_cpus = float(logical_cpus)
    cg2 = _read_text_safe("/sys/fs/cgroup/cpu.max")
    if cg2:
        parts = cg2.split()
        if len(parts) == 2 and parts[0] != "max":
            try:
                quota, period = float(parts[0]), float(parts[1])
                if quota > 0 and period > 0:
                    cgroup_cpus = quota / period
            except Exception:
                pass
    else:
        q_txt = _read_text_safe("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
        p_txt = _read_text_safe("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
        if q_txt and p_txt:
            try:
                quota, period = float(q_txt), float(p_txt)
                if quota > 0 and period > 0:
                    cgroup_cpus = quota / period
            except Exception:
                pass

    effective_cores = max(1, int(math.floor(min(logical_cpus, affinity_cpus, cgroup_cpus) + 1e-6)))
    cpu_target = max(1, effective_cores - headroom_threads) if effective_cores >= 8 else effective_cores

    avail_ram_gb = 8.0
    total_ram_gb = 8.0
    meminfo = _read_text_safe("/proc/meminfo")
    if meminfo:
        kv = {}
        for line in meminfo.splitlines():
            if ":" in line:
                k, rest = line.split(":", 1)
                tok = rest.strip().split()[0]
                if tok.isdigit():
                    kv[k] = float(tok) / (1024.0 * 1024.0)
        total_ram_gb = kv.get("MemTotal", total_ram_gb)
        avail_ram_gb = kv.get("MemAvailable", kv.get("MemFree", total_ram_gb * 0.75))
    else:
        win_mem = _get_windows_memory_gb()
        if win_mem is not None:
            total_ram_gb, avail_ram_gb = win_mem
        else:
            try:
                import psutil  # type: ignore
                vm = psutil.virtual_memory()
                total_ram_gb = vm.total / (1024.0 ** 3)
                avail_ram_gb = vm.available / (1024.0 ** 3)
            except Exception:
                pass

    usable_ram = max(0.3, avail_ram_gb - reserve_ram_gb)
    ram_limited_workers = max(1, int(usable_ram / max(0.05, mem_per_worker_gb)))
    recommended_workers = max(1, min(cpu_target, ram_limited_workers))

    gpu_avail = False
    gpu_name = "None"
    try:
        import torch
        gpu_avail = bool(torch.cuda.is_available())
        if gpu_avail:
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass

    return {
        "logical_cpus": int(logical_cpus),
        "affinity_cpus": int(affinity_cpus),
        "cgroup_cpus": float(round(cgroup_cpus, 2)),
        "effective_cores": int(effective_cores),
        "total_ram_gb": float(round(total_ram_gb, 2)),
        "avail_ram_gb": float(round(avail_ram_gb, 2)),
        "recommended_workers": int(recommended_workers),
        "gpu_available": gpu_avail,
        "gpu_name": gpu_name,
    }


# ==============================================================================
# 2. CLEAN UNIFIED CAUSAL PHYSICS & MOVRP INSTANCE
# ==============================================================================

@dataclass(frozen=True)
class DroneConfig:
    max_payload_kg: float = 2.5
    battery_capacity_wh: float = 160.0
    drone_mass_empty_kg: float = 5.0
    cruise_speed: float = 15.0
    takeoff_speed: float = 5.0
    landing_speed: float = 3.0
    cruise_altitude_m: float = 50.0
    launch_time_sec: float = 10.0
    recovery_time_sec: float = 15.0
    service_time_sec: float = 30.0
    gravity_m_s2: float = 9.81
    air_density_kg_m3: float = 1.225
    rotor_disc_area_m2: float = 0.2827
    drag_coefficient: float = 0.3
    frontal_area_m2: float = 0.09
    induced_power_factor: float = 1.15
    profile_power_ratio: float = 0.05


@dataclass(frozen=True)
class TruckConfig:
    max_payload_kg: float = 500.0
    average_speed: float = 10.0
    circuity_factor: float = 1.25
    manual_service_time_sec: float = 60.0


def compute_hover_power_w(payload_kg: float, config: DroneConfig = DroneConfig()) -> float:
    total_mass = config.drone_mass_empty_kg + max(0.0, float(payload_kg))
    weight_n = total_mass * config.gravity_m_s2
    v_i = math.sqrt(weight_n / (2.0 * config.air_density_kg_m3 * config.rotor_disc_area_m2))
    p_induced = config.induced_power_factor * weight_n * v_i
    p_profile = config.profile_power_ratio * p_induced
    return float(p_induced + p_profile)


def compute_cruise_power_w(payload_kg: float, config: DroneConfig = DroneConfig()) -> float:
    p_hover = compute_hover_power_w(payload_kg, config)
    p_parasite = (
        0.5
        * config.air_density_kg_m3
        * config.frontal_area_m2
        * config.drag_coefficient
        * (config.cruise_speed ** 3)
    )
    return float(p_hover * 0.85 + p_parasite)


def calculate_leg_flight(
    distance_m: float,
    payload_kg: float,
    hover_time_sec: float = 0.0,
    config: DroneConfig = DroneConfig(),
) -> Tuple[float, float]:
    t_climb = config.cruise_altitude_m / max(1e-3, config.takeoff_speed)
    t_descent = config.cruise_altitude_m / max(1e-3, config.landing_speed)
    t_cruise = float(distance_m) / max(1e-3, config.cruise_speed)
    flight_time_sec = float(t_climb + t_cruise + t_descent)
    p_cruise = compute_cruise_power_w(payload_kg, config)
    p_hover = compute_hover_power_w(payload_kg, config)
    energy_wh = ((flight_time_sec * p_cruise) + (max(0.0, float(hover_time_sec)) * p_hover)) / 3600.0
    return flight_time_sec, float(energy_wh)


@dataclass
class MOVRPInstance:
    name: str
    num_nodes: int
    coords: np.ndarray
    demands_kg: np.ndarray
    drone_eligible: np.ndarray
    truck_travel_matrix: Optional[np.ndarray] = None
    drone_travel_matrix: Optional[np.ndarray] = None
    depot_idx: int = 0
    end_depot_idx: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.coords = np.asarray(self.coords, dtype=np.float32)
        self.demands_kg = np.asarray(self.demands_kg, dtype=np.float32)
        self.drone_eligible = np.asarray(self.drone_eligible, dtype=bool)
        if self.end_depot_idx is None:
            self.end_depot_idx = self.num_nodes - 1
        if self.truck_travel_matrix is None or self.drone_travel_matrix is None:
            self.recompute_matrices()

    def recompute_matrices(self, truck_speed: float = 10.0, drone_speed: float = 15.0, circuity: float = 1.25):
        diff = self.coords[:, None, :] - self.coords[None, :, :]
        dists = np.sqrt((diff * diff).sum(axis=-1))
        self.truck_travel_matrix = ((dists * circuity) / max(1e-3, truck_speed)).astype(np.float32)
        self.drone_travel_matrix = (dists / max(1e-3, drone_speed)).astype(np.float32)
        self._dist_list = dists.astype(np.float64).tolist()
        depots = {int(self.depot_idx), int(self.end_depot_idx)}
        self._customer_indices = [i for i in range(self.num_nodes) if i not in depots]
        self._customer_set = frozenset(self._customer_indices)

    def get_dist_list(self) -> List[List[float]]:
        dl = getattr(self, "_dist_list", None)
        if dl is None:
            diff = self.coords.astype(np.float64)[:, None, :] - self.coords.astype(np.float64)[None, :, :]
            dl = np.sqrt((diff * diff).sum(axis=-1)).tolist()
            self._dist_list = dl
        return dl

    def get_customer_set(self) -> frozenset:
        cs = getattr(self, "_customer_set", None)
        if cs is None:
            cs = frozenset(self.customer_indices)
            self._customer_set = cs
        return cs

    def get_drone_aero_lists(self, drone_cfg: DroneConfig):
        cached_cfg = getattr(self, "_aero_cfg", None)
        if cached_cfg is drone_cfg or (cached_cfg is not None and cached_cfg == drone_cfg):
            return self._aero_tables
        p_h0 = compute_hover_power_w(0.0, drone_cfg)
        p_c0 = compute_cruise_power_w(0.0, drone_cfg)
        p_h = [compute_hover_power_w(float(d), drone_cfg) for d in self.demands_kg]
        p_c = [compute_cruise_power_w(float(d), drone_cfg) for d in self.demands_kg]
        self._aero_cfg = drone_cfg
        self._aero_tables = (p_h, p_c, p_h0, p_c0)
        return self._aero_tables

    @property
    def customer_indices(self) -> List[int]:
        ci = getattr(self, "_customer_indices", None)
        if ci is None:
            depots = {int(self.depot_idx), int(self.end_depot_idx)}
            ci = [i for i in range(self.num_nodes) if i not in depots]
            self._customer_indices = ci
        return ci

    @property
    def num_customers(self) -> int:
        return len(self.customer_indices)


def generate_movrp_instance(
    num_nodes: int,
    seed: int,
    distribution: str = "uniform",
) -> MOVRPInstance:
    """
    Canonical MOVRP instance generator.
    - uniform: start ~ U([1000, 4000]^2), end ~ U([6000, 9000]^2),
               customers ~ U([0, 10000]^2), demands ~ U(0.5, 2.5), elig ~ Bern(0.80)
    - clustered: optional 4-cluster Gaussian mix (OOD stress test only; clipped to [200, 9800])
    """
    rng = np.random.default_rng(int(seed))
    N = int(num_nodes)
    coords = np.zeros((N, 2), dtype=np.float32)
    coords[0] = rng.uniform(1000.0, 4000.0, size=2).astype(np.float32)
    coords[N - 1] = rng.uniform(6000.0, 9000.0, size=2).astype(np.float32)

    n_cust = N - 2
    if distribution == "uniform":
        coords[1 : N - 1] = rng.uniform(0.0, 10000.0, size=(n_cust, 2)).astype(np.float32)
    elif distribution == "clustered":
        centers = rng.uniform(1500.0, 8500.0, size=(4, 2))
        c_idx = rng.integers(0, 4, size=n_cust)
        pts = centers[c_idx] + rng.normal(0.0, 650.0, size=(n_cust, 2))
        coords[1 : N - 1] = np.clip(pts, 200.0, 9800.0).astype(np.float32)
    else:
        raise ValueError(f"Unsupported distribution: {distribution!r}")

    demands = np.zeros(N, dtype=np.float32)
    demands[1 : N - 1] = rng.uniform(0.5, 2.5, size=n_cust).astype(np.float32)

    elig = np.zeros(N, dtype=bool)
    elig[1 : N - 1] = rng.random(size=n_cust) < 0.80

    return MOVRPInstance(
        name=f"{distribution}_n{N}_{seed}",
        num_nodes=N,
        coords=coords,
        demands_kg=demands,
        drone_eligible=elig,
        depot_idx=0,
        end_depot_idx=N - 1,
        metadata={"seed": int(seed), "distribution": distribution},
    )


@dataclass
class ScheduledSortie:
    drone_id: int
    cust_id: int
    launch_id: int
    rend_id: int
    l_idx: int
    r_idx: int
    t_launch_sec: float
    t_cust_arr_sec: float
    t_rend_arr_sec: float
    t_dock_sec: float
    hover_sec: float
    flight_time_sec: float
    energy_wh: float


def evaluate_schedule(
    instance: MOVRPInstance,
    truck_tour: List[int],
    raw_sorties: List[Dict[str, int]],
    num_drones: int = 3,
    drone_cfg: DroneConfig = DroneConfig(),
    truck_cfg: TruckConfig = TruckConfig(),
    algo_name: str = "Evaluated Schedule",
    require_full_coverage: bool = True,
    fast_eval: bool = False,
) -> Dict[str, Any]:
    """Causal discrete-event simulator enforcing battery + hover burn + K-drone FIFO slots."""
    dist = instance.get_dist_list()
    demands = instance.demands_kg
    eligible = instance.drone_eligible
    depot_idx = int(instance.depot_idx)
    end_depot_idx = int(instance.end_depot_idx)

    if len(truck_tour) < 2 or truck_tour[0] != depot_idx or truck_tour[-1] != end_depot_idx:
        if fast_eval:
            return {"is_feasible": False, "makespan_sec": 1e9}
        return {"algorithm": algo_name, "is_feasible": False, "failure_reason": "INVALID_DEPOTS", "makespan_sec": 1e9, "makespan_min": 1e9 / 60.0, "truck_tour": list(truck_tour), "drone_sorties": []}

    required_custs = instance.get_customer_set()
    truck_custs = truck_tour[1:-1]
    sortie_custs = [int(s["cust_id"]) for s in raw_sorties]

    if len(truck_custs) != len(set(truck_custs)) or len(sortie_custs) != len(set(sortie_custs)):
        if fast_eval:
            return {"is_feasible": False, "makespan_sec": 1e9}
        return {"algorithm": algo_name, "is_feasible": False, "failure_reason": "DUPLICATE_CUSTOMER", "makespan_sec": 1e9, "makespan_min": 1e9 / 60.0, "truck_tour": list(truck_tour), "drone_sorties": []}

    if set(truck_custs) & set(sortie_custs):
        if fast_eval:
            return {"is_feasible": False, "makespan_sec": 1e9}
        return {"algorithm": algo_name, "is_feasible": False, "failure_reason": "CUSTOMER_SERVED_TWICE", "makespan_sec": 1e9, "makespan_min": 1e9 / 60.0, "truck_tour": list(truck_tour), "drone_sorties": []}

    covered = set(truck_custs) | set(sortie_custs)
    if require_full_coverage and covered != required_custs:
        if fast_eval:
            return {"is_feasible": False, "makespan_sec": 1e9}
        return {"algorithm": algo_name, "is_feasible": False, "failure_reason": "INCOMPLETE_COVERAGE", "makespan_sec": 1e9, "makespan_min": 1e9 / 60.0, "truck_tour": list(truck_tour), "drone_sorties": []}

    resolved = []
    if raw_sorties:
        n_stops_init = len(truck_tour)
        pos_of: Optional[Dict[int, int]] = None
        for s in raw_sorties:
            c = int(s["cust_id"])
            l_id = int(s["launch_id"])
            r_id = int(s["rend_id"])
            if not bool(eligible[c]) or float(demands[c]) > drone_cfg.max_payload_kg:
                if fast_eval:
                    return {"is_feasible": False, "makespan_sec": 1e9}
                return {"algorithm": algo_name, "is_feasible": False, "failure_reason": f"INELIGIBLE_{c}", "makespan_sec": 1e9, "makespan_min": 1e9 / 60.0, "truck_tour": list(truck_tour), "drone_sorties": []}
            l_idx = s["l_idx"] if "l_idx" in s else -1
            r_idx = s["r_idx"] if "r_idx" in s else -1
            if l_idx < 0 or r_idx <= l_idx:
                if pos_of is None:
                    pos_of = {}
                    for tidx, tnode in enumerate(truck_tour):
                        if tnode not in pos_of:
                            pos_of[tnode] = tidx
                l_idx = 0 if (l_id == depot_idx and depot_idx == end_depot_idx) else pos_of.get(l_id, -1)
                if r_id == end_depot_idx:
                    r_idx = n_stops_init - 1 if (truck_tour[-1] == end_depot_idx and n_stops_init - 1 > l_idx) else -1
                else:
                    r_idx = pos_of.get(r_id, -1)
            if l_idx == -1 or r_idx == -1 or l_idx >= r_idx:
                if fast_eval:
                    return {"is_feasible": False, "makespan_sec": 1e9}
                return {"algorithm": algo_name, "is_feasible": False, "failure_reason": f"INVALID_ENDPOINTS_{c}", "makespan_sec": 1e9, "makespan_min": 1e9 / 60.0, "truck_tour": list(truck_tour), "drone_sorties": []}
            resolved.append({"cust_id": c, "launch_id": l_id, "rend_id": r_id, "l_idx": l_idx, "r_idx": r_idx})

    by_launch: Dict[int, List[Dict[str, Any]]] = {}
    by_rend: Dict[int, List[Dict[str, Any]]] = {}
    for s in resolved:
        by_launch.setdefault(s["l_idx"], []).append(s)
        by_rend.setdefault(s["r_idx"], []).append(s)

    docked_drones: List[int] = list(range(num_drones))
    active_by_drone: Dict[int, Dict[str, Any]] = {}
    scheduled_sorties: List[ScheduledSortie] = []

    truck_dist_m = 0.0
    drone_dist_m = 0.0
    curr_time = 0.0

    t_vtol = (drone_cfg.cruise_altitude_m / max(1e-3, drone_cfg.takeoff_speed)) + (
        drone_cfg.cruise_altitude_m / max(1e-3, drone_cfg.landing_speed)
    )
    inv_cruise_v = 1.0 / max(1e-3, drone_cfg.cruise_speed)
    p_hover_list, p_cruise_list, p_hover_0, p_cruise_0 = instance.get_drone_aero_lists(drone_cfg)
    hover_0_wh_per_s = p_hover_0 / 3600.0
    launch_t = drone_cfg.launch_time_sec
    recov_t = drone_cfg.recovery_time_sec
    serv_t = drone_cfg.service_time_sec
    bat_cap = drone_cfg.battery_capacity_wh
    truck_manual = truck_cfg.manual_service_time_sec
    truck_circ = truck_cfg.circuity_factor
    inv_truck_v = 1.0 / max(1e-3, truck_cfg.average_speed)
    n_stops = len(truck_tour)

    for i in range(n_stops):
        if i > 0:
            u_prev, u_curr = truck_tour[i - 1], truck_tour[i]
            leg_d = dist[u_prev][u_curr]
            truck_dist_m += leg_d
            curr_time += (leg_d * truck_circ) * inv_truck_v

        if 0 < i < n_stops - 1:
            curr_time += truck_manual

        if i in by_rend:
            incoming = []
            for s in by_rend[i]:
                d_id = s.get("_assigned_drone", -1)
                if d_id not in active_by_drone:
                    if fast_eval:
                        return {"is_feasible": False, "makespan_sec": 1e9}
                    return {"algorithm": algo_name, "is_feasible": False, "failure_reason": f"UNLAUNCHED_REND_{s['cust_id']}", "makespan_sec": 1e9, "makespan_min": 1e9 / 60.0, "truck_tour": list(truck_tour), "drone_sorties": []}
                incoming.append(active_by_drone[d_id])

            if len(incoming) > 1:
                incoming.sort(key=lambda item: item["t_rend_arr"])
            for info in incoming:
                t_rend_arr = info["t_rend_arr"]
                t_dock_start = curr_time if curr_time >= t_rend_arr else t_rend_arr
                hover_sec = t_dock_start - t_rend_arr if t_dock_start > t_rend_arr else 0.0
                total_wh = info["base_wh"] + hover_sec * hover_0_wh_per_s

                if total_wh > bat_cap + 1e-6:
                    if fast_eval:
                        return {"is_feasible": False, "makespan_sec": 1e9}
                    return {"algorithm": algo_name, "is_feasible": False, "failure_reason": f"BATTERY_{info['cust_id']}", "makespan_sec": 1e9, "makespan_min": 1e9 / 60.0, "truck_tour": list(truck_tour), "drone_sorties": []}

                t_dock = t_dock_start + recov_t
                curr_time = t_dock
                d_id = info["drone_id"]
                del active_by_drone[d_id]
                docked_drones.append(d_id)

                if not fast_eval:
                    scheduled_sorties.append(ScheduledSortie(
                        drone_id=d_id, cust_id=info["cust_id"],
                        launch_id=info["launch_id"], rend_id=info["rend_id"],
                        l_idx=info["l_idx"], r_idx=info["r_idx"],
                        t_launch_sec=info["t_launch"], t_cust_arr_sec=info["t_cust_arr"],
                        t_rend_arr_sec=t_rend_arr, t_dock_sec=t_dock,
                        hover_sec=hover_sec, flight_time_sec=info["flight_time"],
                        energy_wh=total_wh,
                    ))

        if i in by_launch:
            for s in by_launch[i]:
                if not docked_drones:
                    if fast_eval:
                        return {"is_feasible": False, "makespan_sec": 1e9}
                    return {"algorithm": algo_name, "is_feasible": False, "failure_reason": f"CONCURRENCY_{i}", "makespan_sec": 1e9, "makespan_min": 1e9 / 60.0, "truck_tour": list(truck_tour), "drone_sorties": []}
                d_id = docked_drones.pop(0)
                c = s["cust_id"]
                l_id = truck_tour[i]
                r_id = truck_tour[s["r_idx"]]
                d1 = dist[l_id][c]
                d2 = dist[c][r_id]
                drone_dist_m += (d1 + d2)

                t1 = t_vtol + d1 * inv_cruise_v
                e1 = (t1 * p_cruise_list[c] + serv_t * p_hover_list[c]) / 3600.0
                t2 = t_vtol + d2 * inv_cruise_v
                e2 = (t2 * p_cruise_0) / 3600.0

                t_launch = curr_time
                t_cust_arr = t_launch + launch_t + t1
                t_rend_arr = t_cust_arr + serv_t + t2
                curr_time += launch_t

                s["_assigned_drone"] = d_id
                active_by_drone[d_id] = {
                    "drone_id": d_id, "cust_id": c, "launch_id": l_id, "rend_id": r_id,
                    "l_idx": i, "r_idx": s["r_idx"], "t_launch": t_launch, "t_cust_arr": t_cust_arr,
                    "t_rend_arr": t_rend_arr, "flight_time": t1 + serv_t + t2, "base_wh": e1 + e2,
                }

    if active_by_drone:
        if fast_eval:
            return {"is_feasible": False, "makespan_sec": 1e9}
        return {"algorithm": algo_name, "is_feasible": False, "failure_reason": "AIRBORNE_END", "makespan_sec": 1e9, "makespan_min": 1e9 / 60.0, "truck_tour": list(truck_tour), "drone_sorties": []}

    makespan_sec = float(curr_time)
    if fast_eval:
        return {"is_feasible": True, "makespan_sec": makespan_sec}
    return {
        "algorithm": algo_name, "is_feasible": True, "failure_reason": "OK",
        "makespan_sec": makespan_sec, "makespan_min": makespan_sec / 60.0,
        "truck_distance_km": float((truck_dist_m * truck_cfg.circuity_factor) / 1000.0),
        "drone_distance_km": float(drone_dist_m / 1000.0),
        "drone_energy_wh": float(sum(s.energy_wh for s in scheduled_sorties)),
        "max_single_sortie_wh": float(max((s.energy_wh for s in scheduled_sorties), default=0.0)),
        "num_sorties": len(scheduled_sorties),
        "truck_tour": list(truck_tour),
        "drone_sorties": scheduled_sorties,
    }


class AirtightMultiDroneScheduler:
    def __init__(self, num_drones: int = 3, drone_cfg: DroneConfig = DroneConfig(), truck_cfg: TruckConfig = TruckConfig(), max_span: int = 6):
        self.num_drones = max(1, num_drones)
        self.drone_cfg = drone_cfg
        self.truck_cfg = truck_cfg
        self.max_span = max_span

    def promote_candidates(self, instance: MOVRPInstance, initial_tour: List[int], ranked_customers: List[int], algo_name: str = "Airtight") -> Dict[str, Any]:
        dist = instance.get_dist_list()
        demands = instance.demands_kg
        eligible = instance.drone_eligible
        current_tour = list(initial_tour)
        accepted_sorties: List[Dict[str, int]] = []
        current_best = evaluate_schedule(instance, current_tour, accepted_sorties, self.num_drones, self.drone_cfg, self.truck_cfg, algo_name=algo_name)
        locked_anchors = {int(instance.depot_idx), int(instance.end_depot_idx)}

        for c in ranked_customers:
            c = int(c)
            if c in locked_anchors or c not in current_tour:
                continue
            if not bool(eligible[c]) or float(demands[c]) > self.drone_cfg.max_payload_kg:
                continue
            c_idx = current_tour.index(c)
            if c_idx == 0 or c_idx == len(current_tour) - 1:
                continue

            trial_tour = current_tour[:c_idx] + current_tour[c_idx + 1:]
            shifted_existing: List[Dict[str, int]] = []
            valid_shift = True
            for s in accepted_sorties:
                nl = s["l_idx"] - (1 if s["l_idx"] > c_idx else 0)
                nr = s["r_idx"] - (1 if s["r_idx"] > c_idx else 0)
                if nl >= nr or nl < 0 or nr >= len(trial_tour):
                    valid_shift = False
                    break
                shifted_existing.append({"cust_id": s["cust_id"], "launch_id": trial_tour[nl], "rend_id": trial_tour[nr], "l_idx": nl, "r_idx": nr})
            if not valid_shift:
                continue

            l_start = max(0, c_idx - self.max_span)
            r_end = min(len(trial_tour) - 1, c_idx + self.max_span - 1)
            best_cand_sol = None
            best_cand_sorties = None
            best_l_node, best_r_node = -1, -1

            for l_idx in range(l_start, c_idx):
                l_node = trial_tour[l_idx]
                for r_idx in range(max(l_idx + 1, c_idx), r_end + 1):
                    r_node = trial_tour[r_idx]
                    d1 = dist[l_node][c]
                    d2 = dist[c][r_node]
                    _, e1 = calculate_leg_flight(d1, float(demands[c]), self.drone_cfg.service_time_sec, self.drone_cfg)
                    _, e2 = calculate_leg_flight(d2, 0.0, 0.0, self.drone_cfg)
                    if (e1 + e2) > self.drone_cfg.battery_capacity_wh:
                        continue
                    trial_sorties = shifted_existing + [{"cust_id": c, "launch_id": l_node, "rend_id": r_node, "l_idx": l_idx, "r_idx": r_idx}]
                    cand_sol = evaluate_schedule(instance, trial_tour, trial_sorties, self.num_drones, self.drone_cfg, self.truck_cfg, algo_name=algo_name, fast_eval=True)
                    if cand_sol["is_feasible"] and cand_sol["makespan_sec"] < current_best["makespan_sec"] - 1e-3:
                        if best_cand_sol is None or cand_sol["makespan_sec"] < best_cand_sol["makespan_sec"]:
                            best_cand_sol = cand_sol
                            best_cand_sorties = trial_sorties
                            best_l_node, best_r_node = l_node, r_node

            if best_cand_sol is not None:
                current_tour = trial_tour
                accepted_sorties = best_cand_sorties
                current_best = evaluate_schedule(instance, current_tour, accepted_sorties, self.num_drones, self.drone_cfg, self.truck_cfg, algo_name=algo_name, fast_eval=False)
                locked_anchors.add(best_l_node)
                locked_anchors.add(best_r_node)

        return current_best


# ==============================================================================
# 3. TRUE ADAPTIVE LARGE NEIGHBORHOOD SEARCH (ALNS)
# ==============================================================================

def solve_pure_truck_2opt(instance: MOVRPInstance, truck_cfg: TruckConfig = TruckConfig(), drone_cfg: DroneConfig = DroneConfig(), num_drones: int = 3) -> Dict[str, Any]:
    t0 = time.perf_counter()
    dist = instance.get_dist_list()
    unvisited = set(instance.customer_indices)
    tour = [instance.depot_idx]
    curr = instance.depot_idx
    while unvisited:
        nxt = min(unvisited, key=lambda c: dist[curr][c])
        tour.append(nxt)
        unvisited.remove(nxt)
        curr = nxt
    tour.append(instance.end_depot_idx)

    improved = True
    it = 0
    while improved and it < 250:
        improved = False
        it += 1
        for i in range(1, len(tour) - 2):
            u0, u1 = tour[i - 1], tour[i]
            for j in range(i + 1, len(tour) - 1):
                v0, v1 = tour[j], tour[j + 1]
                if (dist[u0][v0] + dist[u1][v1]) < (dist[u0][u1] + dist[v0][v1]) - 1e-4:
                    tour[i : j + 1] = reversed(tour[i : j + 1])
                    improved = True
                    break
            if improved:
                break

    sol = evaluate_schedule(instance, tour, [], num_drones=num_drones, drone_cfg=drone_cfg, truck_cfg=truck_cfg, algo_name="Pure Truck (NN+2Opt)")
    sol["latency_ms"] = (time.perf_counter() - t0) * 1000.0
    return sol


def remove_nodes_and_cascade_sorties(tour: List[int], sorties: List[Dict[str, int]], targets: List[int]) -> Tuple[List[int], List[Dict[str, int]], List[int]]:
    remove_set = set(int(x) for x in targets)
    new_tour = [n for n in tour if n not in remove_set]
    remaining_set = set(new_tour)
    kept_sorties = []
    removed_custs = set(remove_set)
    for s in sorties:
        c, l_id, r_id = int(s["cust_id"]), int(s["launch_id"]), int(s["rend_id"])
        if c in remove_set or l_id not in remaining_set or r_id not in remaining_set:
            removed_custs.add(c)
        else:
            kept_sorties.append({"cust_id": c, "launch_id": l_id, "rend_id": r_id})
    return new_tour, kept_sorties, sorted(removed_custs)


def random_removal(instance, tour, sorties, num_remove, rng):
    custs = instance.customer_indices
    chosen = rng.choice(custs, size=min(num_remove, len(custs)), replace=False).tolist()
    return remove_nodes_and_cascade_sorties(tour, sorties, chosen)


def worst_cost_removal(instance, tour, sorties, num_remove, rng, power_p: float = 3.0):
    dist = instance.get_dist_list()
    node_scores = []
    for idx in range(1, len(tour) - 1):
        c, u, v = tour[idx], tour[idx - 1], tour[idx + 1]
        node_scores.append((c, max(1.0, dist[u][c] + dist[c][v] - dist[u][v])))
    for s in sorties:
        c = int(s["cust_id"])
        node_scores.append((c, max(1.0, (dist[s["launch_id"]][c] + dist[c][s["rend_id"]]) * 0.5)))
    node_scores.sort(key=lambda x: x[1], reverse=True)
    chosen, avail = [], [x[0] for x in node_scores]
    q = min(num_remove, len(avail))
    while len(chosen) < q and avail:
        idx = min(int((rng.random() ** power_p) * len(avail)), len(avail) - 1)
        chosen.append(avail.pop(idx))
    return remove_nodes_and_cascade_sorties(tour, sorties, chosen)


def shaw_relatedness_removal(instance, tour, sorties, num_remove, rng, power_p: float = 3.0):
    custs = instance.customer_indices
    if not custs:
        return list(tour), list(sorties), []
    dist = instance.get_dist_list()
    drone_set = {int(s["cust_id"]) for s in sorties}
    seed_node = int(rng.choice(custs))
    seed_dists = dist[seed_node]
    max_d = max(seed_dists[c] for c in custs) + 1e-3
    scored = []
    for c in custs:
        if c == seed_node:
            continue
        dem_t = abs(float(instance.demands_kg[seed_node] - instance.demands_kg[c])) / 5.0
        mode_t = 0.0 if (c in drone_set) == (seed_node in drone_set) else 0.2
        scored.append((c, (seed_dists[c] / max_d) + 0.2 * dem_t + mode_t))
    scored.sort(key=lambda x: x[1])
    chosen, avail = [seed_node], [x[0] for x in scored]
    q = min(num_remove, len(custs))
    while len(chosen) < q and avail:
        idx = min(int((rng.random() ** power_p) * len(avail)), len(avail) - 1)
        chosen.append(avail.pop(idx))
    return remove_nodes_and_cascade_sorties(tour, sorties, chosen)


def _find_best_insertions_for_customer(
    instance: MOVRPInstance, c: int, base_tour: List[int], base_sorties: List[Dict[str, int]],
    num_drones: int, drone_cfg: DroneConfig, truck_cfg: TruckConfig,
    top_k_truck: int = 3, max_drone_span: int = 5, top_k_drone: int = 6,
) -> List[Tuple[float, List[int], List[Dict[str, int]]]]:
    dist = instance.get_dist_list()
    demands = instance.demands_kg
    eligible = instance.drone_eligible
    candidates = []

    dist_c = dist[c]
    truck_scored = sorted(
        [(dist[base_tour[p - 1]][c] + dist_c[base_tour[p]] - dist[base_tour[p - 1]][base_tour[p]], p) for p in range(1, len(base_tour))],
        key=lambda x: x[0],
    )
    for _, pos in truck_scored[:top_k_truck]:
        cand_tour = base_tour[:pos] + [c] + base_tour[pos:]
        sol = evaluate_schedule(instance, cand_tour, base_sorties, num_drones, drone_cfg, truck_cfg, require_full_coverage=False, fast_eval=True)
        if sol["is_feasible"]:
            candidates.append((sol["makespan_sec"], cand_tour, [dict(s) for s in base_sorties]))

    if bool(eligible[c]) and float(demands[c]) <= drone_cfg.max_payload_kg and len(base_tour) >= 2:
        drone_pairs = []
        n_base = len(base_tour)
        for l_idx in range(n_base - 1):
            l_node = base_tour[l_idx]
            d1 = dist[l_node][c]
            for r_idx in range(l_idx + 1, min(n_base, l_idx + 1 + max_drone_span)):
                r_node = base_tour[r_idx]
                d2 = dist_c[r_node]
                drone_pairs.append((d1 + d2, d1, d2, l_idx, r_idx, l_node, r_node))
        drone_pairs.sort(key=lambda x: x[0])
        dem_c = float(demands[c])
        tested = 0
        for _, d1, d2, l_idx, r_idx, l_node, r_node in drone_pairs:
            if tested >= top_k_drone:
                break
            _, e1 = calculate_leg_flight(d1, dem_c, drone_cfg.service_time_sec, drone_cfg)
            _, e2 = calculate_leg_flight(d2, 0.0, 0.0, drone_cfg)
            if (e1 + e2) > drone_cfg.battery_capacity_wh:
                continue
            tested += 1
            cand_sorties = [dict(s) for s in base_sorties] + [{"cust_id": c, "launch_id": l_node, "rend_id": r_node, "l_idx": l_idx, "r_idx": r_idx}]
            sol = evaluate_schedule(instance, base_tour, cand_sorties, num_drones, drone_cfg, truck_cfg, require_full_coverage=False, fast_eval=True)
            if sol["is_feasible"]:
                candidates.append((sol["makespan_sec"], list(base_tour), cand_sorties))

    if not candidates:
        for _, pos in truck_scored[top_k_truck : top_k_truck + 12]:
            cand_tour = base_tour[:pos] + [c] + base_tour[pos:]
            sol = evaluate_schedule(instance, cand_tour, base_sorties, num_drones, drone_cfg, truck_cfg, require_full_coverage=False, fast_eval=True)
            if sol["is_feasible"]:
                candidates.append((sol["makespan_sec"], cand_tour, [dict(s) for s in base_sorties]))
                break
        if not candidates and len(truck_scored) > top_k_truck + 12:
            pos = len(base_tour) - 1
            cand_tour = base_tour[:pos] + [c] + base_tour[pos:]
            sol = evaluate_schedule(instance, cand_tour, base_sorties, num_drones, drone_cfg, truck_cfg, require_full_coverage=False, fast_eval=True)
            if sol["is_feasible"]:
                candidates.append((sol["makespan_sec"], cand_tour, [dict(s) for s in base_sorties]))

    candidates.sort(key=lambda x: x[0])
    return candidates


def greedy_repair(instance, tour, sorties, removed_pool, rng, num_drones=3, drone_cfg=DroneConfig(), truck_cfg=TruckConfig()):
    curr_tour = list(tour)
    curr_sorties = [{"cust_id": int(s["cust_id"]), "launch_id": int(s["launch_id"]), "rend_id": int(s["rend_id"])} for s in sorties]
    pool = list(removed_pool)
    rng.shuffle(pool)
    for c in pool:
        cands = _find_best_insertions_for_customer(instance, c, curr_tour, curr_sorties, num_drones, drone_cfg, truck_cfg)
        if cands:
            _, curr_tour, curr_sorties = cands[0]
        else:
            curr_tour.insert(len(curr_tour) - 1, c)
    return curr_tour, [{"cust_id": int(s["cust_id"]), "launch_id": int(s["launch_id"]), "rend_id": int(s["rend_id"])} for s in curr_sorties]


def regret_2_repair(instance, tour, sorties, removed_pool, rng, num_drones=3, drone_cfg=DroneConfig(), truck_cfg=TruckConfig()):
    curr_tour = list(tour)
    curr_sorties = [{"cust_id": int(s["cust_id"]), "launch_id": int(s["launch_id"]), "rend_id": int(s["rend_id"])} for s in sorties]
    remaining = list(removed_pool)
    while remaining:
        best_regret, chosen_idx, chosen_state = -float("inf"), 0, None
        for idx, c in enumerate(remaining):
            cands = _find_best_insertions_for_customer(instance, c, curr_tour, curr_sorties, num_drones, drone_cfg, truck_cfg, top_k_truck=2, top_k_drone=3)
            if not cands:
                regret = 1e6
                state = (curr_tour[:-1] + [c, curr_tour[-1]], curr_sorties)
            elif len(cands) == 1:
                regret = 1e5 - cands[0][0]
                state = (cands[0][1], cands[0][2])
            else:
                regret = (cands[1][0] - cands[0][0]) + 1e-4 * rng.random()
                state = (cands[0][1], cands[0][2])
            if regret > best_regret:
                best_regret, chosen_idx, chosen_state = regret, idx, state
        remaining.pop(chosen_idx)
        curr_tour, curr_sorties = chosen_state
    return curr_tour, [{"cust_id": int(s["cust_id"]), "launch_id": int(s["launch_id"]), "rend_id": int(s["rend_id"])} for s in curr_sorties]


def apply_2opt_preserve_sorties(instance, tour, sorties, num_drones=3, drone_cfg=DroneConfig(), truck_cfg=TruckConfig()):
    curr_tour = list(tour)
    clean_sorties = [{"cust_id": int(s["cust_id"]), "launch_id": int(s["launch_id"]), "rend_id": int(s["rend_id"])} for s in sorties]
    best_sol = evaluate_schedule(instance, curr_tour, clean_sorties, num_drones, drone_cfg, truck_cfg)
    dist = instance.get_dist_list()
    improved, it = True, 0
    while improved and it < 20:
        improved = False
        it += 1
        for i in range(1, len(curr_tour) - 2):
            u0, u1 = curr_tour[i - 1], curr_tour[i]
            for j in range(i + 1, len(curr_tour) - 1):
                v0, v1 = curr_tour[j], curr_tour[j + 1]
                if (dist[u0][v0] + dist[u1][v1]) < (dist[u0][u1] + dist[v0][v1]) - 1e-3:
                    trial = list(curr_tour)
                    trial[i : j + 1] = reversed(trial[i : j + 1])
                    sol = evaluate_schedule(instance, trial, clean_sorties, num_drones, drone_cfg, truck_cfg, fast_eval=True)
                    if sol["is_feasible"] and sol["makespan_sec"] < best_sol["makespan_sec"] - 1e-3:
                        curr_tour = trial
                        best_sol = evaluate_schedule(instance, trial, clean_sorties, num_drones, drone_cfg, truck_cfg, fast_eval=False)
                        improved = True
                        break
            if improved:
                break
    return curr_tour, best_sol


class TrueALNSSolver:
    DESTROY_NAMES = ("random", "worst_cost", "shaw")
    REPAIR_NAMES = ("greedy", "regret2")

    def __init__(self, num_drones: int = 3, iterations: int = 500, segment_len: int = 25, reaction_factor: float = 0.15, start_temp_ratio: float = 0.03):
        self.num_drones = num_drones
        self.iterations = iterations
        self.segment_len = segment_len
        self.reaction_factor = reaction_factor
        self.start_temp_ratio = start_temp_ratio
        self.drone_cfg = DroneConfig()
        self.truck_cfg = TruckConfig()
        self.scheduler = AirtightMultiDroneScheduler(num_drones=num_drones, drone_cfg=self.drone_cfg, truck_cfg=self.truck_cfg)

    def _build_initial_solution(self, instance: MOVRPInstance):
        truck_sol = solve_pure_truck_2opt(instance, self.truck_cfg, self.drone_cfg, self.num_drones)
        base_tour = list(truck_sol["truck_tour"])
        dist = instance.get_dist_list()
        savings = []
        for idx in range(1, len(base_tour) - 1):
            c = base_tour[idx]
            if instance.drone_eligible[c] and float(instance.demands_kg[c]) <= self.drone_cfg.max_payload_kg:
                u, v = base_tour[idx - 1], base_tour[idx + 1]
                savings.append((c, dist[u][c] + dist[c][v] - dist[u][v]))
        savings.sort(key=lambda x: x[1], reverse=True)
        init_sol = self.scheduler.promote_candidates(instance, base_tour, [it[0] for it in savings], algo_name="True ALNS Init")
        raw_sorties = [{"cust_id": s.cust_id, "launch_id": s.launch_id, "rend_id": s.rend_id} for s in init_sol["drone_sorties"]]
        return list(init_sol["truck_tour"]), raw_sorties, init_sol, truck_sol

    def solve_trajectory(self, instance: MOVRPInstance, checkpoint_iterations: List[int], seed: int = 42) -> Tuple[Dict[int, Dict[str, Any]], Dict[str, Any]]:
        t0 = time.perf_counter()
        rng = np.random.default_rng(int(seed))
        curr_tour, curr_sorties, curr_sol, truck_sol = self._build_initial_solution(instance)
        curr_ms = curr_sol["makespan_sec"]
        best_tour, best_sorties, best_sol = list(curr_tour), list(curr_sorties), curr_sol
        best_ms = curr_ms

        target_set = set(int(x) for x in checkpoint_iterations)
        snapshots: Dict[int, Dict[str, Any]] = {}
        if 0 in target_set:
            s0 = dict(best_sol)
            s0["iterations"] = 0
            s0["total_latency_ms"] = (time.perf_counter() - t0) * 1000.0
            snapshots[0] = s0

        max_iter = max(target_set) if target_set else 0
        if max_iter <= 0:
            return snapshots, truck_sol

        d_weights = np.ones(len(self.DESTROY_NAMES), dtype=np.float64)
        r_weights = np.ones(len(self.REPAIR_NAMES), dtype=np.float64)
        d_scores, r_scores = np.zeros_like(d_weights), np.zeros_like(r_weights)
        d_counts, r_counts = np.zeros_like(d_weights), np.zeros_like(r_weights)
        temp = max(10.0, curr_ms * self.start_temp_ratio)
        cooling_rate = (0.005) ** (1.0 / max(1, max_iter))
        n_cust = max(1, instance.num_customers)
        seen_hashes = set()

        for it in range(1, max_iter + 1):
            d_idx = int(rng.choice(len(self.DESTROY_NAMES), p=d_weights / np.sum(d_weights)))
            r_idx = int(rng.choice(len(self.REPAIR_NAMES), p=r_weights / np.sum(r_weights)))
            q_min = max(2, min(6, int(math.ceil(0.10 * n_cust))))
            q_max = max(q_min, min(12, int(math.ceil(0.25 * n_cust))))
            q = int(rng.integers(q_min, q_max + 1))

            if d_idx == 0:
                p_tour, p_sorties, removed = random_removal(instance, curr_tour, curr_sorties, q, rng)
            elif d_idx == 1:
                p_tour, p_sorties, removed = worst_cost_removal(instance, curr_tour, curr_sorties, q, rng)
            else:
                p_tour, p_sorties, removed = shaw_relatedness_removal(instance, curr_tour, curr_sorties, q, rng)

            if r_idx == 0:
                new_tour, new_sorties = greedy_repair(instance, p_tour, p_sorties, removed, rng, self.num_drones, self.drone_cfg, self.truck_cfg)
            else:
                new_tour, new_sorties = regret_2_repair(instance, p_tour, p_sorties, removed, rng, self.num_drones, self.drone_cfg, self.truck_cfg)

            new_sol = evaluate_schedule(instance, new_tour, new_sorties, self.num_drones, self.drone_cfg, self.truck_cfg, fast_eval=True)
            score = 0.0
            if new_sol["is_feasible"]:
                new_ms = new_sol["makespan_sec"]
                if new_ms < best_ms * 1.04:
                    p_t, p_s = apply_2opt_preserve_sorties(instance, new_tour, new_sorties, self.num_drones, self.drone_cfg, self.truck_cfg)
                    if p_s["is_feasible"] and p_s["makespan_sec"] < new_ms:
                        new_tour = p_t
                        new_ms = p_s["makespan_sec"]

                sol_hash = (tuple(new_tour), tuple(sorted((s["cust_id"], s["launch_id"], s["rend_id"]) for s in new_sorties)))
                delta = new_ms - curr_ms
                if new_ms < best_ms - 1e-3:
                    best_ms = new_ms
                    best_tour = list(new_tour)
                    best_sorties = [dict(s) for s in new_sorties]
                    best_sol = evaluate_schedule(instance, best_tour, best_sorties, self.num_drones, self.drone_cfg, self.truck_cfg, algo_name=f"True ALNS (I={it})", fast_eval=False)
                    curr_ms, curr_tour, curr_sorties = new_ms, best_tour, best_sorties
                    score = 33.0
                elif delta < -1e-3:
                    curr_ms, curr_tour, curr_sorties = new_ms, list(new_tour), [dict(s) for s in new_sorties]
                    score = 9.0 if sol_hash not in seen_hashes else 3.0
                elif temp > 1e-4 and rng.random() < math.exp(-delta / temp):
                    curr_ms, curr_tour, curr_sorties = new_ms, list(new_tour), [dict(s) for s in new_sorties]
                    score = 1.0 if sol_hash not in seen_hashes else 0.0
                seen_hashes.add(sol_hash)

            d_scores[d_idx] += score
            r_scores[r_idx] += score
            d_counts[d_idx] += 1
            r_counts[r_idx] += 1

            if it % self.segment_len == 0:
                rho = self.reaction_factor
                for k in range(len(d_weights)):
                    if d_counts[k] > 0:
                        d_weights[k] = (1.0 - rho) * d_weights[k] + rho * (d_scores[k] / d_counts[k])
                for k in range(len(r_weights)):
                    if r_counts[k] > 0:
                        r_weights[k] = (1.0 - rho) * r_weights[k] + rho * (r_scores[k] / r_counts[k])
                d_weights = np.maximum(d_weights, 0.1)
                r_weights = np.maximum(r_weights, 0.1)
                d_scores.fill(0.0); r_scores.fill(0.0); d_counts.fill(0.0); r_counts.fill(0.0)

            temp *= cooling_rate
            if it in target_set:
                snap = dict(best_sol)
                snap["iterations"] = it
                snap["total_latency_ms"] = (time.perf_counter() - t0) * 1000.0
                snapshots[it] = snap

        return snapshots, truck_sol


# ==============================================================================
# 4. FEATURE & TARGET CONVERSION + LIGHTWEIGHT WORKER + SHARDED MERGE / ETA
# ==============================================================================

def extract_argus_features_vectorized(instance: MOVRPInstance) -> Tuple[np.ndarray, np.ndarray]:
    coords = instance.coords.astype(np.float32)
    N = instance.num_nodes
    node_f = np.zeros((N, 4), dtype=np.float32)
    node_f[:, 0:2] = coords / 10000.0
    node_f[:, 2] = instance.demands_kg.astype(np.float32) / 5.0
    node_f[:, 3] = instance.drone_eligible.astype(np.float32)

    diff = coords[:, None, :] - coords[None, :, :]
    dists = np.linalg.norm(diff, axis=-1)
    pair_f = np.zeros((N, N, 5), dtype=np.float32)
    pair_f[:, :, 0] = dists / 10000.0
    pair_f[:, :, 1] = instance.truck_travel_matrix.astype(np.float32) / 3600.0
    pair_f[:, :, 2] = instance.drone_travel_matrix.astype(np.float32) / 3600.0
    pair_f[:, :, 3] = diff[:, :, 0] / 10000.0
    pair_f[:, :, 4] = diff[:, :, 1] / 10000.0
    return node_f, pair_f


def solution_to_y0_trajectory(instance: MOVRPInstance, sol: Dict[str, Any]) -> np.ndarray:
    N = instance.num_nodes
    truck_tour = [int(x) for x in sol["truck_tour"]]
    sorties = sol["drone_sorties"]
    y_0 = np.zeros((N, 3), dtype=np.float32)
    denom = max(1, len(truck_tour) - 1)
    for rank, node_id in enumerate(truck_tour):
        y_0[node_id, 0] = float(rank) / denom
        y_0[node_id, 1] = 0.0
        y_0[node_id, 2] = 0.0

    for s in sorties:
        c = s.cust_id if hasattr(s, "cust_id") else int(s["cust_id"])
        l_id = s.launch_id if hasattr(s, "launch_id") else int(s["launch_id"])
        r_id = s.rend_id if hasattr(s, "rend_id") else int(s["rend_id"])
        y_0[c, 0] = 0.5 * (y_0[l_id, 0] + y_0[r_id, 0])
        y_0[c, 1] = 1.0
        y_0[c, 2] = float(r_id) / float(N)
    return y_0


def _worker_init():
    """Pins single-threaded BLAS inside each spawned worker (never imports torch)."""
    for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_k] = "1"


def solve_instance_worker(task: Tuple[int, int, int, str, int, Tuple[int, ...]]) -> Dict[str, Any]:
    """Torch-free multiprocessing worker solving one MOVRP instance with True ALNS."""
    idx, scale_n, seed, dist_name, num_drones, checkpoints = task
    inst = generate_movrp_instance(num_nodes=scale_n, seed=seed, distribution=dist_name)
    max_it = max(checkpoints)
    solver = TrueALNSSolver(num_drones=num_drones, iterations=max_it)
    snapshots, truck_sol = solver.solve_trajectory(inst, checkpoint_iterations=list(checkpoints), seed=seed)

    final_sol = snapshots[max_it]
    if not final_sol["is_feasible"]:
        raise RuntimeError(f"ALNS produced infeasible solution at seed={seed}: {final_sol.get('failure_reason')}")

    node_f, pair_f = extract_argus_features_vectorized(inst)
    y_0 = solution_to_y0_trajectory(inst, final_sol)
    ordered_sorties = sorted(final_sol["drone_sorties"], key=lambda s: (s.l_idx, s.t_launch_sec))
    sorties_triplets = [[int(s.launch_id), int(s.cust_id), int(s.rend_id)] for s in ordered_sorties]

    curves = {}
    if len(checkpoints) > 1:
        for cp in checkpoints:
            sp = snapshots[cp]
            curves[int(cp)] = {
                "makespan_min": float(sp["makespan_min"]),
                "latency_ms": float(sp["total_latency_ms"]),
                "sorties": int(sp["num_sorties"]),
            }

    return {
        "idx": int(idx),
        "seed": int(seed),
        "node_f": node_f,
        "pair_f": pair_f,
        "y_0": y_0,
        "coords": inst.coords.astype(np.float32),
        "demands_kg": inst.demands_kg.astype(np.float32),
        "drone_eligible": inst.drone_eligible.astype(bool),
        "makespan_min": float(final_sol["makespan_min"]),
        "sorties": int(final_sol["num_sorties"]),
        "actual_iters": int(max_it),
        "latency_ms": float(final_sol["total_latency_ms"]),
        "max_wh": float(final_sol.get("max_single_sortie_wh", 0.0)),
        "truck_2opt_min": float(truck_sol["makespan_min"]),
        "truck_2opt_ms": float(truck_sol["latency_ms"]),
        "truck_tour": [int(x) for x in final_sol["truck_tour"]],
        "drone_sorties": sorties_triplets,
        "curves": curves,
    }


def relabel_instance_worker(task: Tuple[int, int, int, str, int, int, float, Any]) -> Dict[str, Any]:
    """
    Torch-free worker that re-solves one stored instance with a larger ALNS budget.

    The instance is regenerated from its seed and checked against the stored coordinates. ALNS is
    run `restarts` times with `iterations` iterations (restart k uses seed + 7919 * k), and the
    best schedule is returned only if it beats the stored makespan `old_makespan_min`.
    """
    idx, scale_n, seed, dist_name, iterations, restarts, old_makespan_min, stored_coords = task
    inst = generate_movrp_instance(num_nodes=scale_n, seed=seed, distribution=dist_name)
    if stored_coords is not None and not np.allclose(inst.coords.astype(np.float32), np.asarray(stored_coords), atol=1e-2):
        raise RuntimeError(f"Instance {idx} (seed={seed}) does not match the stored coordinates")

    t0 = time.perf_counter()
    best_sol, best_ms = None, float("inf")
    restart_ms: List[float] = []
    for k in range(max(1, int(restarts))):
        solver = TrueALNSSolver(num_drones=3, iterations=int(iterations))
        snaps, _ = solver.solve_trajectory(inst, checkpoint_iterations=[int(iterations)], seed=int(seed) + 7919 * k)
        sol = snaps[int(iterations)]
        if sol["is_feasible"]:
            restart_ms.append(float(sol["makespan_min"]))
            if float(sol["makespan_min"]) < best_ms:
                best_sol, best_ms = sol, float(sol["makespan_min"])
    latency_ms = (time.perf_counter() - t0) * 1000.0

    out: Dict[str, Any] = {
        "idx": int(idx), "old_makespan_min": float(old_makespan_min), "restart_makespans_min": restart_ms,
        "latency_ms": latency_ms, "improved": False,
    }
    if best_sol is None or best_ms >= float(old_makespan_min) - 1e-6:
        return out
    ordered = sorted(best_sol["drone_sorties"], key=lambda s: (s.l_idx, s.t_launch_sec))
    out.update({
        "improved": True,
        "y_0": solution_to_y0_trajectory(inst, best_sol),
        "makespan_min": best_ms,
        "sorties": int(best_sol["num_sorties"]),
        "max_wh": float(best_sol.get("max_single_sortie_wh", 0.0)),
        "truck_tour": [int(x) for x in best_sol["truck_tour"]],
        "drone_sorties": [[int(s.launch_id), int(s.cust_id), int(s.rend_id)] for s in ordered],
    })
    return out


def run_worker_spawn_probe(num_workers: int):
    """Lightweight worker health check on 1..4 workers."""
    n_probe = max(1, min(int(num_workers), 4))
    os.environ["PYTHONPATH"] = os.path.dirname(os.path.abspath(__file__)) + os.pathsep + os.environ.get("PYTHONPATH", "")
    ctx = mp.get_context("spawn")
    test_tasks = [(i, 12, 99_900_000 + i, "uniform", 3, (10,)) for i in range(n_probe)]
    with ctx.Pool(processes=n_probe, initializer=_worker_init) as pool:
        probe_res = pool.map(solve_instance_worker, test_tasks)
    assert all(r["makespan_min"] > 0 for r in probe_res)
    return len(probe_res)


def atomic_torch_save(obj: Any, target_path: str):
    import torch

    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    tmp_path = f"{target_path}.tmp.{os.getpid()}"
    torch.save(obj, tmp_path)
    if os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 0:
        os.replace(tmp_path, target_path)
        if hasattr(os, "sync"):
            try:
                os.sync()
            except Exception:
                pass
    else:
        raise IOError(f"Temporary save failed or wrote 0 bytes: {tmp_path}")


def pack_records_to_bundle(
    records: List[Dict[str, Any]],
    scale_n: int,
    distribution: str,
    split_name: str,
    checkpoints: Tuple[int, ...],
) -> Dict[str, Any]:
    import torch

    records_sorted = sorted(records, key=lambda r: r["idx"])
    G = len(records_sorted)
    bundle: Dict[str, Any] = {
        "schema_version": "movrp_causal_v3_argus",
        "split": str(split_name),
        "scale_n": int(scale_n),
        "num_instances": int(G),
        "distribution": str(distribution),
        "alns_iterations": int(max(checkpoints)),
        "checkpoints": [int(c) for c in checkpoints],
        "node_f": torch.from_numpy(np.stack([r["node_f"] for r in records_sorted], axis=0)),
        "pair_f": torch.from_numpy(np.stack([r["pair_f"] for r in records_sorted], axis=0)),
        "y_0": torch.from_numpy(np.stack([r["y_0"] for r in records_sorted], axis=0)),
        "coords": torch.from_numpy(np.stack([r["coords"] for r in records_sorted], axis=0)),
        "demands_kg": torch.from_numpy(np.stack([r["demands_kg"] for r in records_sorted], axis=0)),
        "drone_eligible": torch.from_numpy(np.stack([r["drone_eligible"] for r in records_sorted], axis=0)),
        "seeds": torch.tensor([r["seed"] for r in records_sorted], dtype=torch.int64),
        "makespans": torch.tensor([r["makespan_min"] for r in records_sorted], dtype=torch.float32),
        "sorties": torch.tensor([r["sorties"] for r in records_sorted], dtype=torch.int32),
        "actual_iters": torch.tensor([r["actual_iters"] for r in records_sorted], dtype=torch.int32),
        "alns_latency_ms": torch.tensor([r["latency_ms"] for r in records_sorted], dtype=torch.float32),
        "max_single_sortie_wh": torch.tensor([r["max_wh"] for r in records_sorted], dtype=torch.float32),
        "truck_2opt_min": torch.tensor([r["truck_2opt_min"] for r in records_sorted], dtype=torch.float32),
        "truck_2opt_ms": torch.tensor([r["truck_2opt_ms"] for r in records_sorted], dtype=torch.float32),
        "truck_tours": [r["truck_tour"] for r in records_sorted],
        "drone_sorties": [r["drone_sorties"] for r in records_sorted],
    }
    if len(checkpoints) > 1:
        curves_out = {}
        for cp in checkpoints:
            curves_out[int(cp)] = {
                "makespans_min": torch.tensor([r["curves"][int(cp)]["makespan_min"] for r in records_sorted], dtype=torch.float32),
                "latency_ms": torch.tensor([r["curves"][int(cp)]["latency_ms"] for r in records_sorted], dtype=torch.float32),
                "sorties": torch.tensor([r["curves"][int(cp)]["sorties"] for r in records_sorted], dtype=torch.int32),
            }
        bundle["checkpoint_curves"] = curves_out
    return bundle


def verify_bundle_integrity(bundle: Dict[str, Any]) -> Dict[str, Any]:
    N = int(bundle["scale_n"])
    G = int(bundle["num_instances"])
    y0_all = bundle["y_0"].numpy()
    coords_all = bundle["coords"].numpy()
    dems_all = bundle["demands_kg"].numpy()
    elig_all = bundle["drone_eligible"].numpy()
    tours = bundle["truck_tours"]
    sorties_list = bundle["drone_sorties"]
    makespans = bundle["makespans"].numpy()
    max_whs = bundle["max_single_sortie_wh"].numpy()

    assert bundle["node_f"].shape == (G, N, 4)
    assert bundle["pair_f"].shape == (G, N, N, 5)
    assert bundle["y_0"].shape == (G, N, 3)

    for g in range(G):
        inst = MOVRPInstance(f"ver_{g}", N, coords_all[g], dems_all[g], elig_all[g], depot_idx=0, end_depot_idx=N - 1)
        raw_s = [{"launch_id": l, "cust_id": c, "rend_id": r} for l, c, r in sorties_list[g]]
        ev = evaluate_schedule(inst, tours[g], raw_s, num_drones=3)
        assert ev["is_feasible"], f"Verification failed at graph {g}: {ev.get('failure_reason')}"
        assert abs(ev["makespan_min"] - float(makespans[g])) < 1e-3
        assert float(max_whs[g]) <= 160.0 + 1e-5

        y0 = y0_all[g]
        rt_truck = sorted([i for i in range(N) if float(y0[i, 1]) < 0.5], key=lambda i: float(y0[i, 0]))
        assert rt_truck == tours[g], f"Truck round-trip mismatch on graph {g}"
        rt_drone_edges = set()
        for c in [i for i in range(N) if float(y0[i, 1]) >= 0.5]:
            r = int(round(float(y0[c, 2]) * N))
            t_l = 2.0 * float(y0[c, 0]) - float(y0[r, 0])
            l = min(rt_truck, key=lambda u: abs(float(y0[u, 0]) - t_l))
            rt_drone_edges.add((int(l), int(c)))
            rt_drone_edges.add((int(c), int(r)))
        gt_drone_edges = set()
        for l, c, r in sorties_list[g]:
            gt_drone_edges.add((int(l), int(c)))
            gt_drone_edges.add((int(c), int(r)))
        assert rt_drone_edges == gt_drone_edges, f"Drone round-trip mismatch on graph {g}"

    return {
        "scale_n": N,
        "split": bundle["split"],
        "distribution": bundle["distribution"],
        "num_instances": G,
        "feasible_pct": 100.0,
        "y0_roundtrip_match_pct": 100.0,
        "alns_makespan_mean_min": float(np.mean(makespans)),
        "alns_makespan_std_min": float(np.std(makespans)),
        "truck_2opt_mean_min": float(bundle["truck_2opt_min"].numpy().mean()),
        "alns_latency_mean_ms": float(bundle["alns_latency_ms"].numpy().mean()),
        "sorties_mean": float(bundle["sorties"].numpy().mean()),
        "max_battery_wh_observed": float(np.max(max_whs)) if len(max_whs) else 0.0,
    }


def _inspect_split_progress(
    split_name: str,
    scale_n: int,
    num_instances: int,
    distribution: str,
    checkpoints: Tuple[int, ...],
    out_dir: str,
    load_existing_bundle: bool = True,
) -> Tuple[bool, Dict[int, Dict[str, Any]], Optional[Dict[str, Any]], str, str]:
    import torch

    final_path = os.path.join(out_dir, split_name, f"scale_n{scale_n}_{split_name}.pt")
    shard_dir = os.path.join(out_dir, "_shards", f"{split_name}_n{scale_n}")
    expected_iters = int(max(checkpoints))
    expected_curves = set(int(c) for c in checkpoints) if len(checkpoints) > 1 else set()

    if os.path.exists(final_path):
        try:
            existing = torch.load(final_path, map_location="cpu", weights_only=False)
            ex_curves = set(int(k) for k in existing.get("checkpoint_curves", {}).keys())
            if (
                int(existing.get("num_instances", -1)) == int(num_instances)
                and int(existing.get("alns_iterations", -1)) == expected_iters
                and str(existing.get("distribution", "")) == str(distribution)
                and ex_curves == expected_curves
            ):
                return True, {}, (existing if load_existing_bundle else None), final_path, shard_dir
        except Exception as e:
            print(f"[!] Existing final file unreadable ({e}); checking shards...", flush=True)

    all_records: Dict[int, Dict[str, Any]] = {}
    if os.path.isdir(shard_dir):
        for sf in sorted(glob.glob(os.path.join(shard_dir, "shard_*.pt"))):
            try:
                recs = torch.load(sf, map_location="cpu", weights_only=False)
                if isinstance(recs, list):
                    for r in recs:
                        idx = int(r["idx"])
                        r_curves = set(int(k) for k in r.get("curves", {}).keys())
                        if (
                            0 <= idx < num_instances
                            and int(r.get("actual_iters", -1)) == expected_iters
                            and r_curves == expected_curves
                        ):
                            all_records[idx] = r
            except Exception as e:
                print(f"[!] Ignoring corrupt shard {sf}: {e}", flush=True)

    return False, all_records, None, final_path, shard_dir


def format_duration_str(seconds: float) -> str:
    sec = max(0.0, float(seconds))
    if sec < 60.0:
        return f"{sec:.1f}s"
    mins = sec / 60.0
    if mins < 60.0:
        return f"{mins:.1f} min"
    hrs = mins / 60.0
    return f"{hrs:.2f} hrs ({mins:.0f} min)"


def build_execution_jobs(plan: Dict[str, Any], include_ood: bool) -> List[Dict[str, Any]]:
    jobs: List[Dict[str, Any]] = []
    for n in plan["scales"]:
        n = int(n)
        jobs.append({
            "split": "test_unseen", "scale_n": n, "count": int(plan["test_counts"][n]),
            "seed_offset": 50_000_000 + n * 100_000, "distribution": "uniform",
            "checkpoints": tuple(int(c) for c in plan["test_checkpoints"]),
        })
    for n in plan["scales"]:
        n = int(n)
        jobs.append({
            "split": "val", "scale_n": n, "count": int(plan["val_counts"][n]),
            "seed_offset": 30_000_000 + n * 100_000, "distribution": "uniform",
            "checkpoints": (int(plan["train_iters"][n]),),
        })
    for n in plan["scales"]:
        n = int(n)
        jobs.append({
            "split": "train", "scale_n": n, "count": int(plan["train_counts"][n]),
            "seed_offset": 10_000_000 + n * 100_000, "distribution": "uniform",
            "checkpoints": (int(plan["train_iters"][n]),),
        })
    if include_ood and plan.get("ood_clustered_counts"):
        for n, cnt in plan["ood_clustered_counts"].items():
            n = int(n)
            jobs.append({
                "split": "test_ood_clustered", "scale_n": n, "count": int(cnt),
                "seed_offset": 70_000_000 + n * 100_000, "distribution": "clustered",
                "checkpoints": tuple(int(c) for c in plan["test_checkpoints"]),
            })
    return jobs


def estimate_full_run_eta(
    jobs: List[Dict[str, Any]],
    out_dir: str,
    num_workers: int,
    calib_iters: int = 10,
) -> Dict[str, Any]:
    todo_by_scale: Dict[int, int] = {}
    job_status: List[Dict[str, Any]] = []
    for jb in jobs:
        is_done, recs, _, _, _ = _inspect_split_progress(
            jb["split"], jb["scale_n"], jb["count"], jb["distribution"], jb["checkpoints"],
            out_dir, load_existing_bundle=False,
        )
        rem = 0 if is_done else max(0, jb["count"] - len(recs))
        entry = dict(jb)
        entry["remaining"] = rem
        entry["done"] = jb["count"] - rem
        job_status.append(entry)
        todo_by_scale[jb["scale_n"]] = todo_by_scale.get(jb["scale_n"], 0) + rem

    active_scales = sorted([n for n, rem in todo_by_scale.items() if rem > 0])
    scale_models: Dict[int, Tuple[float, float]] = {}

    t_cal0 = time.perf_counter()
    if active_scales:
        os.environ["PYTHONPATH"] = os.path.dirname(os.path.abspath(__file__)) + os.pathsep + os.environ.get("PYTHONPATH", "")
        ctx = mp.get_context("spawn")
        cal_tasks = [(0, n, 88_800_000 + n, "uniform", 3, (0, int(calib_iters))) for n in active_scales]
        with ctx.Pool(processes=min(num_workers, len(cal_tasks)), initializer=_worker_init) as pool:
            cal_res = pool.map(solve_instance_worker, cal_tasks)
        for n, res in zip(active_scales, cal_res):
            t0_ms = float(res["curves"][0]["latency_ms"])
            t1_ms = float(res["curves"][int(calib_iters)]["latency_ms"])
            t0_sec = max(0.001, t0_ms / 1000.0)
            dt_per_iter = max(1e-4, (t1_ms - t0_ms) / (1000.0 * max(1, int(calib_iters))))
            scale_models[n] = (t0_sec, dt_per_iter)
    t_cal = time.perf_counter() - t_cal0

    eff_workers = max(1.0, float(num_workers) * 0.90)
    split_totals: Dict[str, Dict[str, Any]] = {}
    total_core_sec = 0.0
    total_rem_graphs = 0
    total_all_graphs = 0

    for entry in job_status:
        n = entry["scale_n"]
        rem = entry["remaining"]
        max_it = max(entry["checkpoints"])
        if n in scale_models:
            t0_s, dt_s = scale_models[n]
            sec_per_inst = t0_s + max_it * dt_s
        else:
            sec_per_inst = 0.0
        job_core_sec = rem * sec_per_inst
        entry["est_core_sec"] = job_core_sec
        total_core_sec += job_core_sec
        total_rem_graphs += rem
        total_all_graphs += entry["count"]

        sp = split_totals.setdefault(entry["split"], {"done": 0, "total": 0, "rem": 0, "core_sec": 0.0})
        sp["done"] += entry["done"]
        sp["total"] += entry["count"]
        sp["rem"] += rem
        sp["core_sec"] += job_core_sec

    est_wall_sec = (total_core_sec / eff_workers) + sum(1.0 for e in job_status if e["remaining"] > 0)
    eta_finish_clock = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() + est_wall_sec))

    print("\n" + "=" * 78)
    print(f"PRE-FLIGHT FULL SCRIPT ETA PREDICTION (Calibrated in {t_cal:.1f}s on {num_workers} workers)")
    print("=" * 78)
    if scale_models:
        print("  Measured Single-Thread Timing Profile on This CPU:")
        for n in active_scales:
            t0_s, dt_s = scale_models[n]
            print(f"    N={n:3d} -> init={t0_s:5.2f}s + {dt_s*1000:5.1f} ms/iter  (~{t0_s + 300*dt_s:5.1f}s @ I=300 | ~{t0_s + 500*dt_s:5.1f}s @ I=500)")
    print("-" * 78)
    for sp_name, sp in split_totals.items():
        sp_wall_sec = sp["core_sec"] / eff_workers
        print(
            f"  {sp_name:<20s}: {sp['rem']:5d}/{sp['total']:5d} remaining | "
            f"{sp['core_sec']/3600.0:5.2f} thread-hrs | est wall: {format_duration_str(sp_wall_sec)}"
        )
    print("-" * 78)
    print(f"  TOTAL REMAINING GRAPHS : {total_rem_graphs:,} / {total_all_graphs:,}")
    print(f"  TOTAL WORK             : {total_core_sec/3600.0:.2f} single-thread hours")
    print(f"  PREDICTED FULL WALL ETA: {format_duration_str(est_wall_sec)}  (Est. Finish: {eta_finish_clock})")
    print("=" * 78 + "\n", flush=True)

    return {
        "calibration_sec": float(round(t_cal, 2)),
        "total_remaining_graphs": int(total_rem_graphs),
        "total_core_hours": float(round(total_core_sec / 3600.0, 3)),
        "est_wall_sec": float(round(est_wall_sec, 1)),
        "est_wall_human": format_duration_str(est_wall_sec),
        "jobs": job_status,
    }


def generate_split_resumable(
    split_name: str,
    scale_n: int,
    num_instances: int,
    seed_offset: int,
    distribution: str,
    checkpoints: Tuple[int, ...],
    out_dir: str,
    num_workers: int,
    shard_size: Optional[int] = None,
    cleanup_shards: bool = False,
) -> Dict[str, Any]:
    is_done, all_records, existing, final_path, shard_dir = _inspect_split_progress(
        split_name, scale_n, num_instances, distribution, checkpoints, out_dir, load_existing_bundle=True,
    )
    if is_done and existing is not None:
        stats = verify_bundle_integrity(existing)
        mb = os.path.getsize(final_path) / (1024.0 * 1024.0)
        stats["file_path"] = final_path
        stats["file_mb"] = float(round(mb, 2))
        print(f"[SKIP] {split_name} N={scale_n} already complete & verified ({num_instances} graphs -> {stats['alns_makespan_mean_min']:.2f}m)", flush=True)
        return stats

    if shard_size is None:
        shard_size = 100 if scale_n <= 32 else (40 if scale_n <= 50 else 25)
    shard_size = max(1, min(shard_size, num_instances))
    os.makedirs(shard_dir, exist_ok=True)

    missing = [i for i in range(num_instances) if i not in all_records]
    print(
        f"[*] {split_name.upper():<18s} | N={scale_n:3d} | dist={distribution:<9s} | I={max(checkpoints):3d} | "
        f"done={len(all_records)}/{num_instances} | todo={len(missing)} | workers={num_workers}",
        flush=True,
    )

    if missing:
        os.environ["PYTHONPATH"] = os.path.dirname(os.path.abspath(__file__)) + os.pathsep + os.environ.get("PYTHONPATH", "")
        ctx = mp.get_context("spawn")
        t0 = time.perf_counter()
        pending_buf: List[Dict[str, Any]] = []
        solved_since_start = 0

        chunksize = 4 if (scale_n <= 20 and len(missing) >= 64) else 1
        tasks = [
            (i, int(scale_n), int(seed_offset + i), str(distribution), 3, tuple(int(c) for c in checkpoints))
            for i in missing
        ]

        with ctx.Pool(processes=num_workers, initializer=_worker_init, maxtasksperchild=50) as pool:
            for res in pool.imap_unordered(solve_instance_worker, tasks, chunksize=chunksize):
                all_records[res["idx"]] = res
                pending_buf.append(res)
                solved_since_start += 1

                if len(pending_buf) >= shard_size or solved_since_start == len(missing):
                    shard_tag = f"shard_{len(all_records):05d}_{int(time.time())}.pt"
                    atomic_torch_save(pending_buf, os.path.join(shard_dir, shard_tag))
                    pending_buf = []

                    elapsed = time.perf_counter() - t0
                    rate = solved_since_start / max(1e-4, elapsed)
                    eta_m = (len(missing) - solved_since_start) / max(1e-4, rate) / 60.0
                    mean_ms = float(np.mean([all_records[k]["makespan_min"] for k in sorted(all_records.keys())]))
                    print(
                        f"    [Saved]  {len(all_records):4d}/{num_instances:4d} ({100.0*len(all_records)/num_instances:5.1f}%) | "
                        f"rate={rate:5.2f} inst/s | SplitETA={eta_m:5.1f}m | avg_ms={mean_ms:6.2f}m",
                        flush=True,
                    )

    merged = pack_records_to_bundle(list(all_records.values()), scale_n, distribution, split_name, checkpoints)
    stats = verify_bundle_integrity(merged)
    atomic_torch_save(merged, final_path)
    mb = os.path.getsize(final_path) / (1024.0 * 1024.0)
    stats["file_path"] = final_path
    stats["file_mb"] = float(round(mb, 2))
    print(
        f"[+] SAVED {final_path} ({mb:.2f} MB) | Truck2Opt={stats['truck_2opt_mean_min']:.2f}m -> "
        f"ALNS={stats['alns_makespan_mean_min']:.2f}m ({stats['sorties_mean']:.1f} sorties, {stats['alns_latency_mean_ms']:.0f}ms/graph, 100% Verified!)\n",
        flush=True,
    )

    if cleanup_shards:
        for sf in glob.glob(os.path.join(shard_dir, "shard_*.pt")):
            try:
                os.remove(sf)
            except Exception:
                pass
    return stats


def run_dataset_generation_pipeline(
    preset: str,
    out_dir: str,
    include_ood: bool = True,
    cleanup_shards: bool = False,
    worker_override: int = 0,
    eta_only: bool = False,
    hw_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Unified resumable pipeline used by both the local Ryzen CLI script and Google Colab."""
    if preset not in PRESET_PLANS:
        raise ValueError(f"Unknown preset {preset!r}. Expected one of {list(PRESET_PLANS.keys())}")

    plan = PRESET_PLANS[preset]
    if preset == "SMOKE_TEST_MINI" and not out_dir.endswith("_SMOKE"):
        out_dir = out_dir + "_SMOKE"
    os.makedirs(out_dir, exist_ok=True)

    hw = hw_info or detect_compute_resources(mem_per_worker_gb=0.14, reserve_ram_gb=1.25)
    num_workers = int(worker_override) if int(worker_override) > 0 else int(hw["recommended_workers"])

    jobs = build_execution_jobs(plan, include_ood=include_ood)
    eta_info = estimate_full_run_eta(jobs, out_dir, num_workers, calib_iters=10)
    if eta_only:
        return {"preset": preset, "out_dir": out_dir, "preflight_eta": eta_info, "splits": {}}

    t_global0 = time.perf_counter()
    manifest: Dict[str, Any] = {
        "preset": preset,
        "schema_version": "movrp_causal_v3_argus",
        "distribution_main": "uniform",
        "hardware_detected": hw,
        "active_workers": num_workers,
        "preflight_eta": {k: v for k, v in eta_info.items() if k != "jobs"},
        "splits": {},
    }

    def _save_manifest():
        manifest["elapsed_minutes"] = round((time.perf_counter() - t_global0) / 60.0, 2)
        atomic_torch_save(manifest, os.path.join(out_dir, "dataset_manifest.pt"))
        tmp_json = os.path.join(out_dir, "dataset_manifest.json.tmp")
        final_json = os.path.join(out_dir, "dataset_manifest.json")
        with open(tmp_json, "w", encoding="utf-8") as jf:
            json.dump(manifest, jf, indent=2)
        os.replace(tmp_json, final_json)

    total_est_core = max(1e-6, sum(j["est_core_sec"] for j in eta_info["jobs"]))
    done_est_core = 0.0
    active_elapsed_sec = 0.0

    for jb in eta_info["jobs"]:
        sp = jb["split"]
        n = jb["scale_n"]
        manifest["splits"].setdefault(sp, {})
        t_jb0 = time.perf_counter()
        st = generate_split_resumable(
            split_name=sp,
            scale_n=n,
            num_instances=jb["count"],
            seed_offset=jb["seed_offset"],
            distribution=jb["distribution"],
            checkpoints=jb["checkpoints"],
            out_dir=out_dir,
            num_workers=num_workers,
            cleanup_shards=cleanup_shards,
        )
        dt_jb = time.perf_counter() - t_jb0
        manifest["splits"][sp][str(n)] = st
        _save_manifest()

        if jb["est_core_sec"] > 0:
            done_est_core += jb["est_core_sec"]
            active_elapsed_sec += dt_jb
        rem_core = max(0.0, total_est_core - done_est_core)
        base_rem_wall = rem_core / max(1.0, float(num_workers) * 0.90)
        if done_est_core >= 30.0 and active_elapsed_sec >= 15.0:
            rem_wall = rem_core * (active_elapsed_sec / done_est_core)
        else:
            rem_wall = base_rem_wall
        pct_done = 100.0 * min(1.0, done_est_core / total_est_core)
        print(
            f"[Overall Script] {pct_done:5.1f}% work done | Elapsed: {format_duration_str(time.perf_counter() - t_global0)} | "
            f"Overall Remaining ETA: {format_duration_str(rem_wall)}",
            flush=True,
        )

    print(f"\n=================================================================")
    print(f"ALL DATASET SPLITS COMPLETE in {(time.perf_counter() - t_global0) / 60.0:.2f} minutes!")
    print(f"Manifest saved to: {os.path.join(out_dir, 'dataset_manifest.json')}")
    print("=================================================================", flush=True)
    audit_dataset_manifest(out_dir)
    return manifest


def audit_dataset_manifest(out_dir: str) -> int:
    import torch

    man_path = os.path.join(out_dir, "dataset_manifest.json")
    with open(man_path, "r", encoding="utf-8") as f:
        man = json.load(f)

    seen_seeds: Dict[int, str] = {}
    print(f"\n{'Split':<19s} | {'Scale':<5s} | {'Count':>5s} | {'Dist':<9s} | {'Truck2Opt':>9s} | {'ALNS':>8s} | {'ms/graph':>8s} | {'Feas%':>5s} | {'SizeMB':>6s}")
    print("-" * 96)

    for split_name, scales_dict in man["splits"].items():
        for n_str, st in scales_dict.items():
            bundle = torch.load(st["file_path"], map_location="cpu", weights_only=False)
            for s in bundle["seeds"].tolist():
                if s in seen_seeds:
                    raise AssertionError(f"Duplicate seed leakage between {split_name} and {seen_seeds[s]}: {s}")
                seen_seeds[s] = split_name
            assert st["feasible_pct"] == 100.0
            assert st["y0_roundtrip_match_pct"] == 100.0
            assert st["max_battery_wh_observed"] <= 160.0 + 1e-5
            print(
                f"{split_name:<19s} | N={int(n_str):<3d} | {st['num_instances']:5d} | {st['distribution']:<9s} | "
                f"{st['truck_2opt_mean_min']:8.2f}m | {st['alns_makespan_mean_min']:7.2f}m | "
                f"{st['alns_latency_mean_ms']:8.1f} | {st['feasible_pct']:5.1f} | {st['file_mb']:6.2f}"
            )

    print(f"\n[+] ZERO seed leakage across {len(seen_seeds):,} verified graphs. Ready for ARGUS-Global training!", flush=True)
    return len(seen_seeds)
