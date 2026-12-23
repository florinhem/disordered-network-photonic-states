import os
import fdtd_sims
import time
import h5py
import numpy as np
import tidy3d as td
import matplotlib.pyplot as plt
import tidy3d.web as web
from scipy.ndimage import gaussian_filter
from pathlib import Path



ctn_load_path = (
    "data/networks/structures/disordered/ctn/"
)
ctn_sim_data_path = (
    "data/reflectances_fdtd/disordered/ctn/"
)
ctn_run_filenames = [
    "run_1/ctn_beta_0.0435_t_max_0.0238_t_gradient_0.0206",
    "run_1/ctn_beta_0.1083_t_max_0.0552_t_gradient_0.0193",
]

network_type = "ctn"
ctn_supercell_edge_length = 3.7033 * 2
ctn_bond_radius = [0.41, 0.37, 0.35, 0.31, 0.3]

dia_load_path = (
    "data/networks/structures/disordered/dia/"
)
dia_sim_data_path = (
    "data/reflectances_fdtd/disordered/dia/"
)
dia_run_filenames = [
    "run_1/dia_beta_0.0626_t_max_0.0267_t_gradient_0.0044",
    "run_1/dia_beta_0.0259_t_max_0.0210_t_gradient_0.0123",
]
dia_supercell_edge_length = 2.3094 * 3
dia_bond_radius = [0.35, 0.32, 0.3, 0.27, 0.26]

srs_load_path = (
    "data/networks/structures/disordered/srs/"
)
srs_sim_data_path = (
    "data/reflectances_fdtd/disordered/srs/"
)
srs_run_filenames = [
    "run_3/srs_beta_0.0463_t_max_0.0146_t_gradient_0.0172",
    "run_3/srs_beta_2.2710_t_max_1.0718_t_gradient_1.1336",
]
srs_supercell_edge_length = 2.8284 * 3

# the slab width should always equal to the supercell_edge_length

network_index = [1.5, 2.0, 2.5, 3.0, 3.6]
srs_bond_radius = [0.54, 0.5, 0.47, 0.42, 0.4]

# simulation box parameters
slab_thickness=6.9
source_spatial_width=None
monitor_spatial_width=None
buffer_width=0.0

# source and runtime parameters
runtime_f_min = 175.0
freq0_nat_units=0.55
relative_freq_range=0.82
relative_freqw_planewave=0.25

# network and material parameters
target_orientation = (1, 0, 0)
conductivity_medium = 1e-4

network_configs = [
    {
        "network_type": "ctn",
        "load_path": ctn_load_path,
        "sim_data_path": ctn_sim_data_path,
        "run_filenames": ctn_run_filenames,
        "supercell_edge_length": ctn_supercell_edge_length,
        "bond_radii": ctn_bond_radius,
    },
    {
        "network_type": "dia",
        "load_path": dia_load_path,
        "sim_data_path": dia_sim_data_path,
        "run_filenames": dia_run_filenames,
        "supercell_edge_length": dia_supercell_edge_length,
        "bond_radii": dia_bond_radius,
    },
    {
        "network_type": "srs",
        "load_path": srs_load_path,
        "sim_data_path": srs_sim_data_path,
        "run_filenames": srs_run_filenames,
        "supercell_edge_length": srs_supercell_edge_length,
        "bond_radii": srs_bond_radius,
    },
]

sim_data_root = os.path.dirname(ctn_sim_data_path.rstrip("/\\")) + os.sep
sim_dict = {}

for config in network_configs:
    network_type = config["network_type"]
    supercell_edge_length = config["supercell_edge_length"]
    slab_width = supercell_edge_length
    run_and_filenames_split = [
        run_and_filename.split("/", 1)
        for run_and_filename in config["run_filenames"]
    ]

    for run, filename in run_and_filenames_split:
        network_for_sim_path = config["load_path"] + run + "/"

        for index, bond_radius in zip(
            network_index, config["bond_radii"]
        ):
            sim, sim_normalize = fdtd_sims.get_sim_network_r_t(
                network_for_sim_path=network_for_sim_path + filename + "_for_sim",
                refr_index_medium=index,
                conductivity_medium=conductivity_medium,
                bond_radius=bond_radius,
                runtime_f_min=runtime_f_min,
                freq0_nat_units=freq0_nat_units,
                relative_freq_range=relative_freq_range,
                relative_freqw_planewave=relative_freqw_planewave,
                supercell_edge_length=supercell_edge_length,
                slab_width=slab_width,
                slab_thickness=slab_thickness,
                source_spatial_width=source_spatial_width,
                monitor_spatial_width=monitor_spatial_width,
                buffer_width=buffer_width,
                target_orientation=target_orientation,
                propagation_direction="z",
                adaptive_grid=True,
                yee_grid_spacing=1 / 3,
                tfsf_source=False,
            )
            task_name = (
                f"{network_type}/{run}/{filename}"
                f"_r_t_n_{index}_br_{bond_radius}"
            )
            sim_dict[task_name] = sim
            print(f"Adding simulation for {network_type} network: {filename}")

        if f"{network_type}/{network_type}_ps_normalize" not in sim_dict:
            sim_dict[f"{network_type}/{network_type}_ps_normalize"] = (
                sim_normalize
            )

expected_task_count = 2 * 3 * len(network_index) + len(network_configs)
if len(sim_dict) != expected_task_count:
    raise RuntimeError(
        f"Expected {expected_task_count} simulations, got {len(sim_dict)}"
    )

sim_batch = fdtd_sims.run_multiple_sims(
    sim_dict, sim_data_root, batch_name="batch_1"
)

for task_name, task_id in sim_batch.task_ids.items():
    task_path = os.path.join(sim_data_root, task_name + ".hdf5")
    os.makedirs(os.path.dirname(task_path), exist_ok=True)
    web.download(task_id, path=task_path)