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

#C:\Users\HemmannF\OneDrive - Université de Fribourg\writing\paper_photonic_states\data\networks\structures\crystals

ctn_load_path = (
    "data/networks/structures/crystals/ctn/"
)
ctn_sim_data_path = (
    "data/reflectances_fdtd/crystals/ctn/"
)
ctn_run_filenames = [
    "ctn_224_vertices",
]

network_type = "ctn"
ctn_supercell_edge_length = 3.7033 * 2
ctn_bond_radius = [0.41, 0.3]

dia_load_path = (
    "data/networks/structures/crystals/dia/"
)
dia_sim_data_path = (
    "data/reflectances_fdtd/crystals/dia/"
)
dia_run_filenames = [
    "dia_216_vertices",
]
dia_supercell_edge_length = 2.3094 * 3
dia_bond_radius = [0.35, 0.26]

srs_load_path = (
    "data/networks/structures/crystals/srs/"
)
srs_sim_data_path = (
    "data/reflectances_fdtd/crystals/srs/"
)
srs_run_filenames = [
    "srs_216_vertices",
]
srs_supercell_edge_length = 2.8284 * 3

# the slab width should always equal to the supercell_edge_length

network_index = [1.5, 3.6]
srs_bond_radius = [0.54, 0.4]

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

    for filename in config["run_filenames"]:

        for index, bond_radius in zip(
            network_index, config["bond_radii"]
        ):
            sim, _ = fdtd_sims.get_sim_network_r_t(
                network_for_sim_path=config["load_path"] + filename + "_for_sim",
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
                f"{network_type}/{filename}"
                f"_r_t_n_{index}_br_{bond_radius}"
            )
            sim_dict[task_name] = sim
            print(f"Adding simulation for {network_type} network: {filename}")

expected_task_count = 3 * len(network_index)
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


suffix_map = {
    ".hdf5": "_r_t_only.hdf5",
}

for config in network_configs:
    network_type = config["network_type"]
    parent_folder = Path(config["sim_data_path"])
    normalization_task_name = f"{network_type}_ps_normalize"
    sim_data_normalize = fdtd_sims.load_sim_from_file(
        str(parent_folder) + os.sep, normalization_task_name
    )

    for input_file in parent_folder.rglob("*.hdf5"):
        input_name = input_file.name

        if (
            input_name.endswith("_r_t_only.hdf5")
            or input_name == normalization_task_name + ".hdf5"
        ):
            continue

        matching_suffix = next(
            (s for s in suffix_map if input_name.endswith(s)),
            None
        )

        if matching_suffix is None:
            continue

        output_name = input_name.replace(
            matching_suffix,
            suffix_map[matching_suffix]
        )

        output_file = input_file.with_name(output_name)

        if output_file.exists():
            print(f"Skipping: {input_file}")
            continue

        print(f"Processing {network_type}: {input_file}")

        folder_path = str(input_file.parent) + os.sep
        filename = input_file.stem

        sim_data = fdtd_sims.load_sim_from_file(folder_path, filename)
        fdtd_sims.save_r_t_from_sim_data(
            sim_data,
            sim_data_normalize,
            save_path=folder_path,
            filename=filename,
        )