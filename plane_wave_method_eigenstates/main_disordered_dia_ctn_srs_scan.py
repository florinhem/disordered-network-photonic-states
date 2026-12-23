import multiprocessing

import geometries
import k_vectors
import solvers


ctn_load_path = (
    "data/networks/structures/disordered/ctn/"
)
ctn_mpb_data_path = (
    "data/eigenstates_plane_wave_method/disordered/ctn/"
)
ctn_run_filenames = [
    "run_1/ctn_beta_0.0435_t_max_0.0238_t_gradient_0.0206",
    "run_1/ctn_beta_0.1083_t_max_0.0552_t_gradient_0.0193",
]
ctn_supercell_edge_length = 3.7033 * 2

dia_load_path = (
    "data/networks/structures/disordered/dia/"
)
dia_mpb_data_path = (
    "data/eigenstates_plane_wave_method/disordered/dia/"
)
dia_run_filenames = [
    "run_1/dia_beta_0.0626_t_max_0.0267_t_gradient_0.0044",
    "run_1/dia_beta_0.0259_t_max_0.0210_t_gradient_0.0123",
]
dia_supercell_edge_length = 2.3094 * 3


srs_load_path = (
    "data/networks/structures/disordered/srs/"
)
srs_mpb_data_path = (
    "data/eigenstates_plane_wave_method/disordered/srs/"
)
srs_run_filenames = [
    "run_3/srs_beta_0.0463_t_max_0.0146_t_gradient_0.0172",
    "run_3/srs_beta_2.2710_t_max_1.0718_t_gradient_1.1336",
]
srs_supercell_edge_length = 2.8284 * 3


network_index = [1.5, 2.5, 3.6] # [1.5, 2.0, 2.5, 3.0, 3.6]

#ctn_bond_radius = [0.41, 0.37, 0.35, 0.31, 0.3]
#ctn_num_modes = [350, 350, 350, 300, 300]
#dia_bond_radius = [0.35, 0.32, 0.3, 0.27, 0.26]
#dia_num_modes = [400, 400, 400, 350, 350]
#srs_bond_radius = [0.54, 0.5, 0.47, 0.42, 0.4]
#srs_num_modes = [250, 250, 250, 200, 200]

ctn_bond_radius = [0.41, 0.35, 0.3]
ctn_num_modes =   [350,  350,  350]
dia_bond_radius = [0.35, 0.3,  0.26]
dia_num_modes =   [400,  400,  400]
srs_bond_radius = [0.54, 0.47, 0.4]
srs_num_modes =   [250,  250,  250]

background_index = 1
mesh_size = 3
target_freq = 0.0
resolution_factors = {
    "ctn": 8,
    "dia": 8,
    "srs": 8,
}

save_fields = False
rectify_fields = False
save_mode_properties = True
specific_modes_store_fields = None
mode_store_field_lims=(20, 30)

process_count = 6

geometry_lattice = geometries.cub_geometry_lattice()
k_points = k_vectors.cub_three_points_Gamma_to_X()


def add_simulation_arguments(
    arguments,
    topology,
    load_path,
    mpb_data_path,
    run_filenames,
    supercell_edge_length,
    bond_radius,
    num_modes,
):
    if not len(run_filenames) == 2:
        raise ValueError(f"{topology} must have exactly two run filenames.")
    if not len(network_index) == len(bond_radius) == len(num_modes):
        raise ValueError(
            f"{topology} network_index, bond_radius, and num_modes "
            "must have equal lengths."
        )
    if any(value is None for value in bond_radius + num_modes):
        raise ValueError(
            f"Replace the {topology} bond-radius and num-modes placeholders "
            "before running the scan."
        )
    if any("INSERT_" in filename for filename in run_filenames):
        raise ValueError(
            f"Replace the {topology} run-filename placeholders before running "
            "the scan."
        )

    resolution = round(resolution_factors[topology] * supercell_edge_length)

    for run_filename in run_filenames:
        run_directory, network_filename = run_filename.split("/", 1)
        for current_network_index, current_bond_radius, current_num_modes in zip(
            network_index, bond_radius, num_modes
        ):
            geometry = geometries.disordered_network(
                load_path_filename=load_path + run_filename + "_for_sim",
                network_index=current_network_index,
                bond_radius=current_bond_radius,
                supercell_edge_length=supercell_edge_length,
            )
            save_path = mpb_data_path + run_directory + "/"
            save_filename = (
                f"{network_filename}_n_{current_network_index}"
                f"_br_{current_bond_radius}_3_gamma_to_x"
            )
            arguments.append(
                (
                    k_points,
                    geometry,
                    geometry_lattice,
                    save_path,
                    save_filename,
                    current_num_modes,
                    resolution,
                    background_index,
                    mesh_size,
                    target_freq,
                    save_fields,
                    rectify_fields,
                    mode_store_field_lims,
                    save_mode_properties,
                    specific_modes_store_fields,
                )
            )


if __name__ == "__main__":
    arguments = []
    add_simulation_arguments(
        arguments,
        "ctn",
        ctn_load_path,
        ctn_mpb_data_path,
        ctn_run_filenames,
        ctn_supercell_edge_length,
        ctn_bond_radius,
        ctn_num_modes
    )
    add_simulation_arguments(
        arguments,
        "dia",
        dia_load_path,
        dia_mpb_data_path,
        dia_run_filenames,
        dia_supercell_edge_length,
        dia_bond_radius,
        dia_num_modes,
    )
    add_simulation_arguments(
        arguments,
        "srs",
        srs_load_path,
        srs_mpb_data_path,
        srs_run_filenames,
        srs_supercell_edge_length,
        srs_bond_radius,
        srs_num_modes,
    )

    expected_simulation_count = 18
    if len(arguments) != expected_simulation_count:
        raise RuntimeError(
            f"Expected {expected_simulation_count} simulations, "
            f"but prepared {len(arguments)}."
        )

    print(
        f"Starting pool for {len(arguments)} simulations "
        f"using {process_count} processes"
    )

    with multiprocessing.Pool(
        processes=process_count,
        maxtasksperchild=1,
    ) as pool:
        pool.map(solvers.solve_geometry_and_save_fields, arguments)