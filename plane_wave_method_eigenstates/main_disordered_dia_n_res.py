import multiprocessing
import logging

import geometries
import k_vectors
import solvers


dia_load_path = (
    r"../../../structure_analysis/structures/for_simulation/"
    r"local_relaxation/random/dia/"
)
dia_mpb_data_path = (
    r"../../../photonics/mpb_band_structures/band_structure_data/"
    r"local_relaxation/random/dia/"
)
dia_run_filenames = [
    "run_1/dia_beta_0.0626_t_max_0.0267_t_gradient_0.0044",
]
dia_supercell_edge_length = 2.3094 * 3


network_index = [3.6]
dia_bond_radius = [0.26]
dia_num_modes = [400]

background_index = 1
mesh_size = 3
target_freq = 0.0
resolution_factors = [4, 5, 7, 9, 11]

save_fields = False
rectify_fields = False
save_mode_properties = True
specific_modes_store_fields = None
mode_store_field_lims=(20, 30)

# Each job can use substantial memory. Increase this only after confirming
# that the available memory can support more workers.
process_count = 6

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(processName)s %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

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
    if not len(run_filenames) == 1:
        raise ValueError(f"{topology} must have exactly one run filename.")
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
            for resolution_factor in resolution_factors:
                resolution = round(
                    resolution_factor * supercell_edge_length
                )
                save_filename = (
                    f"{network_filename}_n_{current_network_index}"
                    f"_br_{current_bond_radius}_3_gamma_to_x"
                    f"_res_{resolution_factor}"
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


def run_simulation(arguments):
    """Run one simulation and identify failures by their output filename."""
    save_path = arguments[3]
    save_filename = arguments[4]
    job_name = save_path + save_filename

    logger.info("Starting simulation: %s", job_name)
    try:
        solvers.solve_geometry_and_save_fields(*arguments)
    except Exception:
        logger.exception("Simulation failed: %s", job_name)
        raise
    logger.info("Finished simulation: %s", job_name)


if __name__ == "__main__":
    arguments = []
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

    expected_simulation_count = (
        len(network_index) * len(resolution_factors)
    )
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
        pool.map(run_simulation, arguments)