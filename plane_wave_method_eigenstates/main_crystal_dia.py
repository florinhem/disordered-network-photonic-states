# import my modules
import solvers
import geometries
import k_vectors


data_path = "data/eigenstates_plane_wave_method/crystals/dia/"
filename = "dia_n_3.6_bond_radius_0.26_60_bands_64_resolution"

network_index = 3.6
bond_radius = 0.26
num_modes = 60
resolution = 64

# get lattice
geometry_lattice = geometries.fcc_geometry_lattice()

geometry = geometries.dia_unit_cell_rods(
        network_index=network_index,
        bond_radius=bond_radius,
    )

k_points = k_vectors.fcc_k_points_total_band_structure()

ms = solvers.solve_geometry_and_save_fields(k_points,
                                    geometry,
                                    geometry_lattice,
                                    data_path,
                                    filename+"_band_structure",
                                    num_modes=num_modes, 
                                    resolution=resolution,
                                    background_index=1,
                                    mesh_size=3,
                                    target_freq=0.0,
                                    save_fields=False,
                                    rectify_fields=False,
                                    mode_store_field_lims=(0, 6),
                                    specific_modes_store_fields=None,
                                    save_mode_properties=True,)



filename = "dia_n_1.5_bond_radius_0.35_60_bands_64_resolution"

network_index = 1.5
bond_radius = 0.35
num_modes = 60
resolution = 64

# get lattice
geometry_lattice = geometries.fcc_geometry_lattice()

geometry = geometries.dia_unit_cell_rods(
        network_index=network_index,
        bond_radius=bond_radius,
    )

k_points = k_vectors.fcc_k_points_total_band_structure()

ms = solvers.solve_geometry_and_save_fields(k_points,
                                    geometry,
                                    geometry_lattice,
                                    data_path,
                                    filename+"_band_structure",
                                    num_modes=num_modes, 
                                    resolution=resolution,
                                    background_index=1,
                                    mesh_size=3,
                                    target_freq=0.0,
                                    save_fields=False,
                                    rectify_fields=False,
                                    mode_store_field_lims=(0, 6),
                                    specific_modes_store_fields=None,
                                    save_mode_properties=True,)
