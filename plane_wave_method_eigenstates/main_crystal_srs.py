# import my modules
import solvers
import geometries
import k_vectors

#C:\Users\HemmannF\OneDrive - Université de Fribourg\writing\paper_photonic_states\data\networks\structures\disordered
#data/networks/structures/disordered


data_path = "data/eigenstates_plane_wave_method/crystals/srs/"
filename = "srs_n_3.6_bond_radius_0.4_60_bands_64_resolution"

network_index = 3.6
bond_radius = 0.4
num_modes = 60
resolution = 64

# get lattice
geometry_lattice = geometries.bcc_geometry_lattice()

geometry = geometries.srs_unit_cell_rods(
        network_index=network_index,
        bond_radius=bond_radius,
    )

k_points = k_vectors.bcc_k_points_total_band_structure()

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




filename = "srs_n_1.5_bond_radius_0.54_60_bands_64_resolution"

network_index = 1.5
bond_radius = 0.54
num_modes = 60
resolution = 64

# get lattice
geometry_lattice = geometries.bcc_geometry_lattice()

geometry = geometries.srs_unit_cell_rods(
        network_index=network_index,
        bond_radius=bond_radius,
    )

k_points = k_vectors.bcc_k_points_total_band_structure()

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
