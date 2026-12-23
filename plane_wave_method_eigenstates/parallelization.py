import meep as mp
import numpy as np
import multiprocessing

# import my modules
import geometries
import solvers



def solve_multiple_geometries_and_save_fields(
        k_points,
        geometry_vec,
        geometry_lattice,
        save_path_vec,
        save_filename_vec,
        num_modes=80, 
        resolution=64,
        background_index=1,
        mesh_size=3,
        target_freq=0.0,
        save_fields=False,
        rectify_fields=True,
        mode_store_field_lims=(20, 30),
        save_mode_properties=False,
        specific_modes_store_fields=None,):
    """ Solve multiple disordered networks in parallel. """
        
    arguments = []
        
    for geometry, save_path, save_filename in zip(geometry_vec, 
                                                  save_path_vec, 
                                                  save_filename_vec):
        current_tuple = (k_points,
                         geometry,
                         geometry_lattice,
                         save_path,
                         save_filename,
                         num_modes, 
                         resolution,
                         background_index,
                         mesh_size,
                         target_freq,
                         save_fields,
                         rectify_fields,
                         mode_store_field_lims,
                         save_mode_properties,
                         specific_modes_store_fields)

        arguments.append(current_tuple)

    if __name__ == "__main__":
        print("Starting pool")
        with multiprocessing.Pool(processes=len(arguments)) as pool:
            # Run my_function with each set of arguments in parallel
            pool.starmap(solvers.solve_geometry_and_save_fields, arguments)

    return


def solve_multiple_disordered_networks(
        load_path,
        save_path,
        filenames,
        k_points,
        network_index = 3.6, 
        bond_radius = 0.26, 
        supercell_edge_length=6.9282032302755105,
        geometry_lattice=None,  
        num_modes=10, 
        resolution=32,
        background_index=1,
        mesh_size=3):
    """ Solve multiple disordered networks in parallel. """
    
    # get lattice
    if geometry_lattice is None:
        geometry_lattice = geometries.cub_geometry_lattice(
            cell_edge_length=supercell_edge_length)
        
    arguments = []
        
    for filename in filenames:
        current_tuple = (load_path, save_path, filename, k_points, 
                         network_index, bond_radius, supercell_edge_length, 
                         geometry_lattice, num_modes, resolution, 
                         background_index, mesh_size)

        arguments.append(current_tuple)

    if __name__ == "__main__":
        print("Starting pool")
        with multiprocessing.Pool(processes=len(arguments)) as pool:
            # Run my_function with each set of arguments in parallel
            pool.starmap(solvers.solve_disordered_network, arguments)

    return


def get_closest_modes(k_points, 
                      target_freqs, 
                      geometry,
                      geometry_lattice,
                      resolution=32, 
                      background_index=1, 
                      mesh_size=3):
    """ Get the closest modes for multiple target frequencies and k points. """

    # For each target frequency and each k point, create a single mode mode
    # solver object and run them in parallel
    arguments = []

    for target_freq in target_freqs:
        for k_point in k_points:
            current_tuple = (k_point, target_freq, geometry, 
                             geometry_lattice, 
                             resolution, background_index, mesh_size)

            arguments.append(current_tuple)

    closest_modes = []

    if __name__ == "__main__":
        print("Starting pool")
        with multiprocessing.Pool(processes=len(arguments)) as pool:
            # Run my_function with each set of arguments in parallel
            for closest_mode in pool.starmap(solvers.solve_single_mode, arguments):
                closest_modes.append(closest_mode)
            #closest_modes = pool.starmap(solvers.solve_single_mode, arguments)

            print(type(closest_modes))

            # Reshape the list of closest modes to a 2d array with shape such 
            # that the target frequencies are the rows and the k points are the
            # columns
            closest_modes = np.array(closest_modes).reshape(
                len(target_freqs), len(k_points))

            return closest_modes


def find_mode_gap_freqs(closest_modes):
    """ Find the mode gap frequencies from the closest modes calculated for
    different target frequencies (rows) and k points (columns). """

    # Iterate through the rows (excluding the last 3 since we're checking groups of 4 rows)
    for i in range(closest_modes.shape[0] - 3):
        row_1 = closest_modes[i]
        row_2 = closest_modes[i + 2]
        
        # Check if the pattern (row_1, row_1, row_2, row_2) is found
        if (
            np.array_equal(closest_modes[i], closest_modes[i + 1]) and
            np.array_equal(closest_modes[i + 2], closest_modes[i + 3]) and
            not np.array_equal(closest_modes[i], closest_modes[i + 2])
        ):
            return row_1, row_2
    
    # If no pattern is found
    return None, None


def get_band_gap_from_single_mode_solvers(
        k_points,
        geometry,
        geometry_lattice,  
        resolution=32, 
        background_index=1,
        mesh_size=3, 
        expected_gap_edges=np.array([0.22, 0.27]) / (np.sqrt(3) / 4)):
    """ Get mode gap from multiple single mode solvers. """

    # Create first list of target frequencies by dividing the expected gap into
    # five parts and using the edges of these parts as target frequencies
    target_freqs = np.linspace(expected_gap_edges[0], 
                               expected_gap_edges[1], 
                               6)[1:-1]
    
    # Get the closest modes for multiple target frequencies and k points
    print("Getting first run closest modes")
    closest_modes = get_closest_modes(k_points, target_freqs, geometry, 
                                      geometry_lattice, resolution, 
                                      background_index, mesh_size)
    
    # Find the band gap frequencies from the closest modes
    if closest_modes is not None:
        mode_1, mode_2 = find_mode_gap_freqs(closest_modes)
    else:
        print("No modes found, something is wrong.")

    # If no mode gap was found, increase frequency resolution
    if mode_1 is None and mode_2 is None:
        print("No band gap found. Increasing frequency resolution.")

        target_freqs_in_between = np.linspace(expected_gap_edges[0], 
                                   expected_gap_edges[1], 
                                   11)[1:-1][::2]
        
        closest_modes_in_between = get_closest_modes(
            k_points, target_freqs_in_between, geometry, geometry_lattice,
            resolution, background_index, mesh_size)
        
        # Concatenate the two sets of closest modes and sort them by frequency
        closest_modes = np.concatenate(
            (closest_modes, closest_modes_in_between), axis=0)
        closest_modes = np.sort(closest_modes, axis=0)

        # Find the band gap frequencies from the closest modes
        mode_1, mode_2 = find_band_gap_freqs(closest_modes)

    # Determine lower and upper band gap frequencies, mid-gap frequency and 
    # relative gap width
    if mode_1 is not None and mode_2 is not None:

        lower_mode_freq = np.max(mode_1)
        upper_mode_freq = np.min(mode_2)
        mid_gap_freq = (lower_mode_freq + upper_mode_freq) / 2
        relative_gap_width = (upper_mode_freq - lower_mode_freq) / mid_gap_freq

        print("Band gap found.")
        print("Lower mode frequency: ", lower_mode_freq)
        print("Upper mode frequency: ", upper_mode_freq)
        print("Mid-gap frequency: ", mid_gap_freq)
        print("Relative gap width: ", relative_gap_width)

        return [lower_mode_freq, upper_mode_freq, mid_gap_freq, 
                relative_gap_width]

    else:
        print("No band gap found.")
        return None