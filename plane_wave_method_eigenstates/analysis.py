# import modules
import meep as mp
from meep import mpb
import numpy as np

from scipy.ndimage import map_coordinates
from numpy.fft import fftn, ifftn

# import my modules
import geometries
import k_vectors
import plotting_saving
import matplotlib.pyplot as plt
import solvers
import io
import sys


def norm_squared_field(
        fields,
        k_point_nr,
        mode_nr,
        min_mode_store_field=0,
    ):

    if min_mode_store_field > 0:
        mode_nr -= min_mode_store_field

    field_x = fields[k_point_nr, mode_nr, 0, ...]
    field_y = fields[k_point_nr, mode_nr, 1, ...]
    field_z = fields[k_point_nr, mode_nr, 2, ...]

    norm_squared_fields = np.linalg.norm([field_x, field_y, field_z], axis=0)**2

    return norm_squared_fields


def calculate_concentration_factor(
        k_point_nr,
        mode_nr,
        efields,
        eps,
        min_mode_store_field=0,
    ):
    """Calculate the concentration factor as defined in eq. 2, chapter 5 of
    Joannopoulos John."""

    if min_mode_store_field > 0:
        mode_nr -= min_mode_store_field

    eps_mean = np.mean(eps)

    # compute the norm of the field at each point
    norm_squared_efields = norm_squared_field(
        fields=efields,
        k_point_nr=k_point_nr,
        mode_nr=mode_nr)

    # separate the high and low epsilon regions
    high_eps = np.where(eps > eps_mean, eps, 0)
    low_eps = np.where(eps <= eps_mean, eps, 0)

    energy_high_eps_matrix = high_eps * norm_squared_efields
    energy_low_eps_matrix = low_eps * norm_squared_efields 

    energy_high_eps = np.sum(energy_high_eps_matrix)
    energy_low_eps = np.sum(energy_low_eps_matrix)
  
    print("energy_high_eps = ", np.round(energy_high_eps,2))
    print("energy_low_eps = ", np.round(energy_low_eps,2))

    # Element-wise multiplication and sum for total energy
    energy_total = energy_high_eps + energy_low_eps

    concentration_factor = (
        energy_high_eps/ energy_total)

    return concentration_factor


def calculate_ipr(k_point_nr,
        mode_nr,
        efields,
        min_mode_store_field=0,
    ):
    """Calculate the inverse participation ratio as defined in eq. 6 in 
    10.1038/s41598-018-29996-1 or eq. 6 in 10.31349/RevMexFis.67.285. """

    if min_mode_store_field > 0:
        mode_nr -= min_mode_store_field

    norm_squared_efields = norm_squared_field(
        fields=efields,
        k_point_nr=k_point_nr,
        mode_nr=mode_nr
    )

    # the IPR is the ratio of the sum of the fourth power of the norm of the 
    # field to the square of the sum of the square of the norm of the field
    ipr = np.sum(norm_squared_efields**2) / (np.sum(norm_squared_efields)**2)

    return ipr


def calculate_hfield_efield_energies(
        k_point_nr,
        mode_nr,
        efields,
        hfields,
        eps,
        min_mode_store_field=0,
    ):
    """Calculate the energy densities of the electric and magnetic fields as in 
    eq. 24, chapter 2 in Joannopoulos John."""

    if min_mode_store_field > 0:
        mode_nr -= min_mode_store_field

    norm_squared_efields = norm_squared_field(
        fields=efields,
        k_point_nr=k_point_nr,
        mode_nr=mode_nr
    )

    norm_squared_hfields = norm_squared_field(
        fields=hfields,
        k_point_nr=k_point_nr,
        mode_nr=mode_nr
    )

    efield_energy_matrix = eps * norm_squared_efields
    efield_energy = np.sum(efield_energy_matrix)

    hfield_energy = np.sum(norm_squared_hfields)

    energy_ratio = efield_energy/hfield_energy

    return hfield_energy, efield_energy, energy_ratio


def calculate_poynting_vector_integral(
        k_point_nr,
        mode_nr,
        efields,
        hfields,
        min_mode_store_field=0,
    ):
    """Calculate the Poynting vector for a given mode and k point as in eq. 25
    in chapter 2 of Joannopoulos John."""

    if min_mode_store_field > 0:
        mode_nr -= min_mode_store_field

    efields_vector = efields[k_point_nr, mode_nr, ...]
    hfields_vector = hfields[k_point_nr, mode_nr, ...]
    efields_vector_conjugated = np.conjugate(efields_vector)

    poynting_vector_field = np.real(np.cross(
        efields_vector_conjugated,
        hfields_vector,
        axis=0
    ))

    poynting_vector_integral = np.sum(poynting_vector_field, axis=(1, 2, 3))

    return poynting_vector_integral


def calculate_group_velocity(
        k_point_nr,
        mode_nr,
        efields,
        hfields,
        eps,
        min_mode_store_field=0,
    ):
    """Calculate the group velocity as the ratio of the Poynting vector
    integral and the total energy density of the mode, as in eq. 27 in
    chapter 3 of Joannopoulos John."""

    if min_mode_store_field > 0:
        mode_nr -= min_mode_store_field

    hfield_energy, efield_energy, _ = calculate_hfield_efield_energies(
        k_point_nr=k_point_nr,
        mode_nr=mode_nr,
        efields=efields,
        hfields=hfields,
        eps=eps
    )

    poynting_vector_integral = calculate_poynting_vector_integral(
        k_point_nr=k_point_nr,
        mode_nr=mode_nr,
        efields=efields,
        hfields=hfields
    )

    group_velocity = poynting_vector_integral / (efield_energy+hfield_energy)

    return group_velocity


def calculate_optical_chirality(
        k_point_nr,
        mode_nr,
        efields,
        hfields,
        min_mode_store_field=0,
    ):
    """Calculate the optical chirality as in eq. 1 of 
    10.1103/PhysRevLett.104.163901"""

    if min_mode_store_field > 0:
        mode_nr -= min_mode_store_field

    efield_x = efields[k_point_nr, mode_nr, 0, ...]
    efield_y = efields[k_point_nr, mode_nr, 1, ...]
    efield_z = efields[k_point_nr, mode_nr, 2, ...]

    hfield_x = hfields[k_point_nr, mode_nr, 0, ...]
    hfield_y = hfields[k_point_nr, mode_nr, 1, ...]
    hfield_z = hfields[k_point_nr, mode_nr, 2, ...]

    # calculate the scalar product of the complex conjugate of the efield and
    # the hfield
    e_star_h_scalar_product = (np.conj(efield_x) * hfield_x 
                               + np.conj(efield_y) * hfield_y 
                               + np.conj(efield_z) * hfield_z)
    
    optical_chirality_matrix = - np.imag(e_star_h_scalar_product)

    # normalize the optical chirality by the mean electric field intensity
    mean_efield_intensity = np.mean(np.abs(efield_x)**2 
                                    + np.abs(efield_y)**2 
                                    + np.abs(efield_z)**2)
    optical_chirality_matrix /= mean_efield_intensity

    return optical_chirality_matrix


def get_correlation_length(distances, correlation_1d, threshold=np.exp(-1)):
    # find the first index where the correlation drops below the threshold
    # np.argmax returns the first True value in a boolean array
    cross_idx = np.argmax(correlation_1d < threshold)
    
    # if it never drops below the threshold, return max distance
    if cross_idx == 0 and correlation_1d[0] >= threshold:
        return distances[-1]
        
    # for better precision, linearly interpolate between the two points 
    # surrounding the crossing
    x1, x2 = distances[cross_idx - 1], distances[cross_idx]
    y1, y2 = correlation_1d[cross_idx - 1], correlation_1d[cross_idx]
    
    # linear interpolation formula to find exact x where y = threshold
    correlation_length = x1 + (threshold - y1) * (x2 - x1) / (y2 - y1)
    return correlation_length


def sample_correlations_along_lattice_axes(eps, 
                                           E_sq, 
                                           optical_chirality, 
                                           geometry_lattice,
                                           axes_lattice,
                                           num_samples=51):
    """
    Computes auto- and cross-correlations of three 3D fields and samples them
    along a list of axes defined in the lattice basis.
    """

    # write the lattice vectors into a 3x3 numpy array
    lattice_basis = np.array([geometry_lattice.b1, 
                              geometry_lattice.b2, 
                              geometry_lattice.b3]).T
    
    # ensure axes_lattice is a 2D numpy array even if a single axis is passed
    axes_lattice = np.atleast_2d(np.array(axes_lattice, dtype=float))

    # calculate the Cartesian norm for each axis to find the global max distance
    cartesian_norms = np.array([np.linalg.norm(lattice_basis @ ax) for ax in axes_lattice])
    
    if np.any(cartesian_norms == 0):
        raise ValueError("Axes cannot contain a zero vector.")
        
    # the maximal distance to sample is half the length of the longest axis in Cartesian space
    max_dist = 0.5 * np.min(cartesian_norms)
    
    # define the common distances vector
    distances = np.linspace(0, max_dist, num_samples)

    # verify shapes
    shape = eps.shape
    if not (E_sq.shape == shape and optical_chirality.shape == shape):
        raise ValueError("All scalar fields must have the same shape.")
    grid_shape = np.array(shape)

    # subtract the mean values from all fields to get the fluctuations
    eps -= np.mean(eps)
    E_sq -= np.mean(E_sq)
    optical_chirality -= np.mean(optical_chirality)

    nr_grid_points = eps.size

    # compute 3D FFTs of the fields
    F_eps = fftn(eps)
    F_E_sq = fftn(E_sq)
    F_opt_chir = fftn(optical_chirality)

    # compute Auto-correlations in real space via IFFT (taking the real part)
    # Divide by nr_grid_points to convert the sum of products into a mean (covariance)
    corr_E_sq_E_sq = ifftn(F_E_sq.conj() * F_E_sq).real / nr_grid_points
    corr_opt_chir_opt_chir = ifftn(F_opt_chir.conj() * F_opt_chir).real / nr_grid_points

    # compute Cross-correlations
    corr_eps_E_sq   = ifftn(F_eps.conj() * F_E_sq).real / nr_grid_points
    corr_eps_opt_chir = ifftn(F_eps.conj() * F_opt_chir).real / nr_grid_points
    corr_E_sq_opt_chir   = ifftn(F_E_sq.conj() * F_opt_chir).real / nr_grid_points

    # normalize all correlations by the product of the fields' standard 
    # deviations
    std_eps = np.std(eps)
    std_E_sq = np.std(E_sq)
    std_opt_chir = np.std(optical_chirality)
    corr_E_sq_E_sq /= (std_E_sq * std_E_sq)
    corr_opt_chir_opt_chir /= (std_opt_chir * std_opt_chir)
    corr_eps_E_sq /= (std_eps * std_E_sq)
    corr_eps_opt_chir /= (std_eps * std_opt_chir)
    corr_E_sq_opt_chir /= (std_E_sq * std_opt_chir)

    # initialize dictionaries to collect results for each axis
    results = {
        'E_sq_E_sq_corr': [],
        'opt_chir_opt_chir_corr': [],
        'eps_E_sq_corr': [],
        'eps_opt_chir_corr': [],
        'E_sq_opt_chir_corr': []
    }

    E_sq_E_sq_corr_length_mean = 0
    opt_chir_opt_chir_corr_length_mean = 0

    # iterate over each requested axis
    for i, axis in enumerate(axes_lattice):
        # scale the lattice axis so that a step of 1 corresponds to 1 Cartesian unit
        fractional_direction = axis / cartesian_norms[i]
        
        # Shape of fractional_coords: (3, num_samples)
        fractional_coords = np.outer(fractional_direction, distances)
        
        # Multiply by the grid shape to get grid indices
        grid_indices = fractional_coords * grid_shape[:, np.newaxis]

        # Interpolate the 3D correlation arrays at the calculated grid indices
        # mode='wrap' strictly enforces the periodic boundary conditions
        results['E_sq_E_sq_corr'].append(map_coordinates(corr_E_sq_E_sq, grid_indices, mode='wrap'))
        results['opt_chir_opt_chir_corr'].append(map_coordinates(corr_opt_chir_opt_chir, grid_indices, mode='wrap'))
        results['eps_E_sq_corr'].append(map_coordinates(corr_eps_E_sq, grid_indices, mode='wrap'))
        results['eps_opt_chir_corr'].append(map_coordinates(corr_eps_opt_chir, grid_indices, mode='wrap'))
        results['E_sq_opt_chir_corr'].append(map_coordinates(corr_E_sq_opt_chir, grid_indices, mode='wrap'))

        E_sq_E_sq_corr_length_mean += get_correlation_length(distances, results['E_sq_E_sq_corr'][-1])/len(axes_lattice)
        opt_chir_opt_chir_corr_length_mean += get_correlation_length(distances, results['opt_chir_opt_chir_corr'][-1])/len(axes_lattice)

    # stack lists into 2D numpy arrays along a new first axis
    correlations = {key: np.stack(val_list, axis=0) for key, val_list in results.items()}
    
    # append the common distances vector
    correlations['distances'] = distances
    correlations['E_sq_E_sq_corr_length'] = E_sq_E_sq_corr_length_mean
    correlations['opt_chir_opt_chir_corr_length'] = opt_chir_opt_chir_corr_length_mean

    return correlations


def calculate_size_of_band_gap(
        freq_array
    ):

    freq_array=freq_array.flatten()
    freq_array = np.sort(freq_array)
    freq_array = np.unique(freq_array)

    # Find the biggest distance between two frequencies
    freq_diff = np.diff(freq_array)

    max_diff_index = np.argmax(freq_diff)

    freq_below_gap = freq_array[max_diff_index]
    freq_above_gap = freq_array[max_diff_index + 1]

    mid_gap=(freq_above_gap + freq_below_gap)/2

    band_gap = freq_above_gap - freq_below_gap 
    relative_band_gap = band_gap / mid_gap

    return [band_gap, relative_band_gap, freq_below_gap, freq_above_gap]


def calculate_band_gap_ratio(load_path, 
                             filename, 
                             freq_in_band_gap,
                             supercell_edge_length=1.0):
    """ Calculate and print the ratio of the band gap to the mid-gap frequency 
    for a given frequency within the band gap. """

    # load data
    freq_array = np.loadtxt(load_path + filename + ".txt")[:, 3:]
    freq_array/=supercell_edge_length

    # get smallest frequency above the band gap
    freq_above_band_gap = np.min(freq_array[freq_array > freq_in_band_gap])

    # get highest frequency below the band gap
    freq_below_band_gap = np.max(freq_array[freq_array < freq_in_band_gap])

    # get band gap
    band_gap = freq_above_band_gap - freq_below_band_gap

    # calculate mid-gap frequency
    mid_gap_freq = (freq_above_band_gap + freq_below_band_gap) / 2

    # calculate ratio
    ratio = band_gap / mid_gap_freq

    # calculate at which k point the minimal and maximal frequencies occur
    min_freq_k_point = np.where(freq_array == freq_below_band_gap)
    max_freq_k_point = np.where(freq_array == freq_above_band_gap)

    # print results
    print("Band gap: ", band_gap)
    print("Mid-gap frequency: ", mid_gap_freq)
    print("Band gap / mid-gap frequency ratio: ", ratio)
    print("Freq below band gap: ", freq_below_band_gap)
    print("Freq above band gap: ", freq_above_band_gap)
    print("Minimal frequency at k point: ", min_freq_k_point)
    print("Maximal frequency at k point: ", max_freq_k_point)

    return [band_gap, mid_gap_freq, ratio, freq_below_band_gap, 
            freq_above_band_gap, min_freq_k_point, max_freq_k_point]


def get_level_statistics(load_path, 
                         filename,
                         supercell_edge_length=1.0):
    """ Determine the level statistics of the band structure by calculating the
    ratio of frequency differences between the closest and the second-closest
    frequency as disucssed in 10.1103/PhysRevLett.126.090402. 
    """

    # load data
    freq_array = np.loadtxt(load_path + filename + ".txt")[:, 3:]
    freq_array/=supercell_edge_length

    nr_k_points = freq_array.shape[0]

    # for each k point and each mode, calculate the frequency differences 
    # between the mode frequency and the closest two mode frequencies at the 
    # same k point. Then calculate the ratio of the closest to the 
    # second-closest frequency difference.
    r_array = np.zeros((nr_k_points, freq_array.shape[1]))
    for k_point in range(nr_k_points):
        for mode_nr, freq in enumerate(freq_array[k_point, :]):

            # calculate the frequency differences to all other modes at the  
            # same k point
            freq_diffs = np.abs(freq_array[k_point, :] - freq)

            # sort the frequency differences
            sorted_freq_diffs = np.sort(freq_diffs)

            # get the closest and second-closest frequency differences
            closest_diff = sorted_freq_diffs[1]
            second_closest_diff = sorted_freq_diffs[2]

            # calculate the ratio of the closest to the second-closest  
            # frequency difference
            r_array[k_point, mode_nr] = closest_diff / second_closest_diff

    return r_array


def calculate_bond_radius(
        network_type="dia",
        network_index=3.6,
        background_index=1.0,
        k_points=k_vectors.cub_k_points_total_band_structure(),
        num_modes=4,
        resolution=32,
        mesh_size=3,
    ):

    print("network_type", network_type)

    if network_type=="dia":
        geometry_lattice=geometries.fcc_geometry_lattice()
    elif network_type=="srs":
        geometry_lattice=geometries.bcc_geometry_lattice()
    elif network_type=="srd":
        geometry_lattice=geometries.cub_geometry_lattice()
    elif network_type=="ctn":
        geometry_lattice=geometries.bcc_geometry_lattice()
    elif network_type=="pto":
        geometry_lattice=geometries.cub_geometry_lattice()
    elif network_type=="pto_fill_void":
        geometry_lattice=geometries.cub_geometry_lattice()
    elif network_type=="pto_half_fill_void":
        geometry_lattice=geometries.cub_geometry_lattice()
    else:
        print("Only dia, srs, srd, ctn, pto, pto_fill_void, pto_half_fill_void is able to calculate the bond_radius")
        return

    start_bond_radius=0.25
    bond_radius=start_bond_radius
    target_fill_fraction=background_index/(network_index+background_index)
    
    for k in [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20] :
        
        bond_radius_correction=start_bond_radius/(2**k)
        
        if network_type=="dia":
            geometry = geometries.diamond_unit_cell_rods(
                network_index=network_index,
                bond_radius=bond_radius,
                geometry_lattice=geometry_lattice
            )
        elif network_type=="srs":
            geometry = geometries.srs_unit_cell_rods(
                network_index=network_index,
                bond_radius=bond_radius,
                geometry_lattice=geometry_lattice
            )
        elif network_type=="srd":
            geometry = geometries.srd_unit_cell_rods(
                network_index=network_index,
                bond_radius=bond_radius,
                geometry_lattice=geometry_lattice
            )
        elif network_type=="ctn":
            geometry = geometries.ctn_unit_cell_rods(
                network_index=network_index,
                bond_radius=bond_radius,
                geometry_lattice=geometry_lattice
            )
        elif network_type=="pto":
            geometry = geometries.pto_unit_cell_rods(
                network_index=network_index,
                bond_radius=bond_radius,
                geometry_lattice=geometry_lattice
            )
        elif network_type=="pto_fill_void":
            geometry = geometries.pto_fill_void_unit_cell_rods(
                network_index=network_index,
                bond_radius=bond_radius,
                geometry_lattice=geometry_lattice
            )     
        elif network_type=="pto_half_fill_void":
            geometry = geometries.pto_half_fill_void_unit_cell_rods(
                network_index=network_index,
                bond_radius=bond_radius,
                geometry_lattice=geometry_lattice
            )   
        
        ms = solvers.solver(
            k_points,
            geometry,
            geometry_lattice=geometry_lattice,
            num_modes=num_modes,
            resolution=resolution,
            mesh_size=mesh_size,
            init_params=True)

        captured_output = io.StringIO()
        sys.stdout = captured_output

        ms.get_epsilon()

        sys.stdout = sys.__stdout__
        output_string = captured_output.getvalue()


        parts = output_string.split(" ")
        # Extract the last 7 characters
        if len(parts) == 12:
            eleventh_element = parts[10]
            fill_fraction = float(eleventh_element[:-1])/100
            print("==> fill_fraction:", fill_fraction)
        else:
            print("The string does not have 11 elements.")
            return

        epsilon=0.001
        if (np.abs(fill_fraction-target_fill_fraction)
                /target_fill_fraction<epsilon):
            print("We can approximate the bond_radius with less than", 
                  epsilon*100, "% error on the fill fraction. r=",bond_radius)
            return
        
        elif fill_fraction > target_fill_fraction:
            bond_radius -= bond_radius_correction
            
        else:
            bond_radius += bond_radius_correction
    
    print()
    print("We can approximate the bond_radius with more than ", epsilon*100, 
          "% error on the fill fraction. r=",bond_radius)
    return


def predict_bond_radius(
        network_type="dia",
        network_index=3.6,
        background_index=1.0,
    ):
    """
    We predict mathematically the bond radius with the formula that relates the 
    fill fraction with the cylinder fraction in the total volume of the 
    unitcell:
    \phi = r^2 * \pi * l * N_cyl / L^3 
    or
    r = \sqrt( \phi * L^3 / (\pi * l * N_cyl ) )
    """

    print("network_type", network_type)
    if network_type=="dia":
        cylindre_information=[
            (16, np.sqrt(3)/4)  
        ]
        unit_cell_length=1 

    elif network_type=="srs":
        cylindre_information=[
            (12, np.sqrt(2)/4) 
        ]
        unit_cell_length=1

    elif network_type=="srd":
        cylindre_information=[
            (6, 1/2),
            (12, np.sqrt(2)/4),
        ]
        unit_cell_length=1

    elif network_type=="ctn":
        x=0.2082
        V1=np.array([x,x,x])
        V2=np.array([3/8,0.0,1/4])
        D1=V1-V2
        L1=np.linalg.norm(D1)

        cylindre_information=[
            (48, L1) 
        ]
        unit_cell_length=1

    elif network_type=="pto":
        V1=np.array([1/4, 1/4, 1/4])
        V2=np.array([1/4, 0.0, 1/2])
        D1=V1-V2
        L1=np.linalg.norm(D1)

        cylindre_information=[
            (24, L1) 
        ]
        unit_cell_length=1

    elif network_type=="pto_fill_void":
        V1=np.array([1/4, 1/4, 1/4])
        V2=np.array([1/4, 0.0, 1/2])
        D1=V1-V2
        L1=np.linalg.norm(D1)

        V3=np.array([1/4, 1/4, 1/4])
        V4=np.array([1/2, 1/2, 1/2])
        D2=V3-V4
        L2=np.linalg.norm(D2)

        cylindre_information=[
            (24, L1),
            (8, L2)
        ]
        unit_cell_length=1

    elif network_type=="pto_half_fill_void":
        V1=np.array([1/4, 1/4, 1/4])
        V2=np.array([1/4, 0.0, 1/2])
        D1=V1-V2
        L1=np.linalg.norm(D1)

        V3=np.array([1/4, 1/4, 1/4])
        V4=np.array([1/2, 1/2, 1/2])
        D2=V3-V4
        L2=np.linalg.norm(D2)

        cylindre_information=[
            (24, L1),
            (4  , L2)
        ]
        unit_cell_length=1

    else:
        print("Only dia, srs, srd, ctn, pto, pto_fill_void, pto_half_fill_void are able to predict the bond_radius")
        return
    
    
    target_fill_fraction=background_index/(network_index+background_index)
    total_volume=target_fill_fraction*unit_cell_length**3

    combined_cylindre_length=0
    for (nr_of_cylindres_for_specific_coordination_nr, 
         cylinder_height) in cylindre_information:
        combined_cylindre_length += (np.pi
            *nr_of_cylindres_for_specific_coordination_nr*cylinder_height**3)

    print(total_volume, combined_cylindre_length)
    bond_radius=np.sqrt( total_volume / combined_cylindre_length )

    print("bond_radius", bond_radius)
    return