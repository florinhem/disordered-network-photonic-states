# import modules
from statistics import mode

import meep as mp
from meep import mpb
import numpy as np

# import my modules
import geometries
import k_vectors
import analysis
import plotting_saving
import matplotlib.pyplot as plt


def solver(k_points, 
           geometry, 
           geometry_lattice=geometries.fcc_geometry_lattice(),  
           num_modes=10, 
           resolution=32, 
           background_index=1,
           mesh_size=3, 
           target_freq=0.0,
           init_params=False):
    """ Get mode solver object. If the solver is used before calling ms.run(),
    its parameters should be initialized by setting init_params=True. """

    # create mode solver object
    ms = mpb.ModeSolver(num_bands=num_modes,
                        k_points=k_points,
                        geometry=geometry,
                        geometry_lattice=geometry_lattice,
                        resolution=resolution,
                        default_material=mp.Medium(index=background_index),
                        mesh_size=mesh_size,
                        target_freq=target_freq)

    # initialize solver parameters if desired
    if init_params:
        ms.init_params(p=mp.NO_PARITY, reset_fields=False)

    return ms


def solve_disordered_network(
        load_path,
        save_path,
        load_filename,
        save_filename,
        k_points,
        network_index = 3.6, 
        bond_radius = 0.26, 
        supercell_edge_length=6.9282032302755105,
        geometry_lattice=geometries.cub_geometry_lattice(),  
        num_modes=350, 
        resolution=10,
        background_index=1,
        mesh_size=3,
        target_freq=0.0):
    """ Solve a disordered network. This function will usually be called when
    solving multiple disordered networks in parallel. """
        
    # get geometry
    geometry = geometries.disordered_network(
        load_path_filename=load_path+load_filename, 
        network_index = network_index, 
        bond_radius = bond_radius, 
        supercell_edge_length=supercell_edge_length)

    # get mode solver
    ms = solver(k_points,
                        geometry,
                        geometry_lattice=geometry_lattice,
                        num_modes=num_modes,
                        resolution=resolution,
                        background_index=background_index,
                        mesh_size=mesh_size,
                        target_freq=target_freq,
                        init_params=False)
    
    ms.run()
        
    plotting_saving.save_freqs(ms, save_filename, save_path)
        
    return


def solve_geometry_and_save_fields(k_points,
                                    geometry,
                                    geometry_lattice,
                                    save_path,
                                    save_filename,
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
    """ Solve a geometry and save the fields. This function can be used to
    solve systems with other symmetries than a simple cubic one. """
    
    # get mode solver
    ms = solver(
        k_points,
        geometry,
        geometry_lattice=geometry_lattice,
        num_modes=num_modes,
        resolution=resolution,
        background_index=background_index,
        mesh_size=mesh_size,
        target_freq=target_freq,
        init_params=False)
    
    # run solver and save result either with or without e fields
    if save_fields or save_mode_properties:

        # this way of saving the efields is adapted from
        # https://mpb.readthedocs.io/en/latest/Python_Data_Analysis_Tutorial/
        if save_fields:
            efields = []
            hfields = []
        if save_mode_properties:
            mode_properties = {
                "group_velocities": [],
                "group_velocities_manual": [],
                "concentration_factors": [],
                "iprs": [],
                "optical_chirality_means": [],
                "optical_chirality_stds": [],
                "optical_chirality_concentration_factors": [],
                "optical_chirality_iprs": [],
                'E_sq_E_sq_corr': [],
                'opt_chir_opt_chir_corr': [],
                'eps_E_sq_corr': [],
                'eps_opt_chir_corr': [],
                'E_sq_opt_chir_corr': [],
                'E_sq_E_sq_corr_length': [],
                'opt_chir_opt_chir_corr_length': [],
            }
        def get_fields_and_properties(ms, mode):
            if type(mode) == int:
                # extract structural and field arrays from the ModeSolver
                eps = ms.get_epsilon()
                efield = ms.get_efield(mode, bloch_phase=True)
                hfield = ms.get_hfield(mode, bloch_phase=True)

                # store fields if desired
                # shift the modes by 1 to use normal python indexing instead 
                # of meep indexing
                if (save_fields and specific_modes_store_fields is not None):
                    if mode-1 in specific_modes_store_fields:
                        efields.append(efield) 
                        hfields.append(hfield) 

                elif (save_fields
                      and mode-1 >= mode_store_field_lims[0] 
                      and mode-1 < mode_store_field_lims[1]):
                    efields.append(efield) 
                    hfields.append(hfield) 

                # store mode properties if desired
                if save_mode_properties:
                    
                    # compute local field intensities (modulus squared)
                    # summing over axis=-1 combines the x, y, and z vector 
                    # components
                    E_sq = np.sum(np.abs(efield)**2, axis=-1)
                    #H_sq = np.sum(np.abs(hfield)**2, axis=-1)

                    # calculate the concentration factor
                    field_energy_array = eps * E_sq

                    # get the high dielectric phase using a midpoint threshold
                    eps_min, eps_max = np.min(eps), np.max(eps)
                    eps_threshold = 0.5 * (eps_min + eps_max)
                    high_phase_mask = (eps > eps_threshold)

                    energy_high_phase = np.sum(
                        field_energy_array[high_phase_mask])
                    energy_total = np.sum(field_energy_array)
                    concentration_factor = energy_high_phase / energy_total

                    # calculate the group velocity as the ratio of the integral
                    # of the Poynting vector to the integral of the energy density
                    poynting_vector = np.real(np.cross(np.conj(efield), hfield, axis=-1))
                    group_velocity = (np.sum(poynting_vector, axis=(0, 1, 2)) / np.sum(field_energy_array)) #+H_sq

                    # to calculate the Inverse Participation Ratio (IPR), we 
                    # first calculate the unit cell volume to determine the
                    # true grid volume element dV
                    sx = (geometry_lattice.size.x 
                          if geometry_lattice.size.x != 0 else 1.0)
                    sy = (geometry_lattice.size.y 
                          if geometry_lattice.size.y != 0 else 1.0)
                    sz = (geometry_lattice.size.z 
                          if geometry_lattice.size.z != 0 else 1.0)

                    v1 = np.array([geometry_lattice.basis1.x, 
                                   geometry_lattice.basis1.y, 
                                   geometry_lattice.basis1.z]) * sx
                    v2 = np.array([geometry_lattice.basis2.x, 
                                   geometry_lattice.basis2.y, 
                                   geometry_lattice.basis2.z]) * sy
                    v3 = np.array([geometry_lattice.basis3.x, 
                                   geometry_lattice.basis3.y, 
                                   geometry_lattice.basis3.z]) * sz

                    lattice_volume = abs(np.dot(v1, np.cross(v2, v3)))
                    dV = lattice_volume / eps.size

                    ipr = ((np.sum(E_sq**2) * dV) / ((np.sum(E_sq) * dV)**2)
                           * lattice_volume)

                    # calculate the optical chirality field
                    optical_chirality = - np.imag(
                        np.sum(np.conj(efield) * hfield, axis=-1))

                    # normalize the optical chirality field by the
                    # volume-averaged electric field intensity
                    optical_chirality /= np.mean(E_sq)

                    # get the mean, std, concentration factor and IPR of the
                    # optical chirality field
                    optical_chirality_mean = np.mean(optical_chirality)
                    optical_chirality_std = np.std(optical_chirality)
                    optical_chirality_concentration_factor = np.sum(
                        (np.abs(optical_chirality[high_phase_mask])) 
                        / np.sum(np.abs(optical_chirality)))
                    optical_chirality_ipr = (
                        (np.sum(optical_chirality**2) * dV) 
                        / ((np.sum(np.abs(optical_chirality)) * dV)**2)
                        * lattice_volume)
                    
                    # get correlations
                    correlations = analysis.sample_correlations_along_lattice_axes(
                        eps,
                        E_sq,
                        optical_chirality,
                        geometry_lattice,
                        axes_lattice=[[1, 0, 0], [1, 1, 0], [1, 1, 1]],)
                   
                    mode_properties["group_velocities"].append(
                        ms.compute_one_group_velocity(mode))
                    mode_properties["group_velocities_manual"].append(group_velocity)
                    mode_properties["concentration_factors"].append(concentration_factor)
                    mode_properties["iprs"].append(ipr)
                    mode_properties["optical_chirality_means"].append(optical_chirality_mean)
                    mode_properties["optical_chirality_stds"].append(optical_chirality_std)
                    mode_properties["optical_chirality_concentration_factors"].append(
                        optical_chirality_concentration_factor)
                    mode_properties["optical_chirality_iprs"].append(optical_chirality_ipr)
                    mode_properties['E_sq_E_sq_corr'].append(correlations['E_sq_E_sq_corr'])
                    mode_properties['opt_chir_opt_chir_corr'].append(correlations['opt_chir_opt_chir_corr'])
                    mode_properties['eps_E_sq_corr'].append(correlations['eps_E_sq_corr'])
                    mode_properties['eps_opt_chir_corr'].append(correlations['eps_opt_chir_corr'])
                    mode_properties['E_sq_opt_chir_corr'].append(correlations['E_sq_opt_chir_corr'])
                    mode_properties['E_sq_E_sq_corr_length'].append(correlations['E_sq_E_sq_corr_length'])
                    mode_properties['opt_chir_opt_chir_corr_length'].append(correlations['opt_chir_opt_chir_corr_length'])

                    # if the mode properties does not have the key distances
                    # yet, add it to the dictionary
                    if "distances" not in mode_properties:
                        mode_properties["distances"] = correlations["distances"]
            else:
                message_string = str(mode) + ", " + str(type(mode)) + "\n"
                # save the message string
                with open(save_path+"message_string.txt", "a") as f:
                    f.write(message_string)

        ms.run(get_fields_and_properties)

        nr_k_points = len(k_points)

        if save_fields:
            eps = ms.get_epsilon()
            md = mpb.MPBData(rectify=rectify_fields, 
                             resolution=resolution, 
                             periods=1, 
                             lattice=ms.get_lattice())
            plotting_saving.save_fields_to_npz(
                efields, 
                hfields, 
                eps,
                nr_k_points,
                md,
                save_filename, 
                mode_store_field_lims=mode_store_field_lims,
                specific_modes_store_fields=specific_modes_store_fields,
                save_path=save_path)
        if save_mode_properties:
            plotting_saving.save_mode_properties_to_h5(
                mode_properties,
                nr_k_points,
                num_modes,
                save_filename,
                save_path
            )
    else:
        ms.run()
    
    plotting_saving.save_freqs(ms, 
        save_filename, 
        save_path)
        
    return


def solve_single_mode(k_point, 
                      target_freq, 
                      geometry,
                      geometry_lattice,
                      resolution=32,
                      background_index=1,
                      mesh_size=3):
    """ Solve a single mode for a target frequency and k point. """
        
    # get mode solver
    ms = solver([k_point],
                geometry,
                geometry_lattice=geometry_lattice,
                num_modes=1,
                resolution=resolution,
                background_index=background_index,
                mesh_size=mesh_size,
                target_freq=target_freq,
                init_params=False)
    
    # run solver
    ms.run()

    closest_mode = np.array(ms.all_freqs)[0,0]

    return closest_mode
