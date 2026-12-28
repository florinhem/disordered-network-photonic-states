# import packages
import matplotlib.pyplot as plt
import numpy as np
import h5py


def fcc_total_band_structure_symmetry_point_labels():
    """ Get symmetry point labels for total band structure of lattice with fcc
    symmetry. """
    # set intervals between adjacent k_points for interpolation
    interpolation_k_points_list = [19, 9, 6, 20, 16, 11, 6, 13, 11, 0, 6]

    # set symmetry point labels
    symmetry_points = ["$\\Gamma$", "X", "W", "K", "$\\Gamma$", "L", "U", "W", 
                       "L", "K", "U", "X"]

    # initialize list of all labels
    symmetry_point_labels = [symmetry_points[0]]

    # fill list of all labels with symmetry points and given number of spaces 
    # in between
    for i in range(len(interpolation_k_points_list)):
        for j in range(interpolation_k_points_list[i]):
            symmetry_point_labels.append("")

        symmetry_point_labels.append(symmetry_points[i + 1])

    return symmetry_point_labels


def bcc_total_band_structure_symmetry_point_labels():
    """ Get symmetry point labels for total band structure of lattice with bcc
    symmetry. """

    # set intervals between adjacent k_points for interpolation
    interpolation_k_points_list = [19, 13, 13, 16, 16, 0, 9]

    # set symmetry point labels
    symmetry_points = ["$\\Gamma$", "H", "N", "$\\Gamma$", "P", "H", "P", "N"]

    # initialize list of all labels
    symmetry_point_labels = [symmetry_points[0]]

    # fill list of all labels with symmetry points and given number of spaces 
    # in between
    for i in range(len(interpolation_k_points_list)):
        for j in range(interpolation_k_points_list[i]):
            symmetry_point_labels.append("")

        symmetry_point_labels.append(symmetry_points[i + 1])

    return symmetry_point_labels


def get_last_nr_interpolation_k_points(symmetry_point_labels):
    """ From the list of symmetry point labels, get the number of k points
    between the last two symmetry points. """

    # initialize counter
    counter = -1

    # iterate through symmetry point labels
    for i in range(len(symmetry_point_labels) - 2, -1, -1):
        # increment counter
        counter += 1

        # break loop if symmetry point label is found
        if symmetry_point_labels[i] != "":
            break

    return counter


def save_freqs(ms, filename, save_path="data/eigenstates_plane_wave_method/"):
    """ Save k points and frequencies from a mode solver object to a file. """

    # get array of k points
    k_point_array = np.array(ms.k_points)

    # get frequency array
    freq_array = np.array(ms.all_freqs)

    # concatenate both arrays
    cat_array = np.concatenate((k_point_array, freq_array), axis=1)

    # save cat array
    np.savetxt(save_path+filename+".txt", cat_array)

    return


def save_fields_to_npz(
        efields, 
        hfields, 
        eps,
        nr_k_points,
        md,
        filename, 
        mode_store_field_lims=(90, 100),
        specific_modes_store_fields=None,
        save_path="data/eigenstates_plane_wave_method/"):
    """ Save efields, hfields and eps arrays to a compressed npz file. """

    if specific_modes_store_fields is not None:
        nr_stored_modes = len(specific_modes_store_fields)
    else:
        nr_stored_modes = mode_store_field_lims[1] - mode_store_field_lims[0]

    efields_reshaped = np.array(efields).reshape(
        nr_k_points,
        nr_stored_modes, 
        *efields[0].shape)
    hfields_reshaped = np.array(hfields).reshape(
        nr_k_points,
        nr_stored_modes, 
        *hfields[0].shape)
    
    assert len(efields_reshaped)==len(hfields_reshaped)
    
    converted_mode_efields = []
    converted_mode_hfields = []

    for i,mode in enumerate(efields_reshaped):
        converted_direction_efields = []
        converted_direction_hfields = []
        for j, efield_direction in enumerate(mode):
            converted_efields = []
            converted_hfields = []
            for direction_nr in range(efield_direction.shape[-1]):
                f_efields = efields_reshaped[i,j,:,:,:,direction_nr]
                converted_efields.append(md.convert(f_efields))
                f_hfields = hfields_reshaped[i,j,:,:,:,direction_nr]
                converted_hfields.append(md.convert(f_hfields))
            converted_direction_efields.append(converted_efields)
            converted_direction_hfields.append(converted_hfields)
        converted_mode_efields.append(converted_direction_efields)
        converted_mode_hfields.append(converted_direction_hfields)

    converted_efields=np.array(converted_mode_efields)
    converted_hfields=np.array(converted_mode_hfields)
    converted_eps = md.convert(eps)

    # save the three arrays into a compressed npz file
    if specific_modes_store_fields is not None:
        modes_str = "_".join(map(str, specific_modes_store_fields))
        total_path = (save_path+filename+"_fields_mode_nr_"
                      +modes_str+".npz")
    else:
        total_path = (save_path+filename+"_fields_mode_nr_"
                      +str(mode_store_field_lims[0])+"_to_"
                      +str(mode_store_field_lims[1])+".npz")
    np.savez_compressed(total_path, efields=converted_efields, 
                        hfields=converted_hfields, eps=converted_eps)

    return


def save_mode_properties_to_h5(
        mode_properties,
        nr_k_points,
        num_modes,
        save_filename,
        save_path):
    """ Save the mode properties to a h5 dictionary. """

    # reshape the properties to have dimensions (nr_k_points, num_modes, dim) 
    # for each property
    for key, value in mode_properties.items():
        # NumPy replaces -1 with 3 or 1 automatically based on the array size
        if key == "distances":
            continue
        elif key.endswith("_corr"):
            mode_properties[key] = np.array(mode_properties[key]).reshape(
                nr_k_points, num_modes, 3, -1)
        else:
            mode_properties[key] = np.array(mode_properties[key]).reshape(
                nr_k_points, num_modes, -1)

    # save the properties to an h5 file
    with h5py.File(save_path + save_filename + "_properties.h5", "w") as f:
        for key, value in mode_properties.items():
            f.create_dataset(key, data=value)

    return


def calculate_normalized_pdos(
        frequencies,
        frequency_step=0.001,
        window_width=0.02):
    """Calculate normalized PDOS from stepped, centered frequency windows."""

    frequencies = np.asarray(frequencies)
    maximum_frequency = np.max(frequencies)
    frequency_centers = np.arange(
        window_width / 2,
        maximum_frequency - window_width / 2 + frequency_step / 2,
        frequency_step,
    )
    lower_edges = frequency_centers - window_width / 2
    upper_edges = frequency_centers + window_width / 2
    state_counts = np.array([
        np.count_nonzero(
            (frequencies >= lower_edge)
            & (frequencies < upper_edge)
        )
        for lower_edge, upper_edge in zip(lower_edges, upper_edges)
    ])
    pdos = state_counts / window_width

    N0 = len(frequencies) / maximum_frequency ** 3
    effective_state_counts = N0 * (
        upper_edges ** 3 - lower_edges ** 3
    )
    effective_pdos = effective_state_counts / window_width

    return frequency_centers, pdos / effective_pdos, N0


def plot_pdos_cub_three_points_Gamma_to_X_with_reflectance(
    ms=None,
    load_filename="some_structure", 
    save_filename=None,
    save_plot=False,
    load_path="data/eigenstates_plane_wave_method/",
    save_path="plots/eigenstates_plane_wave_method/",
    nr_bins=50,
    supercell_edge_length=6.9282032302755105,
    ylim=None,
    xlim=(0.1,0.5),
    fdtd_freqs=None,
    fdtd_reflection=None,
    frequency_step=0.002,
    window_width=0.01):
    """ Plot PDOS from an MPB calculation and compare it to the PDOS of an
    effective medium """

    if save_filename is None:
        save_filename = load_filename

    # if no mode solver object is given, load data from file
    if ms is None:
        # get frequency array
        k_points = np.loadtxt(load_path + load_filename + ".txt")[:, :3]
        freq_array = (np.loadtxt(load_path + load_filename + ".txt")[:, 3:]
                      / supercell_edge_length)

    else:
        # get frequency array
        k_points = ms.k_points
        freq_array = ms.all_freqs / supercell_edge_length

    freqs_mpb=np.sort(np.matrix.flatten(freq_array))

    freqs, pdos, N0 = calculate_normalized_pdos(freqs_mpb, 
                                                frequency_step=frequency_step, 
                                                window_width=window_width)

    # we can determine the effective refractive index from 
    # N0=(8*pi*supercell_edge_length^3*n_eff^3)/3
    n_eff = np.cbrt((3*N0)/(8*np.pi*supercell_edge_length**3))

    if ylim == None:
        ylim = 1.1 * np.max(pdos)

    fig, ax_pdos = plt.subplots(figsize=(6, 4))
    # put a dashed horizontal line at y=1 to indicate the effective medium limit
    ax_pdos.axhline(y=1, color='tab:blue', linestyle='--', lw=2, alpha=0.5)

    ax_pdos.plot(
        freqs,
        pdos,
        color='tab:blue',
        label="PDOS"
    )
    ax_pdos.set_xlabel(r"Frequency $\nu = \omega d / (2 \pi c)$")
    ax_pdos.set_ylabel(
        r'$\rho(\nu)/\rho_\mathrm{eff}(\nu)$',
        color='tab:blue'
    )
    ax_pdos.tick_params(axis="y", labelcolor="tab:blue")
    ax_pdos.set_xlim(xlim)
    ax_pdos.set_ylim(0, ylim)

    if fdtd_freqs is None or fdtd_reflection is None:
        raise ValueError(
            "Both fdtd_freqs and fdtd_reflection are required."
        )

    if len(fdtd_freqs) != len(fdtd_reflection):
        raise ValueError(
            "fdtd_freqs and fdtd_reflection must have the same length."
        )

    ax_reflectance = ax_pdos.twinx()
    ax_reflectance.plot(
        fdtd_freqs,
        fdtd_reflection,
        color='tab:green',
        label="FDTD reflectance"
    )
    ax_reflectance.set_ylabel(
        "Reflectance",
        color='tab:green'
    )
    ax_reflectance.spines["right"].set_color("tab:green")
    ax_reflectance.tick_params(
        axis="y",
        labelcolor='tab:green'
    )
    ax_reflectance.set_ylim(0, 1)

    fig.tight_layout()
    if save_plot:
        fig.savefig(save_path + save_filename + '_pdos.pdf', dpi=300)
    #plt.show()

    return n_eff


def plot_pdos_bcc_three_points_Gamma_to_X_with_reflectance(
    ms=None,
    load_filename="some_structure", 
    save_filename=None,
    save_plot=False,
    load_path="data/eigenstates_plane_wave_method/",
    save_path="plots/eigenstates_plane_wave_method/",
    nr_bins=50,
    supercell_edge_length=6.9282032302755105,
    ylim=None,
    xlim=(0.1,0.5),
    fdtd_freqs=None,
    fdtd_reflection=None):
    """ Plot PDOS from an MPB calculation and compare it to the PDOS of an
    effective medium """

    if save_filename is None:
        save_filename = load_filename

    # if no mode solver object is given, load data from file
    if ms is None:
        # get frequency array
        k_points = np.loadtxt(load_path + load_filename + ".txt")[:21, :3]
        freq_array = (np.loadtxt(load_path + load_filename + ".txt")[:21, 3:]
                      / supercell_edge_length)

    else:
        # get frequency array
        k_points = ms.k_points[:21]
        freq_array = ms.all_freqs[:21] / supercell_edge_length

    freqs_mpb=np.sort(np.matrix.flatten(freq_array))

    freqs, pdos, N0 = calculate_normalized_pdos(freqs_mpb)

    # we can determine the effective refractive index from 
    # N0=(8*pi*supercell_edge_length^3*n_eff^3)/3
    n_eff = np.cbrt((3*N0)/(8*np.pi*supercell_edge_length**3))

    if ylim == None:
        ylim = 1.1 * np.max(pdos)

    fig, ax_pdos = plt.subplots(figsize=(6, 4))
    # put a dashed horizontal line at y=1 to indicate the effective medium limit
    ax_pdos.axhline(y=1, color='tab:blue', linestyle='--', lw=2, alpha=0.5)

    ax_pdos.plot(
        freqs,
        pdos,
        color='tab:blue',
        label="PDOS"
    )
    ax_pdos.set_xlabel(r"Frequency $\nu = \omega d / (2 \pi c)$")
    ax_pdos.set_ylabel(
        r'$\rho(\nu)/\rho_\mathrm{eff}(\nu)$',
        color='tab:blue'
    )
    ax_pdos.tick_params(axis="y", labelcolor="tab:blue")
    ax_pdos.set_xlim(xlim)
    ax_pdos.set_ylim(0, ylim)

    if fdtd_freqs is None or fdtd_reflection is None:
        raise ValueError(
            "Both fdtd_freqs and fdtd_reflection are required."
        )

    if len(fdtd_freqs) != len(fdtd_reflection):
        raise ValueError(
            "fdtd_freqs and fdtd_reflection must have the same length."
        )

    ax_reflectance = ax_pdos.twinx()
    ax_reflectance.plot(
        fdtd_freqs,
        fdtd_reflection,
        color='tab:green',
        label="FDTD reflectance"
    )
    ax_reflectance.set_ylabel(
        "Reflectance",
        color='tab:green'
    )
    ax_reflectance.spines["right"].set_color("tab:green")
    ax_reflectance.tick_params(
        axis="y",
        labelcolor='tab:green'
    )
    ax_reflectance.set_ylim(0, 1)

    fig.tight_layout()
    if save_plot:
        fig.savefig(save_path + save_filename + '_pdos.pdf', dpi=300)
    #plt.show()

    return n_eff


def plot_pdos_fcc_three_points_Gamma_to_X_with_reflectance(
    ms=None,
    load_filename="some_structure", 
    save_filename=None,
    save_plot=False,
    load_path="data/eigenstates_plane_wave_method/",
    save_path="plots/eigenstates_plane_wave_method/",
    nr_bins=50,
    supercell_edge_length=6.9282032302755105,
    ylim=None,
    xlim=(0.1,0.5),
    fdtd_freqs=None,
    fdtd_reflection=None):
    """ Plot PDOS from an MPB calculation and compare it to the PDOS of an
    effective medium """

    if save_filename is None:
        save_filename = load_filename

    # if no mode solver object is given, load data from file
    if ms is None:
        # get frequency array
        k_points = np.loadtxt(load_path + load_filename + ".txt")[:21, :3]
        freq_array = (np.loadtxt(load_path + load_filename + ".txt")[:21, 3:]
                      / supercell_edge_length)

    else:
        # get frequency array
        k_points = ms.k_points[:21]
        freq_array = ms.all_freqs[:21] / supercell_edge_length

    freqs_mpb=np.sort(np.matrix.flatten(freq_array))

    freqs, pdos, N0 = calculate_normalized_pdos(freqs_mpb)

    # we can determine the effective refractive index from 
    # N0=(8*pi*supercell_edge_length^3*n_eff^3)/3
    n_eff = np.cbrt((3*N0)/(8*np.pi*supercell_edge_length**3))

    if ylim == None:
        ylim = 1.1 * np.max(pdos)

    fig, ax_pdos = plt.subplots(figsize=(6, 4))
    # put a dashed horizontal line at y=1 to indicate the effective medium limit
    ax_pdos.axhline(y=1, color='tab:blue', linestyle='--', lw=2, alpha=0.5)

    ax_pdos.plot(
        freqs,
        pdos,
        color='tab:blue',
        label="PDOS"
    )
    ax_pdos.set_xlabel(r"Frequency $\nu = \omega d / (2 \pi c)$")
    ax_pdos.set_ylabel(
        r'$\rho(\nu)/\rho_\mathrm{eff}(\nu)$',
        color='tab:blue'
    )
    ax_pdos.tick_params(axis="y", labelcolor="tab:blue")
    ax_pdos.set_xlim(xlim)
    ax_pdos.set_ylim(0, ylim)

    if fdtd_freqs is None or fdtd_reflection is None:
        raise ValueError(
            "Both fdtd_freqs and fdtd_reflection are required."
        )

    if len(fdtd_freqs) != len(fdtd_reflection):
        raise ValueError(
            "fdtd_freqs and fdtd_reflection must have the same length."
        )

    ax_reflectance = ax_pdos.twinx()
    ax_reflectance.plot(
        fdtd_freqs,
        fdtd_reflection,
        color='tab:green',
        label="FDTD reflectance"
    )
    ax_reflectance.set_ylabel(
        "Reflectance",
        color='tab:green'
    )
    ax_reflectance.spines["right"].set_color("tab:green")
    ax_reflectance.tick_params(
        axis="y",
        labelcolor='tab:green'
    )
    ax_reflectance.set_ylim(0, 1)

    fig.tight_layout()
    if save_plot:
        fig.savefig(save_path + save_filename + '_pdos.pdf', dpi=300)
    #plt.show()

    return n_eff