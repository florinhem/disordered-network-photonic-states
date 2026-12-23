# import packages
from fileinput import filename
import os

import meep as mp
from meep import mpb
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import h5py
from matplotlib.lines import Line2D
import matplotlib.gridspec as gridspec
from scipy.interpolate import splrep, splev
from scipy import integrate



def symmetry_point_labels(interpolation_k_points, symmetry_points):
    """ Get list of labels for x-axis of band diagram from names of symmetry 
    points and a given number of interpolation points between adjacent k 
    points. """
    # save first symmetry point
    labels = []

    # initialize symmetry point counter
    symmetry_point_count = 0

    # loop through each index of k point list
    for i in range((len(symmetry_points) - 1) 
                   * (interpolation_k_points + 1) + 1):

        # append symmetry point name if k corresponds to one
        if i % (interpolation_k_points + 1) == 0:
            labels.append(symmetry_points[symmetry_point_count])

            # increment symmetry point count
            symmetry_point_count += 1

        # otherwise append empty string
        else:
            labels.append("")

    return labels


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


def fcc_total_band_structure_symmetry_point_labels_high_res():
    """ Get symmetry point labels for a very high resolution of k points for
    total band structure of a lattice with fcc symmetry. """

    # set intervals between adjacent k_points for interpolation
    interpolation_k_points_list = [79, 39, 27, 83, 67, 47, 27, 55, 47, 0, 27]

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


def hcp_total_band_structure_symmetry_point_labels():
    """ Get symmetry point labels for total band structure of lattice with hcp
    symmetry. """
    
    # set intervals between adjacent k_points for interpolation
    interpolation_k_points_list = [29, 17, 33, 16, 29, 17, 33]

    # set symmetry point labels
    symmetry_points = ["$\\Gamma$", "M", "K", "$\\Gamma$", "A", "L", "H", "A"]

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


def cub_total_band_structure_symmetry_point_labels():
    """ Get symmetry point labels for total band structure of lattice with cub
    symmetry. """
    # set intervals between adjacent k_points for interpolation
    interpolation_k_points_list = [9, 9, 15, 24, 15, 0, 9]#[3, 3, 5, 6, 5, 0, 3]

    # set symmetry point labels
    symmetry_points = ["$\\Gamma$", "X", "M", "$\\Gamma$", "R", "X", "M", "R"]

    # initialize list of all labels
    symmetry_point_labels = [symmetry_points[0]]

    # fill list of all labels with symmetry points and given number of spaces 
    # in between
    for i in range(len(interpolation_k_points_list)):
        for j in range(interpolation_k_points_list[i]):
            symmetry_point_labels.append("")

        symmetry_point_labels.append(symmetry_points[i + 1])

    return symmetry_point_labels


def cub_total_band_structure_ORC_lattice_labels():
    """ Get symmetry point labels for total band structure of ORC lattice with cub
    symmetry. """
    # set intervals between adjacent k_points for interpolation
    interpolation_k_points_list = [3]*9+[0,3,0,3,0,3]

    # set symmetry point labels
    symmetry_points = [
        "$\\Gamma$", "X", "S", "Y", "$\\Gamma$", 
        "Z", "U", "R", "T", "Z",
        "Y", "T",
        "U", "X",
        "S", "R"]

    # initialize list of all labels
    symmetry_point_labels = [symmetry_points[0]]

    # fill list of all labels with symmetry points and given number of spaces 
    # in between
    for i in range(len(interpolation_k_points_list)):
        for j in range(interpolation_k_points_list[i]):
            symmetry_point_labels.append("")

        symmetry_point_labels.append(symmetry_points[i + 1])

    return symmetry_point_labels


def cub_only_symmetry_points_no_point_symmetries_labels():
    """ Get symmetry point labels for the high symmetry points of a lattice 
    with cub symmetry but no point symmetries. """

    # set symmetry point labels
    symmetry_point_labels = ["$\\Gamma$", "X", "X$'$", "X$''$", "M", "M$'$", "M$''$", 
                             "R"]


    return symmetry_point_labels


def save_freqs(ms, filename, save_path="../band_structure_data/"):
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
        save_path="../band_structure_data/"):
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


def save_amplitudes_to_h5(ms, filename, 
        mode_store_field_lims=(90, 100),
        specific_modes_store_fields=None,
        save_path="../band_structure_data/"):
    """ Save amplitudes from a mode solver object to an hdf5 file. """

    if specific_modes_store_fields is not None:
        modes_str = "_".join(map(str, specific_modes_store_fields))
        total_path = (save_path+filename+"_amplitudes_mode_nr_"
                      +modes_str+".h5")
    else:
        total_path = (save_path+filename+"_amplitudes_mode_nr_"
                      +str(mode_store_field_lims[0])+"_to_"
                      +str(mode_store_field_lims[1])+".h5")

    ms.save_eigenvectors(total_path)

    return


def plot_total_band_diagram_fcc(ms=None,
                                filename="some_structure", 
                                save_plot=False,
                                save_path="../band_structure_plots/",
                                load_path="../band_structure_data/",
                                high_res_k_points=False,
                                supercell_edge_length=4/np.sqrt(3),
                                ylim=None):
    """ Plot total band diagram for an fcc lattice from solver object or file
    and save plot if desired. The argument high_res_k_points determines whether 
    a high resolution of k points is used. """

    # if no mode solver object is given, load data from file
    if ms is None:
        # get frequency array
        k_points = np.loadtxt(load_path + filename + ".txt")[:, :3]
        freq_array = (np.loadtxt(load_path + filename + ".txt")[:, 3:]
                      / supercell_edge_length)

    else:
        # get frequency array
        k_points = ms.k_points
        freq_array = ms.all_freqs / supercell_edge_length

    num_modes = freq_array.shape[1] 

    # Set x-axis labels
    if high_res_k_points:
        band_diagram_labels = (
            fcc_total_band_structure_symmetry_point_labels_high_res())
    else:
        band_diagram_labels = fcc_total_band_structure_symmetry_point_labels()

    # Get the number of k points between the last two symmetry points
    last_nr_interpolation_k_points = get_last_nr_interpolation_k_points(
        band_diagram_labels)

    # Set up the figure and gridspec layout
    fig = plt.figure(figsize=(3, 2.5))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1, 
        last_nr_interpolation_k_points/(len(k_points)-(last_nr_interpolation_k_points+1))])

    # Create subplots with the specified widths
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharey=ax1)

    # plot the majority of the band diagram
    for i in range(num_modes):
        ax1.plot(freq_array[:-(last_nr_interpolation_k_points+2), i] , 'k-', 
                 linewidth=0.3)

    # plot the rest of the band diagram
    for i in range(num_modes):
        ax2.plot(freq_array[-(last_nr_interpolation_k_points+2):, i] , 'k-', 
                 linewidth=0.3)

    ax1.set_xticks(range(len(k_points))[:-(last_nr_interpolation_k_points+2)])
    ax1.set_xticklabels(band_diagram_labels[:-(last_nr_interpolation_k_points+2)])
    ax1.tick_params(axis=u'x', which=u'both',length=0)
    ax2.set_xticks(range((last_nr_interpolation_k_points+2)))
    ax2.set_xticklabels(band_diagram_labels[-(last_nr_interpolation_k_points+2):])
    ax2.tick_params(axis=u'x', which=u'both',length=0)

    # Set y-axis labels only on the leftmost plot
    ax1.set_ylabel('Frequency $\\omega d / (2 \\pi c)$')
    ax2.tick_params(labelleft=False)

    # Set axes limits
    if ylim is None:
        ylim = np.max(freq_array)
    ax1.set_ylim([0, ylim])
    ax1.set_xlim([0, len(k_points) - (last_nr_interpolation_k_points+3)])
    ax2.set_xlim([0, (last_nr_interpolation_k_points+1)])

    plt.tight_layout()

    # save plot if desired
    if save_plot:
        plt.savefig(save_path+filename + "_band_diagram.pdf", dpi=300)
        plt.clf()
    else:
        plt.show()

    return


def plot_total_band_diagram_hcp(ms=None,
                                filename="some_structure", 
                                save_plot=False,
                                save_path="../band_structure_plots/",
                                load_path="../band_structure_data/"):
    """ Plot total band diagram for an hcp lattice from solver object or file
    and save plot if desired. """

    # if no mode solver object is given, load data from file
    if ms is None:
        # get frequency array
        k_points = np.loadtxt(load_path + filename + ".txt")[:, :3]
        freq_array = np.loadtxt(load_path + filename + ".txt")[:, 3:]

    else:
        # get frequency array
        k_points = ms.k_points
        freq_array = ms.all_freqs

    num_modes = freq_array.shape[1] 

    # plot all frequencies
    for i in range(ms.num_modes):
        plt.plot(freq_array[:, i], 'k-')

    # label and show

    plt.ylabel('Frequency $\\omega a / (2 \\pi c)$')
    plt.xlim([0, len(ms.k_points) - 1])
    plt.ylim([0, 1.8])

    plt.xticks(range(len(ms.k_points)),
               labels=hcp_total_band_structure_symmetry_point_labels())

    # save plot if desired
    if save_plot:
        plt.savefig(save_path+filename + "_band_diagram.pdf", dpi=300)
        plt.clf()
    else:
        plt.show()

    return


def plot_total_band_diagram_cub(ms=None,
                                filename="some_structure", 
                                save_plot=False,
                                save_path="../band_structure_plots/",
                                load_path="../band_structure_data/",
                                supercell_edge_length=6.9282032302755105,
                                ylim=None):
    """ Plot total band diagram for cub lattice from solver object or file and 
    save plot if desired. """

    # if no mode solver object is given, load data from file
    if ms is None:
        # get frequency array
        k_points = np.loadtxt(load_path + filename + ".txt")[:, :3]
        freq_array = (np.loadtxt(load_path + filename + ".txt")[:, 3:]
                      / supercell_edge_length)

    else:
        # get frequency array
        k_points = ms.k_points
        freq_array = ms.all_freqs / supercell_edge_length

    num_modes = freq_array.shape[1] 

    # Set x-axis labels
    band_diagram_labels = cub_total_band_structure_symmetry_point_labels()

    # Get the number of k points between the last two symmetry points
    last_nr_interpolation_k_points = get_last_nr_interpolation_k_points(
        band_diagram_labels)

    # Set up the figure and gridspec layout
    fig = plt.figure(figsize=(3, 2.5))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1, 
        last_nr_interpolation_k_points/(len(k_points)-(last_nr_interpolation_k_points+1))])

    # Create subplots with the specified widths
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharey=ax1)

    # plot the majority of the band diagram
    for i in range(num_modes):
        ax1.plot((freq_array[:-(last_nr_interpolation_k_points+2), i] 
                  ) , 'k-', linewidth=0.3)

    # plot the rest of the band diagram
    for i in range(num_modes):
        ax2.plot(freq_array[-(last_nr_interpolation_k_points+2):, i] ,
                 'k-', linewidth=0.3)

    ax1.set_xticks(range(len(k_points))[:-(last_nr_interpolation_k_points+2)])
    ax1.set_xticklabels(band_diagram_labels[:-(last_nr_interpolation_k_points+2)])
    ax1.tick_params(axis=u'x', which=u'both',length=0)
    ax2.set_xticks(range((last_nr_interpolation_k_points+2)))
    ax2.set_xticklabels(band_diagram_labels[-(last_nr_interpolation_k_points+2):])
    ax2.tick_params(axis=u'x', which=u'both',length=0)

    # Set y-axis labels only on the leftmost plot
    ax1.set_ylabel('Frequency $\\omega d / (2 \\pi c)$')
    ax2.tick_params(labelleft=False)

    # Set axes limits
    if ylim is None:
        ylim = np.max(freq_array)
    ax1.set_ylim([0, ylim])
    ax1.set_xlim([0, len(k_points) - (last_nr_interpolation_k_points+3)])
    ax2.set_xlim([0, (last_nr_interpolation_k_points+1)])

    plt.tight_layout()

    # save plot if desired
    if save_plot:
        plt.savefig(save_path+filename + "_band_diagram.pdf", dpi=300)
        plt.clf()
    else:
        plt.show()

    return


def plot_total_band_diagram_cub_title(
        ms=None,
        filename="some_structure", 
        save_plot=False,
        save_path="band_structure_plots/",
        load_path="band_structure_data/",
        unit_cell_length=2.3075,
        normalization_title="a",
        ):
    """ Plot total band diagram for cub lattice from solver object or file and 
    save plot if desired. """

    # if we want to plot wa/(2 pi c) we change the unitcell to 1. 
    # else we plot the wd/(2 pi c) 
    if normalization_title=="a":
        unit_cell_length=1
        print("We plot the frequency not normalized so MPB directly")
    elif normalization_title=="d":
        print("We plot the frequency normalized with the unitcell")
    else:
        print("We only accept normalization a or d, nothing else")
        return

    # if no mode solver object is given, load data from file
    if ms is None:
        # get frequency array
        k_points = np.loadtxt(load_path + filename + ".txt")[:, :3]
        freq_array = np.loadtxt(load_path + filename + ".txt")[:, 3:]

    else:
        # get frequency array
        k_points = ms.k_points
        freq_array = ms.all_freqs

    num_modes = freq_array.shape[1] 

    # Set x-axis labels
    band_diagram_labels = cub_total_band_structure_symmetry_point_labels()

    # Get the number of k points between the last two symmetry points
    last_nr_interpolation_k_points = get_last_nr_interpolation_k_points(
        band_diagram_labels)

    # Set up the figure and gridspec layout
    fig = plt.figure(figsize=(3, 2.5))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1, 
        last_nr_interpolation_k_points/(len(k_points)-(last_nr_interpolation_k_points+1))])

    # Create subplots with the specified widths
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharey=ax1)

    # plot the majority of the band diagram
    for i in range(num_modes):
        ax1.plot((freq_array[:-(last_nr_interpolation_k_points+2), i] 
                  / unit_cell_length) , 'k-', linewidth=0.3)

    # plot the rest of the band diagram
    for i in range(num_modes):
        ax2.plot((freq_array[-(last_nr_interpolation_k_points+2):, i] 
                  / unit_cell_length) , 'k-', linewidth=0.3)

    ax1.set_xticks(range(len(k_points))[:-(last_nr_interpolation_k_points+2)])
    ax1.set_xticklabels(band_diagram_labels[:-(last_nr_interpolation_k_points+2)])
    ax2.set_xticks(range((last_nr_interpolation_k_points+2)))
    ax2.set_xticklabels(band_diagram_labels[-(last_nr_interpolation_k_points+2):])

    # Set y-axis labels only on the leftmost plot
    ax1.set_ylabel('Frequency $\\omega '+normalization_title+' / (2 \\pi c)$')
    ax2.tick_params(labelleft=False)

    # Set axes limits
    ax1.set_ylim([0, np.max(freq_array)/unit_cell_length])
    ax1.set_xlim([0, len(k_points) - (last_nr_interpolation_k_points+3)])
    ax2.set_xlim([0, (last_nr_interpolation_k_points+1)])

    plt.tight_layout()

    # save plot if desired
    if save_plot:
        plt.savefig(save_path+filename + "_band_diagram_"+normalization_title+".pdf", dpi=300)
        plt.clf()
    else:
        plt.show()

    return


def plot_total_band_diagram_cub_title_zoom(
        ms=None,
        filename="some_structure", 
        save_plot=False,
        save_path="band_structure_plots/",
        load_path="band_structure_data/",
        stylesheet_path="../../others/plot_stylesheet.mplstyle",
        unit_cell_length=2.3075,
        normalization_title="a",
        omega_min=0,
        omega_max=1,
        ):
    """ Plot total band diagram for cub lattice from solver object or file and 
    save plot if desired. """

    # if we want to plot wa/(2 pi c) we change the unitcell to 1. 
    # else we plot the wd/(2 pi c) 
    if normalization_title=="a":
        unit_cell_length=1
        print("We plot the frequency not normalized so MPB directly")
    elif normalization_title=="d":
        print("We plot the frequency normalized with the unitcell")
    else:
        print("We only accept normalization a or d, nothing else")
        return
    
    omega_min/=unit_cell_length
    omega_max/=unit_cell_length

    # if no mode solver object is given, load data from file
    if ms is None:
        # get frequency array
        k_points = np.loadtxt(load_path + filename + ".txt")[:, :3]
        freq_array = np.loadtxt(load_path + filename + ".txt")[:, 3:]

    else:
        # get frequency array
        k_points = ms.k_points
        freq_array = ms.all_freqs

    num_modes = freq_array.shape[1] 

    # Set x-axis labels
    band_diagram_labels = cub_total_band_structure_symmetry_point_labels()

    # Get the number of k points between the last two symmetry points
    last_nr_interpolation_k_points = get_last_nr_interpolation_k_points(
        band_diagram_labels)

    # Set up the figure and gridspec layout
    plt.style.use(stylesheet_path)
    print(f"File exists: {os.path.exists(stylesheet_path)}")
    fig = plt.figure(figsize=(3, 2.5))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1, 
        last_nr_interpolation_k_points/(len(k_points)-(last_nr_interpolation_k_points+1))])

    # Create subplots with the specified widths
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharey=ax1)

    # plot the majority of the band diagram
    for i in range(num_modes):
        ax1.plot((freq_array[:-(last_nr_interpolation_k_points+2), i] 
                  / unit_cell_length) , 'k-', linewidth=0.3)

    # plot the rest of the band diagram
    for i in range(num_modes):
        ax2.plot((freq_array[-(last_nr_interpolation_k_points+2):, i] 
                  / unit_cell_length) , 'k-', linewidth=0.3)

    ax1.set_xticks(range(len(k_points))[:-(last_nr_interpolation_k_points+2)])
    ax1.set_xticklabels(band_diagram_labels[:-(last_nr_interpolation_k_points+2)])
    ax2.set_xticks(range((last_nr_interpolation_k_points+2)))
    ax2.set_xticklabels(band_diagram_labels[-(last_nr_interpolation_k_points+2):])

    # Set y-axis labels only on the leftmost plot
    ax1.set_ylabel('Frequency $\\omega '+normalization_title+' / (2 \\pi c)$')
    ax2.tick_params(labelleft=False)

    # Set axes limits
    ax1.set_ylim([omega_min, omega_max])
    ax1.set_xlim([0, len(k_points) - (last_nr_interpolation_k_points+3)])
    ax2.set_xlim([0, (last_nr_interpolation_k_points+1)])

    plt.tight_layout()

    # save plot if desired
    if save_plot:
        plt.savefig(save_path+filename + "_band_diagram_zoom_"+normalization_title+".pdf", dpi=300)
        plt.clf()
    else:
        plt.show()

    return


def plot_total_band_diagram_bcc(ms=None,
                                filename="some_structure", 
                                save_plot=False,
                                load_path="../band_structure_data/",
                                save_path="../band_structure_plots/",
                                supercell_edge_length=8/np.sqrt(6),
                                ylim=None):
    """ Plot total band diagram for a bcc lattice from solver object or file
    and save plot if desired. """
    
    # if no mode solver object is given, load data from file
    if ms is None:
        # get frequency array
        k_points = np.loadtxt(load_path + filename + ".txt")[:, :3]
        freq_array = (np.loadtxt(load_path + filename + ".txt")[:, 3:]
                      / supercell_edge_length)

    else:
        # get frequency array
        k_points = ms.k_points
        freq_array = ms.all_freqs / supercell_edge_length

    num_modes = freq_array.shape[1] 

    # Set x-axis labels
    band_diagram_labels = bcc_total_band_structure_symmetry_point_labels()

    # Get the number of k points between the last two symmetry points
    last_nr_interpolation_k_points = get_last_nr_interpolation_k_points(
        band_diagram_labels)

    # Set up the figure and gridspec layout
    fig = plt.figure(figsize=(3, 2.5))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1, 
        last_nr_interpolation_k_points/(len(k_points)-(last_nr_interpolation_k_points+1))])

    # Create subplots with the specified widths
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharey=ax1)

    # plot the majority of the band diagram
    for i in range(num_modes):
        ax1.plot(freq_array[:-(last_nr_interpolation_k_points+2), i], 
                 'k-', linewidth=0.3)

    # plot the rest of the band diagram
    for i in range(num_modes):
        ax2.plot(freq_array[-(last_nr_interpolation_k_points+2):, i] , 
                 'k-', linewidth=0.3)

    ax1.set_xticks(range(len(k_points))[:-(last_nr_interpolation_k_points+2)])
    ax1.set_xticklabels(band_diagram_labels[:-(last_nr_interpolation_k_points+2)])
    ax1.tick_params(axis=u'x', which=u'both',length=0)
    ax2.set_xticks(range((last_nr_interpolation_k_points+2)))
    ax2.set_xticklabels(band_diagram_labels[-(last_nr_interpolation_k_points+2):])
    ax2.tick_params(axis=u'x', which=u'both',length=0)

    # Set y-axis labels only on the leftmost plot
    ax1.set_ylabel('Frequency $\\omega d / (2 \\pi c)$')
    ax2.tick_params(labelleft=False)

    # Set axes limits
    if ylim is None:
        ylim = np.max(freq_array)
    ax1.set_ylim([0, ylim])
    ax1.set_xlim([0, len(k_points) - (last_nr_interpolation_k_points+3)])
    ax2.set_xlim([0, (last_nr_interpolation_k_points+1)])

    plt.tight_layout()

    # save plot if desired
    if save_plot:
        plt.savefig(save_path+filename + "_band_diagram.pdf", dpi=300)
        plt.clf()
    else:
        plt.show()

    return


def plot_histogram_from_file(
        ms=None,
        filename="some_structure", 
        save_plot=False,
        load_path="../band_structure_data/",
        save_path="../band_structure_plots/",
        nr_freq_bins=150,
        supercell_edge_length=6.9282032302755105,
        ylim=None,
        xlim=None):
    """ Create a histogram of the frequencies in the band diagram and save 
    plot. """

    # if no mode solver object is given, load data from file
    if ms is None:
        # get data array 
        data_array = np.loadtxt(load_path + filename + ".txt")
        if data_array.ndim == 1:
            k_points = np.loadtxt(load_path + filename + ".txt")[:3]
            freq_array = (np.loadtxt(load_path + filename + ".txt")[3:]
                          / supercell_edge_length)
        else:
            k_points = np.loadtxt(load_path + filename + ".txt")[:, :3]
            freq_array = (np.loadtxt(load_path + filename + ".txt")[:, 3:]
                          / supercell_edge_length)

    else:
        # get frequency array
        k_points = ms.k_points
        freq_array = ms.all_freqs / supercell_edge_length

    freq_vec = freq_array.ravel()

    # calculate the histogram of frequencies
    freq_hist, freq_bin_edges = np.histogram(freq_vec, bins=nr_freq_bins)
    freq_bin_centers = (freq_bin_edges[:-1] + freq_bin_edges[1:]) / 2

    plt.figure(figsize=(1.5, 2.5))
    plt.plot(freq_hist, freq_bin_centers, 'k-', 
             linewidth=0.7)

    plt.xlabel('PDOS / a.u.')
    plt.ylabel('Frequency $\\omega d / (2 \\pi c)$')
    if xlim is None:
        xlim = np.max(freq_hist)
    plt.xlim([0, xlim])
    if ylim is None:
        ylim = np.max(freq_array)
    plt.ylim([0, ylim])
    plt.tight_layout()

    # save plot if desired
    if save_plot:
        plt.savefig(save_path+filename + "_pdos.pdf", dpi=300)
        plt.clf()
    else:
        plt.show()


def plot_band_diagram_and_histogram_cub(
        ms=None,
        filename="some_structure", 
        save_plot=False,
        load_path="../band_structure_data/",
        save_path="../band_structure_plots/",
        nr_freq_bins=150,
        supercell_edge_length=6.9282032302755105):
    """ For a cub lattice, create a band diagram and histogram of the 
    frequencies in the band diagram next to each other and save plot. """
    
    # if no mode solver object is given, load data from file
    if ms is None:
        # get frequency array
        k_points = np.loadtxt(load_path + filename + ".txt")[:, :3]
        freq_array = (np.loadtxt(load_path + filename + ".txt")[:, 3:]
                      / supercell_edge_length)

    else:
        # get frequency array
        k_points = ms.k_points
        freq_array = ms.all_freqs / supercell_edge_length

    print("k_points",k_points)
    print("freq_array",freq_array)

    freq_vec = freq_array.ravel()
    num_modes = freq_array.shape[1] 

    # Set x-axis labels
    band_diagram_labels = cub_total_band_structure_symmetry_point_labels()

    # Get the number of k points between the last two symmetry points
    last_nr_interpolation_k_points = get_last_nr_interpolation_k_points(
        band_diagram_labels)

    # Set up the figure and gridspec layout
    fig = plt.figure(figsize=(4, 2.5))

    print("last_nr_interpolation_k_points", last_nr_interpolation_k_points)
    print("len(k_points)", len(k_points))
    print("last_nr_interpolation_k_points+1", last_nr_interpolation_k_points+1)

    gs = gridspec.GridSpec(1, 3, width_ratios=[1, 
        last_nr_interpolation_k_points/(len(k_points)-(last_nr_interpolation_k_points+1)), 
        1/2])

    # Create subplots with the specified widths
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharey=ax1)
    ax3 = fig.add_subplot(gs[2], sharey=ax1)

    # plot the majority of the band diagram
    for i in range(num_modes):
        ax1.plot(freq_array[:-(last_nr_interpolation_k_points+2), i], 
                 'k-', linewidth=0.3)

    # plot the rest of the band diagram
    for i in range(num_modes):
        ax2.plot(freq_array[-(last_nr_interpolation_k_points+2):, i], 
                 'k-', linewidth=0.3)

    histogram_range = (np.min(freq_vec), np.max(freq_vec)) #*# 

    # calculate the histogram of frequencies
    freq_hist, freq_bin_edges = np.histogram(freq_vec, bins=nr_freq_bins)
    freq_bin_centers = (freq_bin_edges[:-1] + freq_bin_edges[1:]) / 2

    ax3.plot(freq_hist, freq_bin_centers, 'k-', 
             linewidth=0.7)


    ax1.set_xticks(range(len(k_points))[:-(last_nr_interpolation_k_points+2)])
    ax1.set_xticklabels(band_diagram_labels[:-(last_nr_interpolation_k_points+2)])
    ax1.tick_params(axis=u'x', which=u'both',length=0)
    ax2.set_xticks(range((last_nr_interpolation_k_points+2)))
    ax2.set_xticklabels(band_diagram_labels[-(last_nr_interpolation_k_points+2):])
    ax2.tick_params(axis=u'x', which=u'both',length=0)

    ax3.set_xlabel('PDOS / a.u.')
    ax3.tick_params(axis=u'x', which=u'both',length=0)

    # Set y-axis labels only on the leftmost plot
    ax1.set_ylabel('Frequency $\\omega d / (2 \\pi c)$')
    ax2.tick_params(labelleft=False)
    ax3.tick_params(labelleft=False)

    # Set axes limits
    ax1.set_ylim([0, np.max(freq_array)])
    ax1.set_xlim([0, len(k_points) - (last_nr_interpolation_k_points+3)])
    ax2.set_xlim([0, last_nr_interpolation_k_points])
    ax3.set_xlim([0, np.max(freq_hist)])

    plt.tight_layout()

    # save plot if desired
    if save_plot:
        plt.savefig(save_path+filename + "_band_diagram_pdos.pdf", dpi=300)
        plt.clf()
    else:
        plt.show()

    return


def plot_band_diagram_and_histogram_cub_no_point_symmetries(
        ms=None,
        filename="some_structure", 
        save_plot=False,
        load_path="../band_structure_data/",
        save_path="../band_structure_plots/",
        nr_freq_bins=40,
        supercell_edge_length=6.9282032302755105):
    """ For structure on a cub lattice but without point symmetries, create a 
    scatter plot band diagram and histogram of the frequencies in the band 
    diagram next to each other and save plot. """
    
    # if no mode solver object is given, load data from file
    if ms is None:
        # get frequency array
        k_points = np.loadtxt(load_path + filename + ".txt")[:, :3]
        freq_array = (np.loadtxt(load_path + filename + ".txt")[:, 3:]
                      / supercell_edge_length)

    else:
        # get frequency array
        k_points = ms.k_points
        freq_array = ms.all_freqs / supercell_edge_length

    freq_vec = freq_array.ravel()
    num_modes = freq_array.shape[1] 

    # Set x-axis labels
    band_diagram_labels = cub_only_symmetry_points_no_point_symmetries_labels()

    # Set up the figure and gridspec layout
    fig = plt.figure(figsize=(3, 2))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.5, 1])

    # Create subplots with the specified widths
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharey=ax1)

    # plot the band diagram as a scatter plot
    for i in range(num_modes):
        ax1.scatter(np.arange(len(k_points)), (freq_array[:, i] ), marker='+',
                 color="k", s=0.1)

    histogram_range = (np.min(freq_vec), np.max(freq_vec)) #*# 

    # calculate the histogram of frequencies
    freq_hist, freq_bin_edges = np.histogram(freq_vec, bins=nr_freq_bins)
    freq_bin_centers = (freq_bin_edges[:-1] + freq_bin_edges[1:]) / 2

    ax2.plot(freq_hist, freq_bin_centers, 'k-', 
             linewidth=0.7)



    ax1.set_xticks(range(len(k_points)))
    ax1.set_xticklabels(band_diagram_labels)

    ax2.set_xlabel('PDOS / a.u.')

    # Set y-axis labels only on the leftmost plot
    ax1.set_ylabel('Frequency $\\omega d / (2 \\pi c)$')
    ax2.tick_params(labelleft=False)

    # Set axes limits
    ax1.set_ylim([0, np.max(freq_array)])
    ax1.set_xlim([-1/4, len(k_points)-1+1/4])
    ax2.set_xlim([0, np.max(freq_hist)])

    plt.tight_layout()

    # save plot if desired
    if save_plot:
        plt.savefig(save_path+filename + "_band_diagram_pdos.pdf", dpi=400)
        plt.clf()
    else:
        plt.show()

    return


def convergence_analysis_random_k_cub_no_point_symmetries(
        filename_symmetry_points="some_structure",
        filename_random_k="some_structure_random_k", 
        save_plot=False,
        load_path="../band_structure_data/",
        save_path="../band_structure_plots/",
        nr_freq_bins=40,
        supercell_edge_length=6.9282032302755105):
    """ For structure on a cub lattice but without point symmetries, perform a
    convergence analysis about how many k points have to be considered to
    obtain a converged density of states. """
    
    # get frequency array for symmetry points
    k_points_symmetry_points = np.loadtxt(
        load_path + filename_symmetry_points + ".txt")[:, :3]
    freq_array_symmetry_points = (np.loadtxt(
        load_path + filename_symmetry_points + ".txt")[:, 3:] 
        / supercell_edge_length)
    
    # determine the density of states for the symmetry points
    freq_vec_symmetry_points = freq_array_symmetry_points.ravel()
    # set one histogram range for all histograms
    histogram_range = (np.min(freq_vec_symmetry_points),
                       np.max(freq_vec_symmetry_points))
    
    freq_hist_symmetry_points, freq_bin_edges_symmetry_points = np.histogram(
        freq_vec_symmetry_points, bins=nr_freq_bins, range=histogram_range)
    freq_bin_centers_symmetry_points = (
        freq_bin_edges_symmetry_points[:-1] 
        + freq_bin_edges_symmetry_points[1:]) / 2
    
    # determine the density of states for the first high symmetry point
    freq_array_gamma = (freq_array_symmetry_points[0, :]
                        / supercell_edge_length)
    freq_hist_gamma, freq_bin_edges_gamma = np.histogram(
        freq_array_gamma, bins=nr_freq_bins, range=histogram_range)
    freq_bin_centers_gamma = (
        freq_bin_edges_gamma[:-1] + freq_bin_edges_gamma[1:]) / 2
    
    # get frequency array for random k points
    k_points_random_k = np.loadtxt(
        load_path + filename_random_k + ".txt")[:, :3]
    freq_array_random_k = (np.loadtxt(
        load_path + filename_random_k + ".txt")[:, 3:]
        / supercell_edge_length)
    
    # determine the density of states for the first 25 random k points
    # first, get the first 25 rows of the frequency array
    freq_array_random_k_25 = freq_array_random_k[:25, :]
    freq_vec_random_k_25 = freq_array_random_k_25.ravel()
    freq_hist_random_k_25, freq_bin_edges_random_k_25 = np.histogram(
        freq_vec_random_k_25, bins=nr_freq_bins, range=histogram_range)
    freq_bin_centers_random_k_25 = (
        freq_bin_edges_random_k_25[:-1]
        + freq_bin_edges_random_k_25[1:]) / 2
    
    # determine the density of states for the first 10 random k points
    freq_array_random_k_10 = freq_array_random_k[:10, :]
    freq_vec_random_k_10 = freq_array_random_k_10.ravel()
    freq_hist_random_k_10, freq_bin_edges_random_k_10 = np.histogram(
        freq_vec_random_k_10, bins=nr_freq_bins, range=histogram_range)
    freq_bin_centers_random_k_10 = (
        freq_bin_edges_random_k_10[:-1]
        + freq_bin_edges_random_k_10[1:]) / 2
    
    # determine the density of states for the first random k point
    freq_array_random_k_1 = freq_array_random_k[0, :]
    freq_hist_random_k_1, freq_bin_edges_random_k_1 = np.histogram(
        freq_array_random_k_1, bins=nr_freq_bins, range=histogram_range)
    freq_bin_centers_random_k_1 = (
        freq_bin_edges_random_k_1[:-1]
        + freq_bin_edges_random_k_1[1:]) / 2
    
    # get the total density of states by considering both, the symmetry points
    # and the random k points
    freq_hist_total = freq_hist_symmetry_points + freq_hist_random_k_25
    
    # normalize all densities of states by dividing by the number of k points
    freq_hist_symmetry_points = np.divide(freq_hist_symmetry_points, 8)
    freq_hist_random_k_25 = np.divide(freq_hist_random_k_25, 25)
    freq_hist_random_k_10 = np.divide(freq_hist_random_k_10, 10)
    freq_hist_total = np.divide(freq_hist_total, 33)


    # plot the densities of states in two plots for better visibility and put
    # the plots next to each other. One plot contains the total density of
    # states, the symmetry points and the gamma point. The other plot contains
    # the total density of states, the 25 random k points, 15 random k points
    # and 10 random k points.

    # Set up the figure and gridspec layout
    fig = plt.figure(figsize=(8, 3.5))
    gs = gridspec.GridSpec(1, 2)

    # Create subplots with the specified widths
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # plot the total density of states, the symmetry points and the gamma point
    ax1.plot(freq_bin_centers_gamma,
                freq_hist_gamma, linewidth=1, label="$\\Gamma$")
    ax1.plot(freq_bin_centers_symmetry_points,
                freq_hist_symmetry_points, linewidth=1,
                label="Symmetry points")
    ax1.plot(freq_bin_centers_random_k_25,
                freq_hist_total, linewidth=1, ls='--', c='k',
                label="Total")
    
    # plot the total density of states, the 25 random k points, 15 random k
    # points and 10 random k points
    ax2.plot(freq_bin_centers_random_k_1,
                freq_hist_random_k_1, linewidth=1,
                label="1 random k point")
    ax2.plot(freq_bin_centers_random_k_10,
                freq_hist_random_k_10, linewidth=1,
                label="10 random k points")
    ax2.plot(freq_bin_centers_random_k_25,
                freq_hist_random_k_25, linewidth=1,
                label="25 random k points")
    ax2.plot(freq_bin_centers_random_k_25,
                freq_hist_total, linewidth=1, ls='--', c='k',
                label="Total")
    
    ax1.set_xlabel('Frequency $\\omega d / (2 \\pi c)$')
    ax1.set_ylabel('PDOS / a.u.')
    ax1.set_xlim([0, np.max(freq_bin_centers_symmetry_points)])
    ax1.set_ylim([0, np.max(freq_hist_total)])
    ax1.legend()

    ax2.set_xlabel('Frequency $\\omega d / (2 \\pi c)$')
    ax2.set_ylabel('PDOS / a.u.')
    ax2.set_xlim([0, np.max(freq_bin_centers_random_k_25)])
    ax2.set_ylim([0, np.max(freq_hist_total)])
    ax2.legend()

    plt.tight_layout()

    # save plot if desired
    if save_plot:
        plt.savefig(save_path+filename_random_k + "_pdos_convergence_nr_bins_"
                    +str(nr_freq_bins) +".pdf", 
                    dpi=300)
        plt.clf()
    else:
        plt.show()


    # create a new figure, where the raveled and sorted frequencies are plotted 
    # against the mode number divided by the number of k points. 
    
    # Prepare all frequencies for plotting
    freq_vec_symmetry_points_sorted = np.sort(freq_vec_symmetry_points)
    freq_vec_gamma_sorted = np.sort(freq_array_gamma)
    freq_vec_random_k_25_sorted = np.sort(freq_vec_random_k_25)
    freq_vec_random_k_10_sorted = np.sort(freq_vec_random_k_10)
    freq_vec_random_k_1_sorted = np.sort(freq_array_random_k_1)
    freq_vec_total_sorted = np.sort(np.concatenate([
        freq_vec_symmetry_points_sorted, freq_vec_random_k_25_sorted]))
    
    # Set up the figure and gridspec layout
    fig = plt.figure(figsize=(8, 3.5))
    gs = gridspec.GridSpec(1, 2)

    # Create subplots with the specified widths
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # plot the total density of states, the symmetry points and the gamma point
    ax1.plot(np.arange(len(freq_vec_total_sorted))/33,
                freq_vec_total_sorted,
                "+", markersize=2, c='k', label="Total")
    ax1.plot(np.arange(len(freq_vec_symmetry_points_sorted))/8,
                freq_vec_symmetry_points_sorted,
                "+", markersize=2, label="Symmetry points")
    ax1.plot(np.arange(len(freq_vec_gamma_sorted)),
                freq_vec_gamma_sorted,
                "+", markersize=2, label="$\\Gamma$")
    ax1.set_xlabel('mode number')
    ax1.set_ylabel('Frequency $\\omega d / (2 \\pi c)$')
    ax1.set_xlim([0, 350])
    ax1.set_ylim([0, 0.3])
    ax1.legend(loc="lower right")

    # plot the total density of states, the 25 random k points, 15 random k
    # points and 10 random k points
    ax2.plot(np.arange(len(freq_vec_total_sorted))/33,
                freq_vec_total_sorted,
                "+", markersize=2, c='k', label="Total")
    ax2.plot(np.arange(len(freq_vec_random_k_25_sorted))/25,
                freq_vec_random_k_25_sorted,
                "+", markersize=2, label="25 random k points")
    ax2.plot(np.arange(len(freq_vec_random_k_10_sorted))/10,
                freq_vec_random_k_10_sorted,
                "+", markersize=2, label="10 random k points")
    ax2.plot(np.arange(len(freq_vec_random_k_1_sorted)),
                freq_vec_random_k_1_sorted,
                "+", markersize=2, label="1 random k point")
    
    ax2.set_xlabel('mode number')
    ax2.set_ylabel('Frequency $\\omega d / (2 \\pi c)$')
    ax1.set_xlim([0, 350])
    ax1.set_ylim([0, 0.3])
    ax2.legend(loc="lower right")
    plt.tight_layout()

    # save plot if desired
    if save_plot:
        plt.savefig(save_path+filename_random_k + "_sorted_frequencies.pdf", 
                    dpi=300)
    else:
        plt.show()

    ax1.set_xlim([210, 240])
    ax1.set_ylim([0.22, 0.27])
    ax2.set_xlim([210, 240])
    ax2.set_ylim([0.22, 0.27])
    plt.tight_layout()

    # save plot if desired
    if save_plot:
        plt.savefig(save_path+filename_random_k + "_sorted_frequencies_zoom.pdf", 
                    dpi=300)
    else:
        plt.show()

    return


def fcc_directional_band_diagram_symmetry_point_labels(zero_vector_indices):
    """ Get symmetry point labels for a directional band structure along the
    directions Gamma to X, L and K (and a bit further). """

    # set symmetry point labels
    symmetry_points = ["X", "L", "K+"]

    # initialize list of all labels
    symmetry_point_labels_list = []

    # fill list of all labels with symmetry points and given number of spaces 
    # in between
    for i in range(1, len(zero_vector_indices)):

        symmetry_point_labels = ["$\\Gamma$"]
        for j in range((zero_vector_indices[i]-zero_vector_indices[i-1])-2):
            symmetry_point_labels.append("")
        symmetry_point_labels.append(symmetry_points[i-1])

        symmetry_point_labels_list.append(symmetry_point_labels)

    return symmetry_point_labels_list


def plot_directional_pdos_fcc(ms=None,
        filename="some_structure", 
        save_plot=False,
        load_path="../band_structure_data/",
        save_path="../band_structure_plots/",
        nr_freq_bins=100,
        supercell_edge_length=4/np.sqrt(3)):
    """ Get the directional PDOS for data in the FCC lattice along the
    directions Gamma to X, L and K. For this, weigh the PDOS with the impedance
    which is calculated from the group velocities. """

    # if no mode solver object is given, load data from file
    if ms is None:
        # get frequency array
        k_points = np.loadtxt(load_path + filename + ".txt")[:, :3]
        freq_array = (np.loadtxt(load_path + filename + ".txt")[:, 3:]
                      / supercell_edge_length)

    else:
        # get frequency array
        k_points = ms.k_points
        freq_array = ms.all_freqs / supercell_edge_length

    num_modes = freq_array.shape[1] 

    # Find the indices at which the k_points are the zero vectors
    zero_vector_indices = np.where(np.all(k_points == 0, axis=1))[0]
    zero_vector_indices = np.append(zero_vector_indices, [len(k_points)])
    width_ratios = [
        (zero_vector_indices[i] - zero_vector_indices[i-1]) / len(k_points)
        for i in range(1, len(zero_vector_indices))]
    
    symmetry_point_labels_list = fcc_directional_band_diagram_symmetry_point_labels(
        zero_vector_indices)
    
    freq_array_list = [
        freq_array[zero_vector_indices[i-1]:zero_vector_indices[i]] 
        for i in range(1, len(zero_vector_indices))]
    k_points_list = [k_points[zero_vector_indices[i-1]:zero_vector_indices[i]]
                        for i in range(1, len(zero_vector_indices))]
    
    # get the distances between Gamma and the high symmetry points in units of
    # 2pi/a
    distances = [1, np.sqrt(3)/2, np.sqrt(2)]
    k_points_step_length_list = [distances[i] / len(k_points_list[i]) 
                                 for i in range(len(k_points_list))]
    
    # Set up the figure and gridspec layout
    fig = plt.figure(figsize=(4, 2.5))
    gs = gridspec.GridSpec(1, 3)

    # Create subplots with the specified widths
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharey=ax1)
    ax3 = fig.add_subplot(gs[2], sharey=ax1)

    ax_vec = [ax1, ax2, ax3]

    for i, ax in enumerate(ax_vec):
        # calculate the estimated group velocities of all modes as a function of
        # the k points (neglecting dispersion for simplicity)
        freq_diffs = abs(freq_array_list[i][1:, :] 
                         - freq_array_list[i][:-1, :])
        group_velocities = freq_diffs / k_points_step_length_list[i]
        impedances = 1 - np.abs((group_velocities-1)
                                /(group_velocities+1))**2
        impedances_vec = impedances.ravel()

        # ravel all frequencies
        freq_vec = freq_array_list[i][1:, :].ravel() 

        # create a histogram of the frequencies weighted by the impedance
        freq_hist, freq_bin_edges = np.histogram(freq_vec, bins=nr_freq_bins,
                                                weights=impedances_vec)
        freq_bin_centers = (freq_bin_edges[:-1] + freq_bin_edges[1:]) / 2

        ax.plot(freq_hist, freq_bin_centers, 'k-', linewidth=0.7)
        ax.set_xlim([0, np.max(freq_hist)])

    # Set y-axis labels only on the leftmost plot
    ax1.set_ylabel('Frequency $\\omega d / (2 \\pi c)$')
    ax2.tick_params(labelleft=False)
    ax3.tick_params(labelleft=False)

    ax1.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
    ax2.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
    ax3.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)

    # Sex x-axis labels
    ax1.set_xlabel("$\Gamma$ - X")
    ax2.set_xlabel("$\Gamma$ - L")
    ax3.set_xlabel("$\Gamma$ - K+")

    # Create title for the entire plot
    fig.suptitle("Directional weighted PDOS in a. u.")

    # Set axes limits
    ax1.set_ylim([0, np.max(freq_array)])
    ax1.set_xlim([0, np.max(freq_hist)])
    
    plt.tight_layout()

    # save plot if desired
    if save_plot:
        plt.savefig(save_path+filename + "_directional_pdos.pdf",
                    dpi=400)
        plt.clf()
    else:
        plt.show()

    return


def plot_directional_band_diagram_fcc(
        ms=None,
        filename="some_structure", 
        save_plot=False,
        load_path="../band_structure_data/",
        save_path="../band_structure_plots/",
        supercell_edge_length=4/np.sqrt(3)):
    """ For structure on a cub lattice but without point symmetries, create a 
    scatter plot band diagram and histogram of the frequencies in the band 
    diagram next to each other and save plot. """
    
    # if no mode solver object is given, load data from file
    if ms is None:
        # get frequency array
        k_points = np.loadtxt(load_path + filename + ".txt")[:, :3]
        freq_array = (np.loadtxt(load_path + filename + ".txt")[:, 3:]
                      / supercell_edge_length)

    else:
        # get frequency array
        k_points = ms.k_points
        freq_array = ms.all_freqs / supercell_edge_length

    num_modes = freq_array.shape[1] 

    # Find the indices at which the k_points are the zero vectors
    zero_vector_indices = np.where(np.all(k_points == 0, axis=1))[0]
    zero_vector_indices = np.append(zero_vector_indices, [len(k_points)])
    width_ratios = [
        (zero_vector_indices[i] - zero_vector_indices[i-1]) / len(k_points)
        for i in range(1, len(zero_vector_indices))]
    
    symmetry_point_labels_list = fcc_directional_band_diagram_symmetry_point_labels(
        zero_vector_indices)
    
    freq_array_list = [
        freq_array[zero_vector_indices[i-1]:zero_vector_indices[i]] 
        for i in range(1, len(zero_vector_indices))]

    # Set up the figure and gridspec layout
    fig = plt.figure(figsize=(4, 2.5))
    gs = gridspec.GridSpec(1, 3, width_ratios=width_ratios)

    # Create subplots with the specified widths
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharey=ax1)
    ax3 = fig.add_subplot(gs[2], sharey=ax1)

    # plot the band diagram for all high symmetry points
    for i in range(num_modes):
        ax1.plot(freq_array_list[0][:, i], 'k-', linewidth=0.3)

    for i in range(num_modes):
        ax2.plot(freq_array_list[1][:, i], 'k-', linewidth=0.3)

    for i in range(num_modes):
        ax3.plot(freq_array_list[2][:, i], 'k-', linewidth=0.3)

    # Set the x-axis ticks and labels
    ax1.set_xticks(range(len(symmetry_point_labels_list[0])))
    ax1.set_xticklabels(symmetry_point_labels_list[0])
    ax1.tick_params(axis=u'x', which=u'both',length=0)

    ax2.set_xticks(range(len(symmetry_point_labels_list[1])))
    ax2.set_xticklabels(symmetry_point_labels_list[1])
    ax2.tick_params(axis=u'x', which=u'both',length=0)

    ax3.set_xticks(range(len(symmetry_point_labels_list[2])))
    ax3.set_xticklabels(symmetry_point_labels_list[2])
    ax3.tick_params(axis=u'x', which=u'both',length=0)

    # Set y-axis labels only on the leftmost plot
    ax1.set_ylabel('Frequency $\\omega d / (2 \\pi c)$')
    ax2.tick_params(labelleft=False)
    ax3.tick_params(labelleft=False)

    # Set axes limits
    ax1.set_ylim([0, np.max(freq_array)])
    ax1.set_xlim([0, len(symmetry_point_labels_list[0])])
    ax2.set_xlim([0, len(symmetry_point_labels_list[1])])
    ax3.set_xlim([0, len(symmetry_point_labels_list[2])])

    plt.tight_layout()

    # save plot if desired
    if save_plot:
        plt.savefig(save_path+filename + "_directional_band_diagram.pdf",
                    dpi=400)
        plt.clf()
    else:
        plt.show()

    return


def binary_supercell(ms,
                     plotted_cell_edge_length=2., 
                     resolution_per_unit_length=20,
                     geometry_index=1.5):
    """ Get binary supercell from mode solver object. """

    # get resolution
    resolution = round(plotted_cell_edge_length * resolution_per_unit_length)

    # initialize array of binary supercell
    supercell = np.zeros((resolution, resolution, resolution), dtype=int)

    # get step length in cartesian coordinates
    cartesian_step_length = 1. / resolution_per_unit_length

    # loop through all voxels
    for i in range(resolution):
        for j in range(resolution):
            for k in range(resolution):

                # get cartesian coordinates of current voxel
                point_cartesian = mp.Vector3(
                    (i + 1 / 2) * cartesian_step_length, 
                    (j + 1 / 2) * cartesian_step_length,
                    (k + 1 / 2) * cartesian_step_length)

                # get coordinates in lattice basis
                point_lattice_basis = mp.cartesian_to_lattice(
                    point_cartesian, ms.geometry_lattice)

                # get epsilon at current point
                epsilon = ms.get_epsilon_point(point_lattice_basis)

                # modify supercell array if current point is inside an object
                if abs(epsilon ** 2 - geometry_index) < abs(epsilon ** 2 - 1):
                    supercell[i, j, k] = 1

    return supercell


def binary_supercell_epsilon(
        ms,
        plotted_cell_edge_length=2., 
        resolution_per_unit_length=20,
        eps_high=13.0,
        eps_low=1.0):
    """ Get binary supercell from mode solver object. """

    # get resolution
    resolution = round(plotted_cell_edge_length * resolution_per_unit_length)

    # initialize array of binary supercell
    supercell = np.zeros((resolution, resolution, resolution), dtype=int)

    # get step length in cartesian coordinates
    cartesian_step_length = 1. / resolution_per_unit_length

    # loop through all voxels
    for i in range(resolution):
        for j in range(resolution):
            for k in range(resolution):

                # get cartesian coordinates of current voxel
                point_cartesian = mp.Vector3(
                    (i + 1 / 2) * cartesian_step_length, 
                    (j + 1 / 2) * cartesian_step_length,
                    (k + 1 / 2) * cartesian_step_length)

                # get coordinates in lattice basis
                point_lattice_basis = mp.cartesian_to_lattice(
                    point_cartesian, ms.geometry_lattice)

                # get epsilon at current point
                epsilon = ms.get_epsilon_point(point_lattice_basis)

                # modify supercell array if current point is inside an object
                if eps_high>=epsilon and epsilon>=eps_low:
                    supercell[i, j, k] = 1

    return supercell


def plot_geometry(ms, 
                  plotted_cell_edge_length=2, 
                  resolution_per_unit_length=20, 
                  geometry_index=1.5,
                  save_plot=False, 
                  save_network_path="/plots/",
                  filename="some_structure.pdf"):
    """ Plot geometry from mode solver object in 3d plot and save plot if
    desired. """

    # get binary supercell
    supercell = binary_supercell(
        ms,
        plotted_cell_edge_length=plotted_cell_edge_length,
        resolution_per_unit_length=resolution_per_unit_length,
        geometry_index=geometry_index)

    # plot binary supercell
    ax = plt.figure().add_subplot(projection='3d')
    ax.voxels(supercell)

    # add axis labels
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')

    total_path=save_network_path+filename+".pdf"
    # save or display plot
    if save_plot:
        print("")
        print("plot will be saved: ", total_path)
        print("")

        plt.savefig(total_path)
        plt.clf()

        print("")
        print("plot is saved: ", total_path)
        print("")
    else:
        plt.show()

    return


def plot_geometry_epsilon(
        ms, 
        plotted_cell_edge_length=2, 
        resolution_per_unit_length=20, 
        eps_high=13.0,
        eps_low=1.0,
        save_plot=False, 
        save_network_path="/plots/",
        filename="some_structure.pdf"):
    """ Plot geometry from mode solver object in 3d plot and save plot if
    desired. """

    # get binary supercell
    supercell = binary_supercell_epsilon(
        ms,
        plotted_cell_edge_length=plotted_cell_edge_length,
        resolution_per_unit_length=resolution_per_unit_length,
        eps_high=eps_high,
        eps_low=eps_low)

    # plot binary supercell
    ax = plt.figure().add_subplot(projection='3d')
    ax.voxels(supercell)

    total_path=save_network_path+filename+".pdf"
    # save or display plot
    if save_plot:
        print("")
        print("plot will be saved: ", total_path)
        print("")

        plt.savefig(total_path)
        plt.clf()

        print("")
        print("plot is saved: ", total_path)
        print("")
    else:
        plt.show()

    return


def plot_geometry_pto(ms, 
                  radius,
                  plotted_cell_edge_length=2, 
                  resolution_per_unit_length=20, 
                  geometry_index=1.5,
                  save_plot=False, 
                  save_network_path="/plots/",
                  filename="some_structure.pdf"):
    """ Plot geometry from mode solver object in 3d plot and save plot if
    desired. Voxels at distance 'radius' from center (1/2,1/2,1/2) are colored red. """

    # get binary supercell
    supercell = binary_supercell(
        ms,
        plotted_cell_edge_length=plotted_cell_edge_length,
        resolution_per_unit_length=resolution_per_unit_length,
        geometry_index=geometry_index)

    # Prepare coordinates
    resolution = round(plotted_cell_edge_length * resolution_per_unit_length)
    x = np.linspace(0, 1, resolution, endpoint=False) + 0.5/resolution
    y = np.linspace(0, 1, resolution, endpoint=False) + 0.5/resolution
    z = np.linspace(0, 1, resolution, endpoint=False) + 0.5/resolution
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    dist = np.sqrt((X-0.5)**2 + (Y-0.5)**2 + (Z-0.5)**2)

    # Create color array: default gray, red for voxels at distance ~radius
    colors = np.empty(supercell.shape + (4,), dtype=float)
    colors[..., :] = [0.12156863, 0.46666667, 0.70588235, 1.0] 

    mask = (dist < radius) & (supercell == 1)
    colors[mask] = [0.83921569, 0.15294118, 0.15686275, 1.0]  # red

    # plot binary supercell with color
    ax = plt.figure().add_subplot(projection='3d')
    ax.voxels(supercell, facecolors=colors)
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_zticklabels([])

    total_path=save_network_path+filename+".pdf"
    # save or display plot
    if save_plot:
        print("")
        print("plot will be saved: ", total_path)
        print("")

        plt.savefig(total_path)
        plt.clf()

        print("")
        print("plot is saved: ", total_path)
        print("")
    else:
        plt.show()

    return


def plot_geometry_urh(ms, 
                  radius,
                  plotted_cell_edge_length=2, 
                  resolution_per_unit_length=20, 
                  geometry_index=1.5,
                  save_plot=False, 
                  save_network_path="/plots/",
                  filename="some_structure.pdf"):
    """ Plot geometry from mode solver object in 3d plot and save plot if
    desired. Voxels at distance 'radius' from center (1/2,1/2,1/2) are colored red. """

    # get binary supercell
    supercell = binary_supercell(
        ms,
        plotted_cell_edge_length=plotted_cell_edge_length,
        resolution_per_unit_length=resolution_per_unit_length,
        geometry_index=geometry_index)

    # Prepare coordinates
    resolution = round(plotted_cell_edge_length * resolution_per_unit_length)
    x = np.linspace(0, 1, resolution, endpoint=False) + 0.5/resolution
    y = np.linspace(0, 1, resolution, endpoint=False) + 0.5/resolution
    z = np.linspace(0, 1, resolution, endpoint=False) + 0.5/resolution
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    dist = np.sqrt((X-0.5)**2 + (Y-0.5)**2 + (Z-0.5)**2)
    
    dx = np.minimum(np.abs(X-0), 1 - np.abs(X-0))
    dy = np.minimum(np.abs(Y-0), 1 - np.abs(Y-0))
    dz = np.minimum(np.abs(Z-0), 1 - np.abs(Z-0))
    dist2 = np.sqrt(dx**2 + dy**2 + dz**2)
    #print(dist2)

    # Create color array: default gray, red for voxels at distance ~radius
    colors = np.empty(supercell.shape + (4,), dtype=float)
    colors[..., :] = [0.12156863, 0.46666667, 0.70588235, 1.0] # blue

    mask = (dist < radius) & (supercell == 1)
    colors[mask] = [0.83921569, 0.15294118, 0.15686275, 1.0]  # red

    mask2 = (dist2 < radius) & (supercell == 1)
    colors[mask2] = [0.17254902, 0.62745098, 0.17254902, 1.0]  # green

    # plot binary supercell with color
    ax = plt.figure().add_subplot(projection='3d')
    ax.voxels(supercell, facecolors=colors)
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_zticklabels([])

    total_path=save_network_path+filename+".pdf"
    # save or display plot
    if save_plot:
        print("")
        print("plot will be saved: ", total_path)
        print("")

        plt.savefig(total_path)
        plt.clf()

        print("")
        print("plot is saved: ", total_path)
        print("")
    else:
        plt.show()

    return


def plot_network(vertices):
    """ Plot a network given as a list of vertices where two adjacent vertices
    are connected by an edge. """

    # Convert the list into pairs of start and target points
    bond_pairs = [(vertices[i], vertices[i + 1]) 
                  for i in range(0, len(vertices), 2)]

    # Create a 3D plot
    fig = plt.figure()
    gs = gridspec.GridSpec(2, 3, height_ratios=[3, 1], width_ratios=[1, 1, 1])

    ax3d = fig.add_subplot(gs[0, 0], projection='3d')
    ax3d_2 = fig.add_subplot(gs[0, 2], projection='3d')
    ax2d_yz = fig.add_subplot(gs[1, 0])
    ax2d_xz = fig.add_subplot(gs[1, 1])
    ax2d_xy = fig.add_subplot(gs[1, 2])

    # Plot each bond
    for start, target in bond_pairs:
        x_vals = [start[0], target[0]]
        y_vals = [start[1], target[1]]
        z_vals = [start[2], target[2]]

        ax3d.plot(x_vals, y_vals, z_vals, c='b')  # Blue lines for vertices
        ax3d_2.plot(x_vals, y_vals, z_vals, c='b')  # Blue lines for vertices
        ax2d_yz.plot(y_vals, z_vals, c='b')
        ax2d_xz.plot(x_vals, z_vals, c='b')
        ax2d_xy.plot(x_vals, y_vals, c='b')

    # Change view to (1, 1, 1) direction
    elev = np.degrees(np.arcsin(1 / np.sqrt(3)))  # Compute elevation
    azim = 45  # Azimuth for (1, 1, 1)
    ax3d_2.view_init(elev=elev, azim=azim)

    # Set labels and aspect ratio
    ax3d.set_xlabel('X')
    ax3d.set_ylabel('Y')
    ax3d.set_zlabel('Z')
    ax3d.set_box_aspect([1, 1, 1])  # Equal aspect ratio

    ax3d_2.set_xlabel('X')
    ax3d_2.set_ylabel('Y')
    ax3d_2.set_zlabel('Z')
    ax3d_2.set_box_aspect([1, 1, 1])  # Equal aspect ratio

    ax2d_yz.set_xlabel('Y')
    ax2d_yz.set_ylabel('Z')
    ax2d_xz.set_xlabel('X')
    ax2d_xz.set_ylabel('Z')
    ax2d_xy.set_xlabel('X')
    ax2d_xy.set_ylabel('Y')

    ax2d_yz.set_aspect('equal')  # Equal aspect ratio
    ax2d_xz.set_aspect('equal')  # Equal aspect ratio
    ax2d_xy.set_aspect('equal')  # Equal aspect ratio

    plt.tight_layout()

    # Show the plot
    plt.savefig("lcs_network_plot.pdf")

    return


def plot_field(
        k_point_nr,
        mode_nr,
        k_points,
        network_index,
        background_index,
        converted_fields,
        converted_eps,
        min_mode_store_field,
        field,
        fill_fraction
    ):

    # plot 
    k_point=k_points[k_point_nr]
    eps_high=network_index**2
    eps_low=background_index**2
    eps_mean = np.round(fill_fraction* (eps_high - eps_low) + eps_low,2)

    # converted_fields shape: (k_points, modes, directions, x, y, z)
    # Get the field components for all directions
    field_x = converted_fields[k_point_nr, mode_nr, 0, ...]
    field_y = converted_fields[k_point_nr, mode_nr, 1, ...]
    field_z = converted_fields[k_point_nr, mode_nr, 2, ...]

    # Step 2: Compute the norm of the field at each point
    norm_fields = np.linalg.norm([field_x, field_y, field_z], axis=0)
    #print("norm_fields", norm_fields)

    # Step 3: Find the value such that field norms are above 1-fill_fraction
    fill_fraction_field_value = np.round(np.percentile(norm_fields, 100 * (1 - fill_fraction)),2)
    print(f"fill_fraction_"+field+f"field_value = {fill_fraction_field_value}")

    # Step 4: Create a binary mask (pixel_fields) where norm > threshold
    pixel_fields = (norm_fields > fill_fraction_field_value).astype(int)
    pixel_eps = (converted_eps > eps_mean).astype(int)

    # Step 5: Plot the 3D structure using matplotlib, showing only the voxels where pixel_fields==1
    fig = plt.figure()
    fig.suptitle('3D '+field+'-field and Epsilon Voxel Plot')
    ax = fig.add_subplot(111, projection='3d')

    # Find overlap
    overlap = (pixel_fields == 1) & (pixel_eps == 1)
    x_ol, y_ol, z_ol = np.where(overlap)
    ax.scatter(x_ol, y_ol, z_ol, c='magenta', marker='o', s=6, alpha=1.0, label='Overlap')

    # Plot the rest as before, but only where not overlapping
    x_idx, y_idx, z_idx = np.where((pixel_fields == 1) & (~overlap))
    ax.scatter(x_idx, y_idx, z_idx, c='blue', marker='o', s=2, alpha=0.7, label=field+'-field>'+str(fill_fraction_field_value))

    x_idx_eps, y_idx_eps, z_idx_eps = np.where((pixel_eps == 1) & (~overlap))
    ax.scatter(x_idx_eps, y_idx_eps, z_idx_eps, c='green', marker='o', s=2, alpha=0.7, label='eps>'+str(eps_mean))

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(f'k_point={k_point}, mode_nr={mode_nr+min_mode_store_field}, eps={eps_mean}, fill_fraction={fill_fraction}')
    ax.legend()
    plt.show()


def cub_X_M_Gamma_structure_symmetry_point_labels():
    """ Get symmetry point labels for total band structure of lattice with cub
    symmetry. """
    # set intervals between adjacent k_points for interpolation
    interpolation_k_points_list = [3, 5]

    # set symmetry point labels
    symmetry_points = ["X", "M", "$\\Gamma$"]

    # initialize list of all labels
    symmetry_point_labels = [symmetry_points[0]]

    # fill list of all labels with symmetry points and given number of spaces 
    # in between
    for i in range(len(interpolation_k_points_list)):
        for j in range(interpolation_k_points_list[i]):
            symmetry_point_labels.append("")

        symmetry_point_labels.append(symmetry_points[i + 1])

    return symmetry_point_labels


def plot_X_M_Gamma_efield_concentration(
        k_points,
        fraction_high_efield_in_high_eps_array,
        filename="some_structure",
        plot_path="band_structure_plots/"):
    """ Plot total band diagram for cub lattice from solver object or file and 
    save plot if desired. """

    k_points_nr=[i for i in range(len(k_points))]
    k_points_label=['X', '', '', '', 'M', '', '', '', '', '', '$\Gamma$']
    fig, ax = plt.subplots()
    ax.set_xticks(k_points_nr)
    ax.set_xticklabels(k_points_label)
    ax.scatter(k_points_nr, fraction_high_efield_in_high_eps_array, marker='o')
    ax.set_xlabel('k-points')
    ax.set_ylabel('Fraction high E-field in high epsilon')
    ax.set_title('Fraction of high E-field in high epsilon vs. k-point')

    plt.savefig(plot_path+filename + "_efield_concentration_1.pdf", dpi=300)

    return


def plot_X_M_Gamma_energy_density(
        k_points,
        energy_array,
        filename="some_structure",
        plot_path="band_structure_plots/"):
    """ Plot total band diagram for cub lattice from solver object or file and 
    save plot if desired. """

    k_points_nr=[i for i in range(len(k_points))]
    k_points_label=['X', '', '', '', 'M', '', '', '', '', '', '$\Gamma$']
    fig, ax = plt.subplots()
    ax.set_xticks(k_points_nr)
    ax.set_xticklabels(k_points_label)
    ax.scatter(k_points_nr, energy_array, marker='o')
    ax.set_xlabel('k-points')
    ax.set_ylabel('Energy density')
    ax.set_title('Energy density vs. k-point')

    plt.savefig(plot_path+filename + "_energy_density_1.pdf", dpi=300)

    return


def plot_X_M_Gamma_delta_k_0(
        k_points,
        delta_k_0_array,
        filename="some_structure",
        plot_path="band_structure_plots/"):
    """ Plot total band diagram for cub lattice from solver object or file and 
    save plot if desired. """

    k_points_nr=[i for i in range(len(k_points))]
    k_points_label=['X', '', '', '', 'M', '', '', '', '', '', '$\Gamma$']
    fig, ax = plt.subplots()
    ax.set_xticks(k_points_nr)
    ax.set_xticklabels(k_points_label)
    ax.scatter(k_points_nr, delta_k_0_array, marker='o')
    ax.set_xlabel('k-points')
    ax.set_ylabel('delta_k_0')
    ax.set_title('delta_k_0 vs. k-point')

    plt.savefig(plot_path+filename + "_delta_k_0_1.pdf", dpi=300)

    return


def plot_total_band_diagram_cub_ORC_lattice(
        ms=None,
        filename="some_structure", 
        save_plot=False,
        save_path="band_structure_plots/",
        load_path="band_structure_data/",
        supercell_edge_length=6.9282032302755105,
        nr_interpolation_pts=1,
        num_modes = 16):
    """ Plot total band diagram for cub lattice from solver object or file and 
    save plot if desired. """

    interpolation_vector = np.linspace(0, 1, nr_interpolation_pts+2)

    interp_k_points=np.zeros((52,3,3))
    interp_freq_array=np.zeros((52,num_modes,3))

    # if no mode solver object is given, load data from file
    if ms is None:
        for nr_interp, interp in enumerate(interpolation_vector):

            filename_interpolation_appendix=(
                "_nr_interp=" + str(nr_interp) + "_B_" + ".txt"
            )
            # get frequency array
            #print("A:", np.loadtxt(load_path + filename + filename_interpolation_appendix)[:])
            #print("B:", np.loadtxt(load_path + filename + filename_interpolation_appendix)[:,0])
            k_points = np.loadtxt(load_path + filename + filename_interpolation_appendix)[:, :3]
            freq_array = np.loadtxt(load_path + filename + filename_interpolation_appendix)[:, 3:]
            #print("k_points.shape", k_points.shape)
            #print("freq_array.shape", freq_array.shape)

            interp_k_points[:,:,nr_interp]=k_points
            interp_freq_array[:,:,nr_interp]=freq_array
           

        #interp_k_points=np.stack(interp_k_points, axis=0)
        #interp_freq_array=np.stack(interp_freq_array, axis=0)
        #print("interp_freq_array.shape", interp_freq_array.shape)
    else:

        # get frequency array
        k_points = ms.k_points
        freq_array = ms.all_freqs

    num_modes = freq_array.shape[1] 
    #print("num_modes",num_modes)

    # Set x-axis labels
    band_diagram_labels = cub_total_band_structure_ORC_lattice_labels()

    print("band_diagram_labels",band_diagram_labels)

    interpolation_k_points_list = np.array([1]+[4]*9+[1,4,1,4,1,4])

    #Calculate the number of k_points that are in the main band diagram and the 3 other parts of the band diagram 
    interpolation_k_points_parts_list = np.array([])
    start_idx = 0

    for i, val in enumerate(interpolation_k_points_list):
        if val == 1 and i!=0:
            # sum from last 0 (or start) up to this 0 (not including this 0)
            part_sum = sum(interpolation_k_points_list[start_idx:i])
            interpolation_k_points_parts_list=np.append(interpolation_k_points_parts_list, part_sum)
            start_idx = i + 1  # start after this 0

    # If the list does not end with 0, sum the remaining part
    if start_idx < len(interpolation_k_points_list):
        part_sum = sum(interpolation_k_points_list[start_idx:])
        interpolation_k_points_parts_list=np.append(interpolation_k_points_parts_list, part_sum)

    interpolation_k_points_parts_list=interpolation_k_points_parts_list.astype(int)
    #print("interp",interpolation_k_points_parts_list)

    ratio_side_band_diagram_to_main_band_diagram=interpolation_k_points_parts_list/interpolation_k_points_parts_list[0]
    #print("ratio", ratio_side_band_diagram_to_main_band_diagram)

    cumulative_interpolation_k_points_parts_list = np.cumsum(interpolation_k_points_parts_list)
    print("cumulative_interpolation_k_points_parts_list", cumulative_interpolation_k_points_parts_list)

    # Set up the figure and gridspec layout

    fig = plt.figure(figsize=(6, 3.0))
    gs = gridspec.GridSpec(1, 4, 
        width_ratios=ratio_side_band_diagram_to_main_band_diagram)#TODO here is a float len() problem 

    # Prepare the subplots
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharey=ax1)
    ax3 = fig.add_subplot(gs[2], sharey=ax1)
    ax4 = fig.add_subplot(gs[3], sharey=ax1)

    color_array=["red", "blue", "green"]
    color_wanted_for_plot=["red", "blue", "green"] #["blue"] 

    for nr_interp, interp in enumerate(interpolation_vector):
        color=color_array[nr_interp]
        freq_array=interp_freq_array[:,:,nr_interp]
        #print("freq_array", freq_array)
        #print("freq_array.shape", freq_array.shape)
        print(num_modes)
        for i in range(num_modes): #TODO: what is num_mode and  why freq_array is (64,4) in shape? 
            print("i",i)

            #"""

            if not (color in color_wanted_for_plot):
                continue
            #if not (color=="green" and (i in [0,1,2,3,4,5,6,7,8,9,10] ) ):
            #    continue
            #"""
        
            print("A",freq_array[:cumulative_interpolation_k_points_parts_list[0], i] )
            #print("interpolation_k_points_parts_list[0]",interpolation_k_points_parts_list[0])
            #print("C: ",freq_array[:interpolation_k_points_parts_list[0]+1])
            #print("D: ",freq_array[:interpolation_k_points_parts_list[0]+1, i]  )
            #print("E: ",freq_array[:interpolation_k_points_parts_list[0]+1, i].shape  )
            ax1.plot((freq_array[:cumulative_interpolation_k_points_parts_list[0], i]  
                    / supercell_edge_length) , '-', linewidth=0.3, color=color)
            
            #print("cumulative_interpolation_k_points_parts_list[0]+1:cumulative_interpolation_k_points_parts_list[1]+1", cumulative_interpolation_k_points_parts_list[0]+1, " ", cumulative_interpolation_k_points_parts_list[1]+1 )

            ax2.plot((freq_array[cumulative_interpolation_k_points_parts_list[0]:cumulative_interpolation_k_points_parts_list[1]+1, i] 
                    / supercell_edge_length) , '-', linewidth=0.3, color=color)
        
            ax3.plot((freq_array[cumulative_interpolation_k_points_parts_list[1]+1:cumulative_interpolation_k_points_parts_list[2]+2, i] 
                    / supercell_edge_length) , '-', linewidth=0.3, color=color)
            
            ax4.plot((freq_array[cumulative_interpolation_k_points_parts_list[2]+2:, i] 
                    / supercell_edge_length) , '-', linewidth=0.3, color=color)

    # Plot main band diagram path  
    ax1.set_ylabel('Frequency $\\omega d / (2 \\pi c)$')

    #print("interpolation_k_points_parts_list[0]", interpolation_k_points_parts_list[0])
    #print("range(interpolation_k_points_parts_list[0]+1)", range(interpolation_k_points_parts_list[0]+1))

    #print("A",band_diagram_labels[:cumulative_interpolation_k_points_parts_list[0]])
    #print("A",band_diagram_labels[cumulative_interpolation_k_points_parts_list[0]:cumulative_interpolation_k_points_parts_list[1]+1])
    #print("A",band_diagram_labels[cumulative_interpolation_k_points_parts_list[1]+1:cumulative_interpolation_k_points_parts_list[2]+2])
    # print("A",band_diagram_labels[cumulative_interpolation_k_points_parts_list[2]+2:cumulative_interpolation_k_points_parts_list[3]+3])
    
    ax1.set_xticks(range(interpolation_k_points_parts_list[0]))
    ax1.set_xticklabels(band_diagram_labels[
        :cumulative_interpolation_k_points_parts_list[0]])

    ax1.set_ylim([0, 1.025*np.max(interp_freq_array)/supercell_edge_length])
    ax1.set_xlim([0, interpolation_k_points_parts_list[0]-1])

    # Plot first part of additional band diagram path   
    ax2.set_xticks(range(interpolation_k_points_parts_list[1]+1))
    ax2.set_xticklabels(band_diagram_labels[
        cumulative_interpolation_k_points_parts_list[0]:cumulative_interpolation_k_points_parts_list[1]+1])

    ax2.tick_params(labelleft=False)
    ax2.set_xlim([0, interpolation_k_points_parts_list[1]])

    # Plot second part of additional band diagram path  
    ax3.set_xticks(range(interpolation_k_points_parts_list[2]+1))
    ax3.set_xticklabels(band_diagram_labels[
        cumulative_interpolation_k_points_parts_list[1]+1:cumulative_interpolation_k_points_parts_list[2]+2])

    ax3.tick_params(labelleft=False)
    ax3.set_xlim([0, interpolation_k_points_parts_list[2]])


    # Plot first part of additional band diagram path   
    ax4.set_xticks(range(interpolation_k_points_parts_list[3]+1))
    ax4.set_xticklabels(band_diagram_labels[
        cumulative_interpolation_k_points_parts_list[2]+2:cumulative_interpolation_k_points_parts_list[3]+3])

    ax4.tick_params(labelleft=False)
    ax4.set_xlim([0, interpolation_k_points_parts_list[3]])


    plt.tight_layout()

    # save plot if desired
    if save_plot:
        plt.savefig(save_path+filename + "_band_diagram_" + str(color_wanted_for_plot) + ".pdf", dpi=300)
        plt.clf()
    else:
        plt.show()

    return


def plot_total_band_diagram_cub_ORC_lattice_ordered_interpolation_1MC_and_1MC_relaxed(
        ms=None,
        filename="some_structure", 
        filename_relaxed="some_structure",
        save_plot=False,
        save_path="band_structure_plots/",
        load_path="band_structure_data/",
        supercell_edge_length=6.9282032302755105,
        nr_interpolation_pts=1,
        num_modes = 16):
    """ Plot total band diagram for cub lattice from solver object or file and 
    save plot if desired. """

    interpolation_vector = np.linspace(0, 1, nr_interpolation_pts+2)

    interp_k_points=np.zeros((52,3,3+1))
    interp_freq_array=np.zeros((52,num_modes,3+1))

    # if no mode solver object is given, load data from file
    if ms is None:
        for nr_interp, interp in enumerate(interpolation_vector):

            filename_interpolation_appendix=(
                "_nr_interp=" + str(nr_interp) + "_B_" + ".txt"
            )
            k_points = np.loadtxt(load_path + filename + filename_interpolation_appendix)[:, :3]
            freq_array = np.loadtxt(load_path + filename + filename_interpolation_appendix)[:, 3:]

            interp_k_points[:,:,nr_interp]=k_points
            interp_freq_array[:,:,nr_interp]=freq_array

        # Relaxed 
        interp_k_points[:,:,3]=np.loadtxt(load_path + filename_relaxed + filename_interpolation_appendix)[:, :3]
        interp_freq_array[:,:,3]=np.loadtxt(load_path + filename_relaxed + filename_interpolation_appendix)[:, 3:]

    else:

        # get frequency array
        k_points = ms.k_points
        freq_array = ms.all_freqs

    num_modes = freq_array.shape[1] 

    # Set x-axis labels
    band_diagram_labels = cub_total_band_structure_ORC_lattice_labels()
    print("band_diagram_labels",band_diagram_labels)

    interpolation_k_points_list = np.array([1]+[4]*9+[1,4,1,4,1,4])

    #Calculate the number of k_points that are in the main band diagram and the 3 other parts of the band diagram 
    interpolation_k_points_parts_list = np.array([])
    start_idx = 0

    for i, val in enumerate(interpolation_k_points_list):
        if val == 1 and i!=0:
            # sum from last 0 (or start) up to this 0 (not including this 0)
            part_sum = sum(interpolation_k_points_list[start_idx:i])
            interpolation_k_points_parts_list=np.append(interpolation_k_points_parts_list, part_sum)
            start_idx = i + 1  # start after this 0

    # If the list does not end with 0, sum the remaining part
    if start_idx < len(interpolation_k_points_list):
        part_sum = sum(interpolation_k_points_list[start_idx:])
        interpolation_k_points_parts_list=np.append(interpolation_k_points_parts_list, part_sum)

    interpolation_k_points_parts_list=interpolation_k_points_parts_list.astype(int)
    #print("interp",interpolation_k_points_parts_list)

    ratio_side_band_diagram_to_main_band_diagram=interpolation_k_points_parts_list/interpolation_k_points_parts_list[0]
    #print("ratio", ratio_side_band_diagram_to_main_band_diagram)

    cumulative_interpolation_k_points_parts_list = np.cumsum(interpolation_k_points_parts_list)
    print("cumulative_interpolation_k_points_parts_list", cumulative_interpolation_k_points_parts_list)

    # Set up the figure and gridspec layout

    fig = plt.figure(figsize=(6, 3.0))
    gs = gridspec.GridSpec(1, 4, 
        width_ratios=ratio_side_band_diagram_to_main_band_diagram)

    # Prepare the subplots
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharey=ax1)
    ax3 = fig.add_subplot(gs[2], sharey=ax1)
    ax4 = fig.add_subplot(gs[3], sharey=ax1)

    color_array=["black", "red", "lightcoral", "blue"]
    color_wanted_for_plot=["black", "red", "lightcoral", "blue"] #["black", "red", "lightcoral", "blue"]

    interpolation_vector=np.append(interpolation_vector,4)
    for nr_interp, interp in enumerate(interpolation_vector):
        color=color_array[nr_interp]
        freq_array=interp_freq_array[:,:,nr_interp]

        print(num_modes)
        for i in range(num_modes):
            print("i",i)

            #"""

            if not (color in color_wanted_for_plot):
                continue
            #if not (color=="green" and (i in [0,1,2,3,4,5,6,7,8,9,10] ) ):
            #    continue
            #"""
        
            print("A",freq_array[:cumulative_interpolation_k_points_parts_list[0], i] )

            ax1.plot((freq_array[:cumulative_interpolation_k_points_parts_list[0], i]  
                    / supercell_edge_length) , '-', linewidth=0.3, color=color)
            
            ax2.plot((freq_array[cumulative_interpolation_k_points_parts_list[0]:cumulative_interpolation_k_points_parts_list[1]+1, i] 
                    / supercell_edge_length) , '-', linewidth=0.3, color=color)
        
            ax3.plot((freq_array[cumulative_interpolation_k_points_parts_list[1]+1:cumulative_interpolation_k_points_parts_list[2]+2, i] 
                    / supercell_edge_length) , '-', linewidth=0.3, color=color)
            
            ax4.plot((freq_array[cumulative_interpolation_k_points_parts_list[2]+2:, i] 
                    / supercell_edge_length) , '-', linewidth=0.3, color=color)

    # Plot main band diagram path  
    ax1.set_ylabel('Frequency $\\omega d / (2 \\pi c)$')

    ax1.set_xticks(range(interpolation_k_points_parts_list[0]))
    ax1.set_xticklabels(band_diagram_labels[
        :cumulative_interpolation_k_points_parts_list[0]])

    ax1.set_ylim([0, 1.025*np.max(interp_freq_array)/supercell_edge_length])
    ax1.set_xlim([0, interpolation_k_points_parts_list[0]-1])

    # Plot first part of additional band diagram path   
    ax2.set_xticks(range(interpolation_k_points_parts_list[1]+1))
    ax2.set_xticklabels(band_diagram_labels[
        cumulative_interpolation_k_points_parts_list[0]:cumulative_interpolation_k_points_parts_list[1]+1])

    ax2.tick_params(labelleft=False)
    ax2.set_xlim([0, interpolation_k_points_parts_list[1]])

    # Plot second part of additional band diagram path  
    ax3.set_xticks(range(interpolation_k_points_parts_list[2]+1))
    ax3.set_xticklabels(band_diagram_labels[
        cumulative_interpolation_k_points_parts_list[1]+1:cumulative_interpolation_k_points_parts_list[2]+2])

    ax3.tick_params(labelleft=False)
    ax3.set_xlim([0, interpolation_k_points_parts_list[2]])

    # Plot first part of additional band diagram path   
    ax4.set_xticks(range(interpolation_k_points_parts_list[3]+1))
    ax4.set_xticklabels(band_diagram_labels[
        cumulative_interpolation_k_points_parts_list[2]+2:cumulative_interpolation_k_points_parts_list[3]+3])

    ax4.tick_params(labelleft=False)
    ax4.set_xlim([0, interpolation_k_points_parts_list[3]])

    plt.tight_layout()

    # save plot if desired
    if save_plot:
        plt.savefig(save_path+filename + "_band_diagram_" + str(color_wanted_for_plot) + ".pdf", dpi=300)
        plt.clf()
    else:
        plt.show()

    return


def plot_total_band_diagram_cub_ORC_lattice_ordered_interpolation_1MC_and_1MC_relaxed_zoom_BG(
        ms=None,
        filename="some_structure", 
        filename_relaxed="some_structure",
        save_plot=False,
        save_path="band_structure_plots/",
        load_path="band_structure_data/",
        supercell_edge_length=6.9282032302755105,
        nr_interpolation_pts=1,
        num_modes = 16):
    """ Plot total band diagram for cub lattice from solver object or file and 
    save plot if desired. """

    interpolation_vector = np.linspace(0, 1, nr_interpolation_pts+2)

    interp_k_points=np.zeros((52,3,3+1))
    interp_freq_array=np.zeros((52,num_modes,3+1))

    # if no mode solver object is given, load data from file
    if ms is None:
        for nr_interp, interp in enumerate(interpolation_vector):

            filename_interpolation_appendix=(
                "_nr_interp=" + str(nr_interp) + "_B_" + ".txt"
            )
            k_points = np.loadtxt(load_path + filename + filename_interpolation_appendix)[:, :3]
            freq_array = np.loadtxt(load_path + filename + filename_interpolation_appendix)[:, 3:]

            interp_k_points[:,:,nr_interp]=k_points
            interp_freq_array[:,:,nr_interp]=freq_array

        # Relaxed 
        interp_k_points[:,:,3]=np.loadtxt(load_path + filename_relaxed + filename_interpolation_appendix)[:, :3]
        interp_freq_array[:,:,3]=np.loadtxt(load_path + filename_relaxed + filename_interpolation_appendix)[:, 3:]

    else:

        # get frequency array
        k_points = ms.k_points
        freq_array = ms.all_freqs

    num_modes = freq_array.shape[1] 

    # Set x-axis labels
    band_diagram_labels = cub_total_band_structure_ORC_lattice_labels()
    print("band_diagram_labels",band_diagram_labels)

    interpolation_k_points_list = np.array([1]+[4]*9+[1,4,1,4,1,4])

    #Calculate the number of k_points that are in the main band diagram and the 3 other parts of the band diagram 
    interpolation_k_points_parts_list = np.array([])
    start_idx = 0

    for i, val in enumerate(interpolation_k_points_list):
        if val == 1 and i!=0:
            # sum from last 0 (or start) up to this 0 (not including this 0)
            part_sum = sum(interpolation_k_points_list[start_idx:i])
            interpolation_k_points_parts_list=np.append(interpolation_k_points_parts_list, part_sum)
            start_idx = i + 1  # start after this 0

    # If the list does not end with 0, sum the remaining part
    if start_idx < len(interpolation_k_points_list):
        part_sum = sum(interpolation_k_points_list[start_idx:])
        interpolation_k_points_parts_list=np.append(interpolation_k_points_parts_list, part_sum)

    interpolation_k_points_parts_list=interpolation_k_points_parts_list.astype(int)
    #print("interp",interpolation_k_points_parts_list)

    ratio_side_band_diagram_to_main_band_diagram=interpolation_k_points_parts_list/interpolation_k_points_parts_list[0]
    #print("ratio", ratio_side_band_diagram_to_main_band_diagram)

    cumulative_interpolation_k_points_parts_list = np.cumsum(interpolation_k_points_parts_list)
    print("cumulative_interpolation_k_points_parts_list", cumulative_interpolation_k_points_parts_list)

    # Set up the figure and gridspec layout

    fig = plt.figure(figsize=(6, 3.0))
    gs = gridspec.GridSpec(1, 4, 
        width_ratios=ratio_side_band_diagram_to_main_band_diagram)

    # Prepare the subplots
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharey=ax1)
    ax3 = fig.add_subplot(gs[2], sharey=ax1)
    ax4 = fig.add_subplot(gs[3], sharey=ax1)

    color_array=["black", "red", "lightcoral", "blue"]
    color_wanted_for_plot=["black", "red", "lightcoral", "blue"] #["black", "red", "lightcoral", "blue"]
    legend_labels = ["Ordered ctn", "Interpolated ctn", "ctn with 1 MC, R=No, Q=No", "ctn with 1 MC, R=Yes, Q=No"]
    legend_handles = [
        Line2D([0], [0], color=color, linewidth=0.3, linestyle='-',
            label=label)
    for color, label in zip(color_wanted_for_plot, legend_labels)
]
    # Add the legend to your axis (e.g., ax1)

    ax1.legend(
        handles=legend_handles,
        loc='upper center',
        bbox_to_anchor=(0.5, 1.18),
        ncol=len(legend_handles),
        frameon=False,
        fontsize=4)

    interpolation_vector=np.append(interpolation_vector,4)
    for nr_interp, interp in enumerate(interpolation_vector):
        color=color_array[nr_interp]
        freq_array=interp_freq_array[:,:,nr_interp]

        print(num_modes)
        for i in range(num_modes):
            print("i",i)

            #"""

            if not (color in color_wanted_for_plot):
                continue
            #if not (color=="green" and (i in [0,1,2,3,4,5,6,7,8,9,10] ) ):
            #    continue
            #"""
        
            print("A",freq_array[:cumulative_interpolation_k_points_parts_list[0], i] )

            ax1.plot((freq_array[:cumulative_interpolation_k_points_parts_list[0], i]  
                    / supercell_edge_length) , '-', linewidth=0.3, color=color)
            
            ax2.plot((freq_array[cumulative_interpolation_k_points_parts_list[0]:cumulative_interpolation_k_points_parts_list[1]+1, i] 
                    / supercell_edge_length) , '-', linewidth=0.3, color=color)
        
            ax3.plot((freq_array[cumulative_interpolation_k_points_parts_list[1]+1:cumulative_interpolation_k_points_parts_list[2]+2, i] 
                    / supercell_edge_length) , '-', linewidth=0.3, color=color)
            
            ax4.plot((freq_array[cumulative_interpolation_k_points_parts_list[2]+2:, i] 
                    / supercell_edge_length) , '-', linewidth=0.3, color=color)

    # Plot main band diagram path  
    ax1.set_ylabel('Frequency $\\omega d / (2 \\pi c)$')

    ax1.set_xticks(range(interpolation_k_points_parts_list[0]))
    ax1.set_xticklabels(band_diagram_labels[
        :cumulative_interpolation_k_points_parts_list[0]])

    ax1.set_ylim([0.16, 0.23])
    ax1.set_xlim([0, interpolation_k_points_parts_list[0]-1])

    # Plot first part of additional band diagram path   
    ax2.set_xticks(range(interpolation_k_points_parts_list[1]+1))
    ax2.set_xticklabels(band_diagram_labels[
        cumulative_interpolation_k_points_parts_list[0]:cumulative_interpolation_k_points_parts_list[1]+1])

    ax2.tick_params(labelleft=False)
    ax2.set_xlim([0, interpolation_k_points_parts_list[1]])

    # Plot second part of additional band diagram path  
    ax3.set_xticks(range(interpolation_k_points_parts_list[2]+1))
    ax3.set_xticklabels(band_diagram_labels[
        cumulative_interpolation_k_points_parts_list[1]+1:cumulative_interpolation_k_points_parts_list[2]+2])

    ax3.tick_params(labelleft=False)
    ax3.set_xlim([0, interpolation_k_points_parts_list[2]])

    # Plot first part of additional band diagram path   
    ax4.set_xticks(range(interpolation_k_points_parts_list[3]+1))
    ax4.set_xticklabels(band_diagram_labels[
        cumulative_interpolation_k_points_parts_list[2]+2:cumulative_interpolation_k_points_parts_list[3]+3])

    ax4.tick_params(labelleft=False)
    ax4.set_xlim([0, interpolation_k_points_parts_list[3]])

    plt.tight_layout()

    # save plot if desired
    if save_plot:
        plt.savefig(save_path+filename + "_band_diagram_" + str(color_wanted_for_plot) + ".pdf", dpi=300)
        plt.clf()
    else:
        plt.show()

    return


def get_freqs_effective_medium_from_calculated_freqs(
    supercell_edge_length,
    k_points,
    num_modes,
    freq_max):
    """ For given k_points (list of numpy vectors), and supercell edge length, 
    calculate the frequencies of the eigenstates of a effective medium, where
    the effective refractive index is determined from the highest frequency of
    an MPB calculation.
    """

    # Calculate the effective refractive index from the maximal frequency of 
    # the MPB calculation and its mode number 
    n_eff = np.cbrt((3*num_modes)
                    /(8*np.pi*supercell_edge_length**3*freq_max**3))

    nr_considered_brillouin_zones=4
    r=range(-nr_considered_brillouin_zones,nr_considered_brillouin_zones+1)

    all_freqs = []

    for k_point in k_points:

        # Calculate all k-points in the neighboring Brillouin zones
        k_point_array=[np.array([h,k,l])+k_point 
                       for h in r for k in r for l in r]

        # Determine the normalized frequencies and add them twice to account
        # for the two polarization states
        norm_freqs=[1/(supercell_edge_length*n_eff)*np.linalg.norm(k_point) 
                    for k_point in k_point_array]
        norm_freqs+=norm_freqs
        all_freqs += norm_freqs

    freqs_sorted=np.sort(np.round(all_freqs,decimals=3))
    return freqs_sorted, n_eff


def get_freqs_effective_medium(
    geometry_index,
    supercell_edge_length,
    k_points):
    """ For given k_points (list of numpy vectors), and supercell edge length, 
    calculate the frequencies of the eigenstates of a effective medium
    """

    # Estimate the effective refractive index based on the fill fraction
    # and the refractive index of the geometry
    n_air = 1
    fill_fraction = n_air / (n_air + geometry_index)
    n_eff = geometry_index * fill_fraction + n_air * (1 - fill_fraction)
    #print("Simplest model n_eff = ", n_eff)

    nr_considered_brillouin_zones=4
    r=range(-nr_considered_brillouin_zones,nr_considered_brillouin_zones+1)

    all_freqs = []

    for k_point in k_points:

        # Calculate all k-points in the neighboring Brillouin zones
        k_point_array=[np.array([h,k,l])+k_point 
                       for h in r for k in r for l in r]

        # Determine the normalized frequencies and add them twice to account
        # for the two polarization states
        norm_freqs=[1/(supercell_edge_length*n_eff)*np.linalg.norm(k_point) 
                    for k_point in k_point_array]
        norm_freqs+=norm_freqs
        all_freqs += norm_freqs

    freqs_sorted=np.sort(np.round(all_freqs,decimals=3))
    return freqs_sorted, n_eff


def plot_freq_vs_mode_number_zoom(ms=None,
    load_filename="some_structure", 
    save_filename=None,
    save_plot=False,
    load_path="../band_structure_data/",
    save_path="../band_structure_plots/",
    supercell_edge_length=6.9282032302755105,
    mode_nr_lims=(90, 100),
    k_point_labels=None):
    """ Plot frequency vs. mode number for a range of mode numbers. This is
    usually used to identify the mode number where a PBG occurs.
    """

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

    mode_numbers_per_k_point=np.arange(freq_array.shape[1])

    if k_point_labels==None:
        k_point_labels = [f"k-point {i+1}" for i in range(freq_array.shape[0])]

    # Plot frequency vs. mode number
    plt.figure(figsize=(6, 4))
    
    # for each k point, create a scatter plot with a different color
    for i in range(freq_array.shape[0]):
        plt.scatter(
            x=mode_numbers_per_k_point[mode_nr_lims[0]:mode_nr_lims[1]], 
            y=freq_array[i, mode_nr_lims[0]:mode_nr_lims[1]], 
            label=k_point_labels[i])

    plt.xlabel("Mode number")
    plt.ylabel("Frequency $\\omega d / (2 \\pi c)$")
    plt.grid()
    plt.legend()
    plt.tight_layout()
    if save_plot:
        plt.savefig(save_path+save_filename + "_freq_vs_mode_number_zoom.pdf", dpi=300)
        plt.clf()
    else:
        plt.show()

    return


def plot_pdos_cub_three_points_Gamma_to_X(
    ms=None,
    load_filename="some_structure", 
    save_filename=None,
    save_plot=False,
    load_path="../band_structure_data/",
    save_path="../band_structure_plots/",
    nr_bins=50,
    supercell_edge_length=6.9282032302755105,
    ylim=None):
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

    hist_mpb, bin_edges = np.histogram(freqs_mpb, bins=nr_bins)

    # get the mode number parameter N0 from N(omega) = N0 * freq^3
    N0 = len(freqs_mpb) / np.max(freqs_mpb)**3

    # we can determine the effective refractive index from 
    # N0=(8*pi*supercell_edge_length^3*n_eff^3)/3
    n_eff = np.cbrt((3*N0)/(8*np.pi*supercell_edge_length**3))

    # get the mode number for each bin in an effective medium
    mode_numbers_per_bin_effective = N0 * ((bin_edges[1:])**3 - (bin_edges[:-1])**3)

    pdos = hist_mpb / mode_numbers_per_bin_effective
    freqs = 0.5 * (bin_edges[1:] + bin_edges[:-1])

    if ylim == None:
        ylim = 1.1 * np.max(pdos)

    plt.figure(figsize=(6, 4))
    # put a dashed horizontal line at y=1 to indicate the effective medium limit
    plt.axhline(y=1, color='k', linestyle='--')

    plt.step(freqs, pdos, where='mid')
    plt.xlabel(r"Frequency $\nu = \omega d / (2 \pi c)$")
    plt.ylabel(r'$\rho(\nu)/\rho_\mathrm{eff}(\nu)$')
    plt.ylim(0, ylim)

    plt.tight_layout()
    if save_plot:
        plt.savefig(save_path + save_filename + '_pdos.pdf', dpi=300)
    plt.show()

    return n_eff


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
    load_path="../band_structure_data/",
    save_path="../band_structure_plots/",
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
    load_path="../band_structure_data/",
    save_path="../band_structure_plots/",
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

    hist_mpb, bin_edges = np.histogram(freqs_mpb, bins=nr_bins)

    # get the mode number parameter N0 from N(omega) = N0 * freq^3
    N0 = len(freqs_mpb) / np.max(freqs_mpb)**3

    # we can determine the effective refractive index from 
    # N0=(8*pi*supercell_edge_length^3*n_eff^3)/3
    n_eff = np.cbrt((3*N0)/(8*np.pi*supercell_edge_length**3))

    # get the mode number for each bin in an effective medium
    mode_numbers_per_bin_effective = N0 * ((bin_edges[1:])**3 - (bin_edges[:-1])**3)

    pdos = hist_mpb / mode_numbers_per_bin_effective
    freqs = 0.5 * (bin_edges[1:] + bin_edges[:-1])

    if ylim == None:
        ylim = 1.1 * np.max(pdos)

    fig, ax_pdos = plt.subplots(figsize=(6, 4))
    # put a dashed horizontal line at y=1 to indicate the effective medium limit
    ax_pdos.axhline(y=1, color='tab:blue', linestyle='--', lw=2, alpha=0.5)

    ax_pdos.step(
        freqs,
        pdos,
        where='mid',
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


def plot_pdos_fcc_three_points_Gamma_to_X_with_reflectance(
    ms=None,
    load_filename="some_structure", 
    save_filename=None,
    save_plot=False,
    load_path="../band_structure_data/",
    save_path="../band_structure_plots/",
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


def plot_pdos_bcc_three_points_Gamma_to_X_with_reflectance(
    ms=None,
    load_filename="some_structure", 
    save_filename=None,
    save_plot=False,
    load_path="../band_structure_data/",
    save_path="../band_structure_plots/",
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


def plot_pdos_comparison_effective_medium(
    ms=None,
    load_filename="some_structure", 
    save_filename=None,
    save_plot=False,
    load_path="../band_structure_data/",
    save_path="../band_structure_plots/",
    geometry_index=3.6,
    supercell_edge_length=6.9282032302755105):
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

    num_modes = freq_array.shape[1]
    freqs_mpb=np.sort(np.matrix.flatten(freq_array))
    mode_numbers=np.arange(freqs_mpb.shape[0])

    # Get the mode frequencies for an effective medium
    freqs_eff_medium, n_eff = get_freqs_effective_medium(
        geometry_index=geometry_index,
        supercell_edge_length=supercell_edge_length,
        k_points=k_points
    )

    # Consider the same number of effective medium frequencies as for the MPB
    # calculation
    freqs_eff_medium = freqs_eff_medium[:num_modes*len(k_points)]
    
    # splrep and splev seem to work good with k=3 and s=1/600
    k=5
    s=1/250
    spline_mpb = splrep(mode_numbers, freqs_mpb, k=k, s=s)
    spline_eff_medium = splrep(mode_numbers, freqs_eff_medium, k=k, s=s)

    # Plot with shared y-axis
    plt.rcParams.update(
        {'font.size': 11*1.6,
         'legend.markerscale':2.0,
         'legend.borderpad': 0.2,
         'legend.labelspacing': 0.1,
         'legend.handlelength': 1.0,
         'legend.handletextpad': 0.1,
         })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5), sharey=True)

    # Subplot 1
    ax1.scatter(x=mode_numbers, y=freqs_eff_medium, s=10, c='darkblue', 
                label=f"Eff. m. $n_\mathrm{{eff}} = {n_eff:.2f}$")
    ax1.scatter(x=mode_numbers, y=splev(mode_numbers,spline_eff_medium), s=1, 
                c='royalblue', 
                label=f"Eff. m. fit $n_\mathrm{{eff}} = {n_eff:.2f}$")
    ax1.scatter(x=mode_numbers, y=freqs_mpb, s=10, c='brown', label="MPB")
    ax1.scatter(x=mode_numbers, y=splev(mode_numbers,spline_mpb), s=1, c='red', 
                label="MPB fit")

    ax1.set_xlabel("Mode number $n_\\mathrm{M}$")
    ax1.set_ylabel("Frequency $\\omega d / (2 \\pi c)$")
    ax1.set_yticks([0,0.1,0.2,0.3,0.4,0.5,0.6])
    ax1.legend()

    # Subplot 2
    A=np.mean(freqs_mpb[-10:])/np.max(mode_numbers)**(1/3)
    print(A)
    B=1/A**3
    integral_1=integrate.trapezoid(y=1/(splev(mode_numbers,spline_mpb,der=1)),
                                   x=freqs_mpb)
    print("integral_1",integral_1)

    A2=np.mean(freqs_eff_medium[-10:])/np.max(mode_numbers)**(1/3)
    print(A2)
    B2=1/A2**3
    integral_2=integrate.trapezoid(
        y=1/(splev(mode_numbers,spline_eff_medium,der=1)),x=freqs_eff_medium)
    print("integral_2",integral_2)

    effective_medium_ratio = np.round(A2/A*n_eff, decimals=2)

    # Inverse function rule: [f^(-1)]'(y)=1 / (f'(f^(-1)(y)))
    ax2.scatter(x=1/(splev(mode_numbers,spline_eff_medium,der=1)) / integral_2, 
                y=freqs_eff_medium, s=10, c='royalblue', 
                label=f"Eff. m. fit $n_\mathrm{{eff}} = {n_eff:.2f}$")

    ax2.scatter(x=3*B2*freqs_eff_medium**2 / integral_2, y=freqs_eff_medium, 
                s=1, c='cornflowerblue', 
                label=f"Eff. m. th. $n_\mathrm{{eff}} = {n_eff:.2f}$")
    ax2.scatter(x=3*B*freqs_mpb**2 / integral_1, y=freqs_mpb, s=1, c='orange', 
        label=f"Eff. m. th. $n_\mathrm{{eff}} = {effective_medium_ratio}$")
    ax2.scatter(x=1/(splev(mode_numbers,spline_mpb,der=1))  / integral_1, 
                y=freqs_mpb, s=10, c='red', label="MPB fit")
    
    ax2.set_xlabel("PDOS/a.u.")
    ax2.set_xticks([0,2,4,6,8,10])
    ax2.legend()

    plt.tight_layout()
    if save_plot:
        plt.savefig(save_path + save_filename + "_three_points_inside_ibz.pdf")
    else:
        plt.show()

    return


def plot_all_mode_properties(
        mpb_data_path,
        plot_path,
        filename,
        freqs_filename,
        supercell_edge_length
        ):
    """ Plot all mode properties from the HDF5 file. """

    freq_array = np.loadtxt(mpb_data_path + freqs_filename+".txt")[:, 3:]
    freq_array/=supercell_edge_length

    nr_k_points = freq_array.shape[0]

    # load all mode properties from the HDF5 file into a single dictionary and
    # print all its keys
    mode_properties = {}
    with h5py.File(mpb_data_path+filename+"_properties.h5", "r") as f:
        for key in f.keys():
            mode_properties[key] = f[key][:]

    print("Keys in mode_properties:", list(mode_properties.keys()))

    total_path = plot_path + "group_velocity_manual/"
    # create the directory if it does not exist
    os.makedirs(total_path, exist_ok=True)
    plt.figure(figsize=(6,4))
    for k_point_nr in range(nr_k_points):
        group_velocity_manual_abs = np.linalg.norm(mode_properties["group_velocities_manual"][k_point_nr, :, :], axis=1)
        plt.scatter(freq_array[k_point_nr, :-2], group_velocity_manual_abs[:-2], s=2)
    plt.xlabel('Frequency $\\omega d / (2 \\pi c)$')
    plt.ylabel("Group velocity / a.u.")
    plt.ylim(0.0, 1.0)
    plt.grid()
    plt.tight_layout()
    plt.savefig(total_path+filename+"_group_velocity_manual_vs_freq.pdf")
    plt.close()

    total_path = plot_path + "group_velocity/"
    # create the directory if it does not exist
    os.makedirs(total_path, exist_ok=True)
    plt.figure(figsize=(6,4))
    for k_point_nr in range(nr_k_points):
        group_velocity_abs = np.linalg.norm(mode_properties["group_velocities"][k_point_nr, :, :], axis=1)
        plt.scatter(freq_array[k_point_nr, :-2], group_velocity_abs[:-2], s=2)
    plt.xlabel('Frequency $\\omega d / (2 \\pi c)$')
    plt.ylabel("Group velocity / a.u.")
    plt.ylim(0.0, 1.0)
    plt.grid()
    plt.tight_layout()
    plt.savefig(total_path+filename+"_group_velocity_vs_freq.pdf")
    plt.close()

    total_path = plot_path + "concentration_factor/"
    # create the directory if it does not exist
    os.makedirs(total_path, exist_ok=True)
    plt.figure(figsize=(6,4))
    for k_point_nr in range(nr_k_points):
        plt.scatter(freq_array[k_point_nr, :-2], mode_properties["concentration_factors"][k_point_nr, :-2], s=2)
    plt.xlabel('Frequency $\\omega d / (2 \\pi c)$')
    plt.ylabel("Concentration factor")
    plt.ylim(0.0, 1.0)
    plt.grid()
    plt.tight_layout()
    plt.savefig(total_path+filename+"_conc_factor_vs_freq.pdf")
    plt.close()

    total_path = plot_path + "ipr/"
    # create the directory if it does not exist
    os.makedirs(total_path, exist_ok=True)
    plt.figure(figsize=(6,4))
    for k_point_nr in range(nr_k_points):
        plt.scatter(freq_array[k_point_nr, :-2], mode_properties["iprs"][k_point_nr, :-2], s=2)
    plt.xlabel('Frequency $\\omega d / (2 \\pi c)$')
    plt.ylabel("IPR")
    plt.ylim(0.0, 2.5)
    plt.grid()
    plt.tight_layout()
    plt.savefig(total_path+filename+"_ipr_vs_freq.pdf")
    plt.close()

    total_path = plot_path + "optical_chirality_mean/"
    # create the directory if it does not exist
    os.makedirs(total_path, exist_ok=True)
    plt.figure(figsize=(6,4))
    for k_point_nr in range(nr_k_points):
        plt.scatter(freq_array[k_point_nr, :-2], mode_properties["optical_chirality_means"][k_point_nr, :-2], s=2)
    plt.xlabel('Frequency $\\omega d / (2 \\pi c)$')
    plt.ylabel("$\overline{C}/C_\mathrm{CPL}$")
    plt.ylim(-1.1, 1.1)
    plt.grid()
    plt.tight_layout()
    plt.savefig(total_path+filename+"_mean_optical_chirality_vs_freq.pdf")
    plt.close()

    total_path = plot_path + "optical_chirality_std/"
    # create the directory if it does not exist
    os.makedirs(total_path, exist_ok=True)
    plt.figure(figsize=(6,4))
    for k_point_nr in range(nr_k_points):
        plt.scatter(freq_array[k_point_nr, :-2], mode_properties["optical_chirality_stds"][k_point_nr, :-2], s=2)
    plt.xlabel('Frequency $\\omega d / (2 \\pi c)$')
    plt.ylabel("$\sigma_C/C_\mathrm{CPL}$")
    plt.ylim(0.0, 2.0)
    plt.grid()
    plt.tight_layout()
    plt.savefig(total_path+filename+"_std_optical_chirality_vs_freq.pdf")
    plt.close()

    total_path = plot_path + "optical_chirality_concentration_factor/"
    # create the directory if it does not exist
    os.makedirs(total_path, exist_ok=True)
    plt.figure(figsize=(6,4))
    for k_point_nr in range(nr_k_points):
        plt.scatter(freq_array[k_point_nr, :-2], mode_properties["optical_chirality_concentration_factors"][k_point_nr, :-2], s=2)
    plt.xlabel('Frequency $\\omega d / (2 \\pi c)$')
    plt.ylabel("$C$ concentration factor")
    plt.ylim(0.0, 1.0)
    plt.grid()
    plt.tight_layout()
    plt.savefig(total_path+filename+"_conc_factor_optical_chirality_vs_freq.pdf")
    plt.close()

    total_path = plot_path + "ipr_optical_chirality/"
    # create the directory if it does not exist
    os.makedirs(total_path, exist_ok=True)
    plt.figure(figsize=(6,4))
    for k_point_nr in range(nr_k_points):
        plt.scatter(freq_array[k_point_nr, :-2], mode_properties["optical_chirality_iprs"][k_point_nr, :-2], s=2)
    plt.xlabel('Frequency $\\omega d / (2 \\pi c)$')
    plt.ylabel("$C$ IPR")
    plt.ylim(0.0, 2.5)
    plt.grid()
    plt.tight_layout()
    plt.savefig(total_path+filename+"_ipr_optical_chirality_vs_freq.pdf")
    plt.close()

    total_path = plot_path + "E_sq_E_sq_corr_length/"
    # create the directory if it does not exist
    os.makedirs(total_path, exist_ok=True)
    plt.figure(figsize=(6,4))
    for k_point_nr in range(nr_k_points):
        plt.scatter(freq_array[k_point_nr, :-2], mode_properties["E_sq_E_sq_corr_length"][k_point_nr, :-2]*supercell_edge_length, s=2)
    plt.xlabel('Frequency $\\omega d / (2 \\pi c)$')
    plt.ylabel("$\\xi_{|E|^2} / d$")
    plt.ylim(0.0, 2.0)
    plt.grid()
    plt.tight_layout()
    plt.savefig(total_path+filename+"_E_sq_E_sq_corr_length_vs_freq.pdf")
    plt.close()

    total_path = plot_path + "opt_chir_opt_chir_corr_length/"
    # create the directory if it does not exist
    os.makedirs(total_path, exist_ok=True)
    plt.figure(figsize=(6,4))
    for k_point_nr in range(nr_k_points):
        plt.scatter(freq_array[k_point_nr, :-2], mode_properties["opt_chir_opt_chir_corr_length"][k_point_nr, :-2]*supercell_edge_length, s=2)
    plt.xlabel('Frequency $\\omega d / (2 \\pi c)$')
    plt.ylabel("$\\xi_{|C|} / d$")
    plt.ylim(0.0, 2.0)
    plt.grid()
    plt.tight_layout()
    plt.savefig(total_path+filename+"_opt_chir_opt_chir_corr_length_vs_freq.pdf")
    plt.close()