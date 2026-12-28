# import packages
import os
import matplotlib.pyplot as plt
import numpy as np
import h5py
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from pathlib import Path
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib import colors

import plotting_saving


# increase font size for all labels, ticks and color bars
plt.rcParams.update({"font.size": 12})
use_manual_color_limits = True


# first, create band diagrams for the photonic crystals where the bands are 
# colored by mode properties

property_settings = {
    "group_velocities":
        (r"Group velocity $v_\mathrm{g}/c$", (0.1, 0.8)),
    "group_velocities_manual":
        (r"Group velocity $v_\mathrm{g}/c$", (0.1, 0.8)),
    "concentration_factors":
        (r"$C_{u_\mathbf{E}}$", (0.2, 0.8)),
    "iprs":
        ("IPR", (1.0, 4.0)),
    "optical_chirality_means":
        (r"$\overline{\chi}/\chi_\mathrm{CPL}$", (-0.9, 0.9)),
    "optical_chirality_stds":
        (r"$\sigma_\chi/\chi_\mathrm{CPL}$", (0.2, 1.0)),
    "optical_chirality_concentration_factors":
        (r"$C_{|\chi|}$", (0.2, 0.8)),
    "optical_chirality_iprs":
        (r"$P^{-1}_{|\chi|}$", (1.0, 4.0)),
    "E_sq_E_sq_corr_length":
        (r"$\xi_{|E|^2}$", (0, 1.3)),
    "opt_chir_opt_chir_corr_length":
        (r"$\xi_{|\chi|}$", (0, 1.3)), #
}


calculations = [
    {
        "data_path": "data/eigenstates_plane_wave_method/crystals/ctn/",
        "plot_path": "plots/eigenstates_plane_wave_method/crystals/ctn/",
        "filename": "ctn_n_3.6_bond_radius_0.3_60_bands_64_resolution"
                    "_band_structure",
        "supercell_edge_length": 3.7033,
        "symmetry": "bcc",
        "ylim": 0.33,
    },
    {
        "data_path": "data/eigenstates_plane_wave_method/crystals/ctn/",
        "plot_path": "plots/eigenstates_plane_wave_method/crystals/ctn/",
        "filename": "ctn_n_1.5_bond_radius_0.41_60_bands_64_resolution"
                    "_band_structure",
        "supercell_edge_length": 3.7033,
        "symmetry": "bcc",
        "ylim": 0.5,
    },
    {
        "data_path": "data/eigenstates_plane_wave_method/crystals/dia/",
        "plot_path": "plots/eigenstates_plane_wave_method/crystals/dia/",
        "filename": "dia_n_3.6_bond_radius_0.26_60_bands_64_resolution"
                    "_band_structure",
        "supercell_edge_length": 2.3094,
        "symmetry": "fcc",
        "ylim": 0.6,
    },
    {
        "data_path": "data/eigenstates_plane_wave_method/crystals/dia/",
        "plot_path": "plots/eigenstates_plane_wave_method/crystals/dia/",
        "filename": "dia_n_1.5_bond_radius_0.35_60_bands_64_resolution"
                    "_band_structure",
        "supercell_edge_length": 2.3094,
        "symmetry": "fcc",
        "ylim": 1.0,
    },
    {
        "data_path": "data/eigenstates_plane_wave_method/crystals/srs/",
        "plot_path": "plots/eigenstates_plane_wave_method/crystals/srs/",
        "filename": "srs_n_3.6_bond_radius_0.4_60_bands_64_resolution"
                    "_band_structure",
        "supercell_edge_length": 2.8284,
        "symmetry": "bcc",
        "ylim": 0.4,
    },
    {
        "data_path": "data/eigenstates_plane_wave_method/crystals/srs/",
        "plot_path": "plots/eigenstates_plane_wave_method/crystals/srs/",
        "filename": "srs_n_1.5_bond_radius_0.54_60_bands_64_resolution"
                    "_band_structure",
        "supercell_edge_length": 2.8284,
        "symmetry": "bcc",
        "ylim": 0.7,
    },
]


def load_band_data(calculation):
    """Load frequencies and mode properties with shape (k point, band)."""

    txt_path = os.path.join(
        calculation["data_path"],
        calculation["filename"] + ".txt"
    )
    properties_path = txt_path.replace(
        ".txt",
        "_properties.h5"
    )

    if not os.path.isfile(txt_path):
        raise FileNotFoundError(f"MPB file not found: {txt_path}")
    if not os.path.isfile(properties_path):
        raise FileNotFoundError(
            f"Mode properties file not found: {properties_path}"
        )

    raw_data = np.loadtxt(txt_path)
    if raw_data.ndim != 2 or raw_data.shape[1] < 4:
        raise ValueError(f"Unexpected MPB data shape in {txt_path}.")

    frequencies = (
        raw_data[:, 3:]
        / calculation["supercell_edge_length"]
    )

    with h5py.File(properties_path, "r") as mode_file:
        mode_properties = {}

        for property_name in property_settings:
            if property_name not in mode_file:
                continue

            values = mode_file[property_name][:]

            if values.ndim == 3 and values.shape[-1] == 1:
                values = values[:, :, 0]
            elif values.ndim == 3:
                values = np.linalg.norm(values, axis=2)
            elif values.ndim != 2:
                print(
                    f"Skipping {property_name} in {properties_path}: "
                    f"unsupported shape {values.shape}."
                )
                continue

            values = values[:, :frequencies.shape[1]]
            if values.shape != frequencies.shape:
                raise ValueError(
                    f"{property_name} has shape {values.shape}, but "
                    f"frequencies have shape {frequencies.shape}."
                )

            if property_name in {
                    "E_sq_E_sq_corr_length",
                    "opt_chir_opt_chir_corr_length"}:
                values = values * calculation["supercell_edge_length"]

            mode_properties[property_name] = values

    return frequencies, mode_properties


def get_band_layout(symmetry, number_of_k_points):
    if symmetry == "fcc":
        labels = (
            plotting_saving.fcc_total_band_structure_symmetry_point_labels()
        )
    else:
        labels = (
            plotting_saving.bcc_total_band_structure_symmetry_point_labels()
        )

    last_points = plotting_saving.get_last_nr_interpolation_k_points(labels)
    split = number_of_k_points - (last_points + 2)
    return labels, last_points, split


def add_colored_band_segments(
        axis,
        frequencies,
        property_values,
        norm,
        color_map):
    """Draw all bands as segments colored by their mode-property values."""

    for band_number in range(frequencies.shape[1]):
        x_values = np.arange(frequencies.shape[0])
        y_values = frequencies[:, band_number]
        segments = np.stack(
            [
                np.column_stack((x_values[:-1], y_values[:-1])),
                np.column_stack((x_values[1:], y_values[1:])),
            ],
            axis=1
        )
        segment_values = (
            property_values[:-1, band_number]
            + property_values[1:, band_number]
        ) / 2
        collection = LineCollection(
            segments,
            cmap=color_map,
            norm=norm,
            linewidths=0.5,
            linestyles=(0, (2,7)) if band_number == 1 else "-"
        )
        collection.set_array(segment_values)
        axis.add_collection(collection)


def plot_colored_band_diagram(calculation, property_name):
    frequencies, mode_properties = load_band_data(calculation)
    if property_name not in mode_properties:
        print(
            f"Skipping {calculation['filename']} / {property_name}: "
            "property is not available."
        )
        return

    ylabel, manual_limits = property_settings[property_name]
    property_values = mode_properties[property_name]

    if use_manual_color_limits:
        value_limits = manual_limits
    else:
        finite_values = property_values[np.isfinite(property_values)]
        if finite_values.size == 0:
            print(
                f"Skipping {calculation['filename']} / {property_name}: "
                "property contains no finite values."
            )
            return
        if property_name == "optical_chirality_stds":
            maximum_absolute_value = np.max(np.abs(finite_values))
            value_limits = (
                -maximum_absolute_value,
                maximum_absolute_value
            )
        else:
            value_limits = (
                np.min(finite_values),
                np.max(finite_values)
            )
        if value_limits[0] == value_limits[1]:
            value_limits = (
                value_limits[0] - 0.5,
                value_limits[1] + 0.5
            )

    labels, last_points, split = get_band_layout(
        calculation["symmetry"],
        frequencies.shape[0]
    )
    if property_name == "optical_chirality_means":
        norm = colors.TwoSlopeNorm(
            vmin=value_limits[0],
            vcenter=0,
            vmax=value_limits[1]
        )
        color_map = colors.LinearSegmentedColormap.from_list(
            "blue_grey_red",
            ["#2166ac", "#bdbdbd", "#b2182b"]
        )
    else:
        norm = colors.Normalize(
            vmin=value_limits[0],
            vmax=value_limits[1],
            clip=True
        )
        color_map = plt.get_cmap("viridis")

    right_panel_ratio = last_points / (
        frequencies.shape[0] - (last_points + 1)
    )
    figure = plt.figure(figsize=(4.5, 2.8))
    grid = figure.add_gridspec(
        1,
        3,
        width_ratios=[1, right_panel_ratio, 0.06]
    )
    axis_left = figure.add_subplot(grid[0])
    axis_right = figure.add_subplot(grid[1], sharey=axis_left)
    colorbar_axis = figure.add_subplot(grid[2])

    add_colored_band_segments(
        axis_left,
        frequencies[:split],
        property_values[:split],
        norm,
        color_map
    )
    add_colored_band_segments(
        axis_right,
        frequencies[split:],
        property_values[split:],
        norm,
        color_map
    )

    axis_left.set_xlim(0, max(split - 1, 1))
    axis_right.set_xlim(0, max(frequencies.shape[0] - split - 1, 1))
    axis_left.set_ylim(0, calculation["ylim"])
    axis_right.set_ylim(0, calculation["ylim"])
    axis_left.set_ylabel(r"Frequency $\omega d/(2\pi c)$")
    axis_right.tick_params(labelleft=False)
    axis_left.set_xticks(
        range(min(len(labels), split)),
        labels=labels[:split]
    )
    axis_right.set_xticks(
        range(min(len(labels), frequencies.shape[0] - split)),
        labels=labels[split:]
    )
    axis_left.tick_params(axis="x", length=0)
    axis_right.tick_params(axis="x", length=0)

    scalar_mappable = ScalarMappable(norm=norm, cmap=color_map)
    scalar_mappable.set_array([])
    colorbar = figure.colorbar(
        scalar_mappable,
        cax=colorbar_axis
    )
    colorbar.set_label(ylabel)
    figure.tight_layout()

    output_path = os.path.join(
        calculation["plot_path"],
        calculation["filename"] + "_" + property_name + "_band_diagram.pdf"
    )
    os.makedirs(calculation["plot_path"], exist_ok=True)
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


for calculation in calculations:
    for property_name in property_settings:
        plot_colored_band_diagram(calculation, property_name)


# next, plot the PDOS for photonic crystals on top of the FDTD-simulated 
# reflectance spectra

# load matplotlib stylesheet
stylesheet_path = "plot_stylesheet.mplstyle"
plt.style.use(stylesheet_path)


ctn_mpb_data_path = (
    "data/eigenstates_plane_wave_method/crystals/ctn/"
)
ctn_run_filenames = [
    "ctn_224_vertices",
]
ctn_supercell_edge_length = 3.7033
ctn_bond_radius = [0.41, 0.3]

dia_mpb_data_path = (
    "data/eigenstates_plane_wave_method/crystals/dia/"
)
dia_run_filenames = [
    "dia_216_vertices",
]
dia_supercell_edge_length = 2.3094
dia_bond_radius = [0.35, 0.26]

srs_mpb_data_path = (
    "data/eigenstates_plane_wave_method/crystals/srs/"
)
srs_run_filenames = [
    "srs_216_vertices",
]
srs_supercell_edge_length = 2.8284
srs_bond_radius = [0.54, 0.4]


network_index = [1.5, 3.6]

network_configs = [
    {
        "network_name": "ctn",
        "run_filenames": ctn_run_filenames,
        "mpb_data_path": ctn_mpb_data_path,
        "plot_path": "plots/eigenstates_plane_wave_method/crystals/ctn/",
        "fdtd_path": "data/reflectances_fdtd/crystals/ctn/",
        "supercell_edge_length": ctn_supercell_edge_length,
        "bond_radii": ctn_bond_radius,
    },
    {
        "network_name": "dia",
        "run_filenames": dia_run_filenames,
        "mpb_data_path": dia_mpb_data_path,
        "plot_path": "plots/eigenstates_plane_wave_method/crystals/dia/",
        "fdtd_path": "data/reflectances_fdtd/crystals/dia/",
        "supercell_edge_length": dia_supercell_edge_length,
        "bond_radii": dia_bond_radius,
    },
    {
        "network_name": "srs",
        "run_filenames": srs_run_filenames,
        "mpb_data_path": srs_mpb_data_path,
        "plot_path": "plots/eigenstates_plane_wave_method/crystals/srs/",
        "fdtd_path": "data/reflectances_fdtd/crystals/srs/",
        "supercell_edge_length": srs_supercell_edge_length,
        "bond_radii": srs_bond_radius,
    },
]


nr_bins = 70
save_plot = True

for config in network_configs:
    for run_filename in config["run_filenames"]:
        run_path = Path(run_filename)
        network_filename = run_path.name

        load_path = (
            config["mpb_data_path"] + "/"
        )
        save_path = (
            config["plot_path"]
            
        )
        fdtd_path = (
            config["fdtd_path"]
            
        )
        os.makedirs(save_path, exist_ok=True)

        for refractive_index, bond_radius in zip(
                network_index,
                config["bond_radii"]):

            index_text = str(refractive_index)
            radius_text = str(bond_radius)
            load_filename = (
                f"{network_filename[:3]}_n_{index_text}"
                f"_bond_radius_{radius_text}_60_bands_64_resolution_band_structure"
            )

            mpb_filename = load_path + load_filename + ".txt"
            if not os.path.isfile(mpb_filename):
                print(
                    f"Skipping {load_filename}: "
                    f"MPB file not found at {mpb_filename}"
                )
                continue

            fdtd_filename = (
                f"{network_filename}_r_t_n_{index_text}"
                f"_br_{radius_text}_r_t_only.hdf5"
            )

            with h5py.File(
                    fdtd_path + fdtd_filename,
                    "r") as fdtd_dict:
                freqs = fdtd_dict["freqs"][:]
                reflection = fdtd_dict["reflection"][:]

            plot_pdos_function = (
                plotting_saving.plot_pdos_fcc_three_points_Gamma_to_X_with_reflectance
                if config["network_name"] == "dia"
                else plotting_saving.plot_pdos_bcc_three_points_Gamma_to_X_with_reflectance
            )
            plot_pdos_function(
                ms=None,
                load_filename=load_filename,
                save_filename=load_filename,
                save_plot=save_plot,
                load_path=load_path,
                save_path=save_path,
                nr_bins=nr_bins,
                supercell_edge_length=config["supercell_edge_length"],
                xlim=(0.1, 0.5),
                ylim=3.0,
                fdtd_freqs=freqs,
                fdtd_reflection=reflection
            )


# define the parameters of the disordered networks, which are used in all of the
# following sections

ctn_mpb_data_path = (
    "data/eigenstates_plane_wave_method/disordered/ctn/"
)
ctn_run_filenames = [
    "run_1/ctn_beta_0.0435_t_max_0.0238_t_gradient_0.0206",
]
ctn_plot_path = (
    "plots/eigenstates_plane_wave_method/disordered/ctn/"
)
ctn_supercell_edge_length = 3.7033 * 2
ctn_bond_radius = [0.41, 0.37, 0.35, 0.31, 0.3]

dia_mpb_data_path = (
    "data/eigenstates_plane_wave_method/disordered/dia/"
)
dia_run_filenames = [
    "run_1/dia_beta_0.0626_t_max_0.0267_t_gradient_0.0044",
]
dia_plot_path = (
    "plots/eigenstates_plane_wave_method/disordered/dia/"
)
dia_supercell_edge_length = 2.3094 * 3
dia_bond_radius = [0.35, 0.32, 0.3, 0.27, 0.26]

srs_mpb_data_path = (
    "data/eigenstates_plane_wave_method/disordered/srs/"
)
srs_run_filenames = [
    "run_3/srs_beta_0.0463_t_max_0.0146_t_gradient_0.0172",
]
srs_plot_path = (
    "plots/eigenstates_plane_wave_method/disordered/srs/"
)
srs_supercell_edge_length = 2.8284 * 3
srs_bond_radius = [0.54, 0.5, 0.47, 0.42, 0.4]


network_indices = [1.5, 2.0, 2.5, 3.0, 3.6]
network_configs = [
    {
        "run_filenames": ctn_run_filenames,
        "mpb_data_path": ctn_mpb_data_path,
        "plot_path": ctn_plot_path,
        "fdtd_path": "data/reflectances_fdtd/disordered/ctn/",
        "supercell_edge_length": ctn_supercell_edge_length,
        "bond_radii": ctn_bond_radius,
    },
    {
        "run_filenames": dia_run_filenames,
        "mpb_data_path": dia_mpb_data_path,
        "plot_path": dia_plot_path,
        "fdtd_path": "data/reflectances_fdtd/disordered/dia/",
        "supercell_edge_length": dia_supercell_edge_length,
        "bond_radii": dia_bond_radius,
    },
    {
        "run_filenames": srs_run_filenames,
        "mpb_data_path": srs_mpb_data_path,
        "plot_path": srs_plot_path,
        "fdtd_path": "data/reflectances_fdtd/disordered/srs/",
        "supercell_edge_length": srs_supercell_edge_length,
        "bond_radii": srs_bond_radius,
    },
]


# perform a converegence analysis for the mode frequencies of the disordered
# dia network as a function of discretization resolution

resolutions = np.arange(4, 13, 1)  # Resolutions from 4 to 12 inclusive

base_filename = (
    "dia_beta_0.0626_t_max_0.0267_t_gradient_0.0044_"
    "n_3.6_br_0.26_3_gamma_to_x"
)
resolution_data_path = (
    dia_mpb_data_path
    + "run_1/"
)
plot_path = Path(dia_plot_path) / "run_1"
plot_path.mkdir(parents=True, exist_ok=True)

frequency_by_resolution = {}
for resolution in resolutions:
    filename = f"{base_filename}_res_{resolution}.txt"
    filepath = Path(resolution_data_path) / filename
    if not filepath.is_file():
        raise FileNotFoundError(
            f"Resolution data file not found: {filepath}"
        )

    frequency_by_resolution[resolution] = (
        np.loadtxt(filepath)[:, 3:]
        / dia_supercell_edge_length
    )

reference_frequencies = frequency_by_resolution[12]
for resolution, frequencies in frequency_by_resolution.items():
    if frequencies.shape != reference_frequencies.shape:
        raise ValueError(
            f"Resolution {resolution} has {frequencies.size} frequencies, "
            f"but resolution 12 has {reference_frequencies.size}."
        )


colors = plt.get_cmap("viridis")(np.linspace(0, 1, len(resolutions)))
markers = ["o", "s", "v"]
sorted_frequency_data = {}
for resolution, frequencies in frequency_by_resolution.items():
    flattened_frequencies = frequencies.ravel()
    k_point_numbers = np.repeat(
        np.arange(frequencies.shape[0]),
        frequencies.shape[1],
    )
    sort_order = np.argsort(flattened_frequencies)
    sorted_frequency_data[resolution] = (
        flattened_frequencies[sort_order],
        k_point_numbers[sort_order],
    )

figure, axis = plt.subplots(figsize=(6, 4))
for color, resolution in zip(colors, resolutions):
    sorted_frequencies, sorted_k_point_numbers = (
        sorted_frequency_data[resolution]
    )
    for k_point_number, marker in enumerate(markers):
        point_indices = np.flatnonzero(
            sorted_k_point_numbers == k_point_number
        )
        axis.scatter(
            point_indices / 3,
            sorted_frequencies[point_indices],
            s=5,
            color=color,
            marker=marker,
        )
inset = inset_axes(
    axis,
    width="28%",
    height="40%",
    loc="lower right",
    bbox_to_anchor=(-0.03, 0.07, 1, 1),
    bbox_transform=axis.transAxes,
)
for color, resolution in zip(colors, resolutions):
    sorted_frequencies, sorted_k_point_numbers = (
        sorted_frequency_data[resolution]
    )
    for k_point_number, marker in enumerate(markers):
        point_indices = np.flatnonzero(
            sorted_k_point_numbers == k_point_number
        )
        inset.scatter(
            point_indices / 3,
            sorted_frequencies[point_indices],
            s=5,
            color=color,
            marker=marker,
            #alpha=0.5,
        )
inset.set_xlim(212, 220)
inset.set_ylim(0.22, 0.26)
inset.tick_params(labelsize=14)

axis.set_xlabel("Mode number $N$")
axis.set_ylabel(r"Frequency $\nu=\omega d/(2\pi c)$")
axis.set_xlim(0, 400)
axis.set_ylim(0, 0.45)
axis.grid(False)
figure.tight_layout()
figure.savefig(
    plot_path / "frequency_convergence_by_mode.pdf",
    dpi=300,
)
plt.close()

mean_frequency_deviation = [
    np.mean(np.abs(
        (
            frequency_by_resolution[resolution]
            - reference_frequencies
        ) / reference_frequencies
    ))
    for resolution in resolutions[:-1]
]

plt.figure(figsize=(6, 4))
for color, resolution, deviation in zip(
        colors[:-1],
        resolutions[:-1],
        mean_frequency_deviation):
    plt.scatter(
        resolution,
        deviation,
        s=50,
        color=color,
    )
plt.xlabel(r"Resolution $\rho_\mathrm{vx}$")
plt.ylabel(r"Freq. deviation $\left\langle \frac{|\nu - \nu_\mathrm{ref}|}{\nu_\mathrm{ref}} \right\rangle$")
plt.xlim(0, 12)
plt.yscale("log")
plt.ylim(0.0001, 0.02)
plt.tight_layout()
plt.savefig(
    plot_path / "mean_frequency_deviation_vs_resolution.pdf",
    dpi=300,
)
plt.close()


# plot the mode frequencies as a function of mode number for disordered
# networks, and compare to the cubic-root scaling expected for a 3D system

markers = ["o", "s", "^"]
colors = plt.get_cmap("viridis")(
    np.linspace(0, 1, len(network_indices))
)

for config in network_configs:
    run_path = Path(config["run_filenames"][0])
    load_path = (
        config["mpb_data_path"]
        + run_path.parent.name
        + "/"
    )
    network_filename = run_path.name
    save_path = Path(config["plot_path"]) / run_path.parent.name
    os.makedirs(save_path, exist_ok=True)

    figure, axis = plt.subplots(figsize=(6, 4))
    reference_frequencies = None

    for color, refractive_index, bond_radius in zip(
            colors,
            network_indices,
            config["bond_radii"]):
        load_filename = (
            f"{network_filename}_n_{refractive_index}"
            f"_br_{bond_radius}_3_gamma_to_x"
        )
        filepath = Path(load_path) / f"{load_filename}.txt"

        if not filepath.is_file():
            print(f"Skipping missing file: {filepath}")
            continue

        frequencies = (
            np.loadtxt(filepath)[:, 3:]
            / config["supercell_edge_length"]
        )

        flattened_frequencies = frequencies.ravel()
        k_point_numbers = np.repeat(
            np.arange(frequencies.shape[0]),
            frequencies.shape[1],
        )
        sort_order = np.argsort(flattened_frequencies)
        sorted_frequencies = flattened_frequencies[sort_order]
        sorted_k_point_numbers = k_point_numbers[sort_order]
        if refractive_index == 1.5:
            reference_frequencies = sorted_frequencies

        for k_point_number, marker in enumerate(markers):
            point_indices = np.flatnonzero(
                sorted_k_point_numbers == k_point_number
            )
            axis.scatter(
                point_indices/3,
                sorted_frequencies[point_indices],
                s=5,
                color=color,
                marker=marker,
            )

    if reference_frequencies is not None:
        mode_numbers = np.arange(reference_frequencies.size) / 3
        maximum_mode_number = mode_numbers[-1]
        maximum_frequency = reference_frequencies[-1]
        n0 = maximum_mode_number / maximum_frequency ** 3
        cubic_root_frequencies = np.cbrt(mode_numbers / n0)
        axis.plot(
            mode_numbers,
            cubic_root_frequencies,
            color="tab:orange",  #"#E69F00",
            ls="--",
            label=r"$\nu(N)=(N/N_0)^{1/3}$",
        )

    axis.set_xlabel("Mode number $N$")
    axis.set_ylabel(r"Frequency $\nu=\omega d/(2\pi c)$")
    axis.set_xlim(0, 400)
    axis.set_ylim(0, 0.45)
    axis.legend()
    axis.grid(True)
    figure.tight_layout()
    figure.savefig(
        save_path / f"{network_filename}_sorted_frequencies.pdf",
        dpi=300,
    )
    plt.close(figure)



# next, plot PDOS and FDTD reflectance for disordered networks

nr_bins = 40

for config in network_configs:
    for run_filename in config["run_filenames"]:
        run_path = Path(run_filename)
        run_name = run_path.parent.name
        network_filename = run_path.name

        load_path = (
            config["mpb_data_path"]
            + run_name
            + "/"
        )
        save_path = (
            config["plot_path"]
            + run_name
            + "/"
        )
        fdtd_path = (
            config["fdtd_path"]
            + run_name
            + "/"
        )
        os.makedirs(save_path, exist_ok=True)

        for refractive_index, bond_radius in zip(
                network_indices,
                config["bond_radii"]):

            index_text = str(refractive_index)
            radius_text = str(bond_radius)
            load_filename = (
                f"{network_filename}_n_{index_text}"
                f"_br_{radius_text}_3_gamma_to_x"
            )

            mpb_filename = load_path + load_filename + ".txt"
            if not os.path.isfile(mpb_filename):
                print(
                    f"Skipping {load_filename}: "
                    f"MPB file not found at {mpb_filename}"
                )
                continue

            fdtd_filename = (
                f"{network_filename}_r_t_n_{index_text}"
                f"_br_{radius_text}_r_t_only.hdf5"
            )

            with h5py.File(
                    fdtd_path + fdtd_filename,
                    "r") as fdtd_dict:
                freqs = fdtd_dict["freqs"][:]
                reflection = fdtd_dict["reflection"][:]

            plotting_saving.plot_pdos_cub_three_points_Gamma_to_X_with_reflectance(
                ms=None,
                load_filename=load_filename,
                save_filename=load_filename,
                save_plot=save_plot,
                load_path=load_path,
                save_path=save_path,
                nr_bins=nr_bins,
                supercell_edge_length=config["supercell_edge_length"],
                xlim=(0.1, 0.5),
                ylim=3.0,
                fdtd_freqs=freqs,
                fdtd_reflection=reflection
            )


# print the mode properties for the disordered networks as a function of
# frequency

property_settings = {

    "group_velocities":
        (r"Group velocity $v_\mathrm{g}/c$", (0, 1.0)),

    "group_velocities_manual":
        (r"Group velocity $v_\mathrm{g}/c$", (0, 1.0)),

    "concentration_factors":
        (r"$C_{u_\mathbf{E}}$", (0.3, 1.0)),

    "iprs":
        (r"$P^{-1}_{|E|^2}$", (0, 20.0)),

    "optical_chirality_means":
        (r"$\overline{\chi}/\chi_\mathrm{CPL}$",
         (-1.1, 2.6)),

    "optical_chirality_stds":
        (r"$\sigma_\chi/\chi_\mathrm{CPL}$",
         (0, 2.0)),

    "optical_chirality_concentration_factors":
        (r"$C_{|\chi|}$",
         (0, 0.5)),

    "optical_chirality_iprs":
        (r"$P^{-1}_{|\chi|}$",
         (0, 15.0)),

    "E_sq_E_sq_corr_length":
        (r"$\xi_{|E|^2}$",
         (0, 2.0)),

    "opt_chir_opt_chir_corr_length":
        (r"$\xi_{|\chi|}$",
         (0, 2.0)),
}


def load_mode_property_data(
        mpb_path,
        supercell_edge_length):
    """Load frequency and mode properties, preserving k-point dimensions."""

    frequency = (
        np.loadtxt(mpb_path)[:, 3:]
        / supercell_edge_length
    )

    properties_path = mpb_path.replace(
        ".txt",
        "_properties.h5"
    )

    with h5py.File(properties_path, "r") as mode_file:
        properties = {}

        for property_name in mode_file.keys():
            values = mode_file[property_name][:]

            if values.ndim < 2 or values.ndim > 3:
                print(
                    f"Skipping '{property_name}' in "
                    f"{properties_path}: expected a scalar or vector "
                    f"mode property, found shape {values.shape}."
                )
                continue

            if values.ndim == 3 and values.shape[-1] == 1:
                values = values[:, :, 0]
            elif values.ndim == 3:
                values = np.linalg.norm(values, axis=2)

            values = values[:, :-2]
            if values.shape != frequency[:, :-2].shape:
                raise ValueError(
                    f"Mode property '{property_name}' has shape "
                    f"{values.shape}, but frequency has shape "
                    f"{frequency[:, :-2].shape}."
                )

            if property_name in {
                    "E_sq_E_sq_corr_length",
                    "opt_chir_opt_chir_corr_length"}:
                values = values * supercell_edge_length

            properties[property_name] = values

    return frequency[:, :-2], properties


for config in network_configs:
    for run_filename in config["run_filenames"]:
        run_path = Path(run_filename)
        run_name = run_path.parent.name
        network_filename = run_path.name
        load_path = (
            config["mpb_data_path"]
            + run_name
            + "/"
        )
        save_path = (
            config["plot_path"]
            + run_name
            + "/"
        )
        os.makedirs(save_path, exist_ok=True)

        data_by_index = {}

        for refractive_index, bond_radius in zip(
                network_indices,
                config["bond_radii"]):
            index_text = str(refractive_index)
            radius_text = str(bond_radius)
            load_filename = (
                f"{network_filename}_n_{index_text}"
                f"_br_{radius_text}_3_gamma_to_x"
            )
            mpb_path = load_path + load_filename + ".txt"
            properties_path = mpb_path.replace(
                ".txt",
                "_properties.h5"
            )

            if not os.path.isfile(mpb_path):
                print(
                    f"Skipping {load_filename}: "
                    f"MPB file not found at {mpb_path}"
                )
                continue

            if not os.path.isfile(properties_path):
                print(
                    f"Skipping {load_filename}: mode properties file "
                    f"not found at {properties_path}"
                )
                continue

            frequencies, mode_properties = load_mode_property_data(
                mpb_path,
                config["supercell_edge_length"]
            )
            data_by_index[refractive_index] = (
                frequencies,
                mode_properties
            )

        property_names = sorted({
            property_name
            for _, mode_properties in data_by_index.values()
            for property_name in mode_properties
            if property_name in property_settings
        })

        for property_name in property_names:
            plt.figure(figsize=(6, 4))
            ylabel, ylim = property_settings[property_name]

            plot_indices = (
                reversed(network_indices)
                if property_name in {
                    "iprs",
                    "optical_chirality_iprs",
                    "optical_chirality_stds",
                }
                else network_indices
            )

            for refractive_index in plot_indices:
                if refractive_index not in data_by_index:
                    continue

                frequencies, mode_properties = data_by_index[refractive_index]
                if property_name not in mode_properties:
                    continue

                index_number = network_indices.index(refractive_index)
                color = colors[index_number]
                property_values = mode_properties[property_name]

                for k_point_number in range(frequencies.shape[0]):
                    plt.scatter(
                        frequencies[k_point_number],
                        property_values[k_point_number],
                        s=5,
                        color=color,
                        marker=["o", "s", "^"][k_point_number],
                        label=(
                            (
                                f"$n={refractive_index}$"
                                if k_point_number == 0
                                else "_nolegend_"
                            )
                            if property_name in {
                                "concentration_factors",
                                "optical_chirality_means",
                                "optical_chirality_iprs",
                            }
                            else (
                                f"n={refractive_index}, "
                                f"k-point {k_point_number + 1}"
                            )
                        )
                    )

            if property_name in {
                    "concentration_factors",
                    "optical_chirality_means",
                    "optical_chirality_iprs",
                }:
                plt.legend(loc="upper right", markerscale=3)

            plt.xlabel(
                r"Frequency $\nu = \omega d / (2 \pi c)$"
            )
            plt.xlim(0.1, 0.5)
            plt.ylabel(ylabel)
            plt.ylim(ylim)
            plt.grid()
            plt.tight_layout()
            plt.savefig(
                os.path.join(
                    save_path,
                    f"{network_filename}_{property_name}.pdf"
                ),
                dpi=300
            )
            plt.close()


# plot the concentration factors for the disordered networks at n=1.5, and 
# compare to the FDTD reflectance

refractive_index = 1.5
concentration_color = plt.get_cmap("viridis")(0)

for config in network_configs:
    for run_filename in config["run_filenames"]:
        run_path = Path(run_filename)
        run_name = run_path.parent.name
        network_filename = run_path.name

        data_path = os.path.join(
            config["mpb_data_path"],
            run_name,
        )
        fdtd_path = os.path.join(
            config["fdtd_path"],
            run_name,
        )
        save_path = os.path.join(
            config["plot_path"],
            run_name,
        )

        index_text = str(refractive_index)
        radius_text = str(
            config["bond_radii"][network_indices.index(refractive_index)]
        )
        load_filename = (
            f"{network_filename}_n_{index_text}"
            f"_br_{radius_text}_3_gamma_to_x"
        )
        mpb_filename = os.path.join(data_path, load_filename + ".txt")
        properties_filename = os.path.join(
            data_path,
            load_filename + "_properties.h5",
        )
        fdtd_filename = os.path.join(
            fdtd_path,
            f"{network_filename}_r_t_n_{index_text}"
            f"_br_{radius_text}_r_t_only.hdf5",
        )

        for filename in (
                mpb_filename,
                properties_filename,
                fdtd_filename):
            if not os.path.isfile(filename):
                raise FileNotFoundError(
                    f"Required input file not found: {filename}"
                )

        frequencies = (
            np.loadtxt(mpb_filename)[:, 3:]
            / config["supercell_edge_length"]
        )[:, :-2]
        with h5py.File(properties_filename, "r") as mode_file:
            concentration_factors = mode_file["concentration_factors"][:]

        if concentration_factors.ndim == 3:
            if concentration_factors.shape[-1] == 1:
                concentration_factors = concentration_factors[:, :, 0]
            else:
                concentration_factors = np.linalg.norm(
                    concentration_factors,
                    axis=2,
                )
        concentration_factors = concentration_factors[:, :-2]

        if concentration_factors.shape != frequencies.shape:
            raise ValueError(
                f"Concentration-factor shape {concentration_factors.shape} "
                f"does not match frequency shape {frequencies.shape} for "
                f"{load_filename}."
            )

        with h5py.File(fdtd_filename, "r") as fdtd_file:
            reflectance_frequencies = fdtd_file["freqs"][:]
            reflectance = fdtd_file["reflection"][:]

        if reflectance_frequencies.shape != reflectance.shape:
            raise ValueError(
                f"FDTD frequency and reflectance shapes do not match in "
                f"{fdtd_filename}."
            )

        fig, ax_concentration = plt.subplots(figsize=(6, 4))
        for k_point_number in range(frequencies.shape[0]):
            ax_concentration.scatter(
                frequencies[k_point_number],
                concentration_factors[k_point_number],
                s=5,
                color=concentration_color,
                marker=["o", "s", "^"][k_point_number],
            )

        ax_concentration.set_xlabel(
            r"Frequency $\nu = \omega d / (2 \pi c)$"
        )
        ax_concentration.set_ylabel(
            r"$C_{u_\mathbf{E}}$",
            color=concentration_color,
        )
        ax_concentration.tick_params(
            axis="y",
            labelcolor=concentration_color,
        )
        ax_concentration.set_xlim(0.1, 0.5)
        ax_concentration.set_ylim(0.4, 0.6)
        ax_concentration.grid()

        ax_reflectance = ax_concentration.twinx()
        ax_reflectance.plot(
            reflectance_frequencies,
            reflectance,
            color="tab:green",
        )
        ax_reflectance.set_ylabel(
            "Reflectance",
            color="tab:green",
        )
        ax_reflectance.spines["right"].set_color("tab:green")
        ax_reflectance.tick_params(
            axis="y",
            labelcolor="tab:green",
        )
        ax_reflectance.set_ylim(0, 0.4)

        fig.tight_layout()
        os.makedirs(save_path, exist_ok=True)
        fig.savefig(
            os.path.join(
                save_path,
                f"{network_filename}_n_{index_text}_"
                "concentration_factor_reflectance.pdf",
            ),
            dpi=300,
        )
        plt.close(fig)


# plot the correlation lengths of the electric field intensity and the optical
# chirality for different networks

network_index = 1.5
property_name = "E_sq_E_sq_corr_length"

network_configs = [
    {
        "network_name": r"Diamond, $R=0.35$",
        "run_filename":
            "run_1/dia_beta_0.0626_t_max_0.0267_t_gradient_0.0044",
        "mpb_data_path":
            "data/eigenstates_plane_wave_method/disordered/dia/",
        "bond_radius": 0.35,
        "supercell_edge_length": 2.3094 * 3,
        "color": "tab:red",
        "ring_radius_mean": 0.677872340425531,
    },
    {
        "network_name": "$\\mathbf{ctn}$, $R=0.41$",
        "run_filename":
            "run_1/ctn_beta_0.0435_t_max_0.0238_t_gradient_0.0206",
        "mpb_data_path":
            "data/eigenstates_plane_wave_method/disordered/ctn/",
        "bond_radius": 0.41,
        "supercell_edge_length": 3.7033 * 2,
        "color": "tab:blue",
        "ring_radius_mean": 0.790776699029126,
    },
    {
        "network_name": r"Gyroid, $R=0.54$",
        "run_filename":
            "run_3/srs_beta_0.0463_t_max_0.0146_t_gradient_0.0172",
        "mpb_data_path":
            "data/eigenstates_plane_wave_method/disordered/srs/",
        "bond_radius": 0.54,
        "supercell_edge_length": 2.8284 * 3,
        "color": "orange",
        "ring_radius_mean": 1.01538461538461,
    },
]

plot_path = Path(
    "plots/eigenstates_plane_wave_method/disordered/"
)
os.makedirs(plot_path, exist_ok=True)

plt.figure(figsize=(6, 4))

for config in network_configs:
    run_path = Path(config["run_filename"])
    load_path = (
        config["mpb_data_path"]
        + run_path.parent.name
        + "/"
    )
    network_filename = run_path.name
    load_filename = (
        f"{network_filename}_n_{network_index}"
        f"_br_{config['bond_radius']}_3_gamma_to_x"
    )
    mpb_path = load_path + load_filename + ".txt"
    properties_path = mpb_path.replace(
        ".txt",
        "_properties.h5"
    )

    if not os.path.isfile(mpb_path):
        print(
            f"Skipping {load_filename}: "
            f"MPB file not found at {mpb_path}"
        )
        continue

    if not os.path.isfile(properties_path):
        print(
            f"Skipping {load_filename}: mode properties file "
            f"not found at {properties_path}"
        )
        continue

    frequencies = (
        np.loadtxt(mpb_path)[:, 3:]
        / config["supercell_edge_length"]
        * config["ring_radius_mean"]
    )

    with h5py.File(properties_path, "r") as mode_file:
        if property_name not in mode_file:
            print(
                f"Skipping {load_filename}: property "
                f"'{property_name}' not found in {properties_path}"
            )
            continue
        correlation_lengths = mode_file[property_name][:]

    correlation_lengths = (
        correlation_lengths[:, :-2]
        * config["supercell_edge_length"]
        / config["ring_radius_mean"]
    )
    frequencies = frequencies[:, :-2]

    for k_point_number in range(frequencies.shape[0]):
        plt.scatter(
            frequencies[k_point_number],
            correlation_lengths[k_point_number],
            s=5,
            alpha=0.4,
            color=config["color"],
            marker=["o", "s", "^"][k_point_number],
            label=config["network_name"] if k_point_number == 0 else None,
        )

plt.xlabel(r"Frequency $\nu \, \overline{r}_s=\omega d \, \overline{r}_s / (2 \pi c)$")
plt.ylabel(r"$\xi_{|E|^2}/\,\overline{r}_s$")
plt.xlim(0, 0.5)
plt.ylim(0, 4.0)
plt.grid()
legend = plt.legend(markerscale=4.0)
for legend_text in legend.get_texts():
    if legend_text.get_text() == "ctn":
        legend_text.set_fontweight("bold")
plt.tight_layout()
plt.savefig(
    plot_path / "E_sq_E_sq_corr_length_n_1.5_comparison.pdf",
    dpi=300,
)
plt.close()


network_index = 3.6
property_name = "opt_chir_opt_chir_corr_length"

network_configs = [
    {
        "network_name": r"Diamond, $R=0.26$",
        "run_filename":
            "run_1/dia_beta_0.0626_t_max_0.0267_t_gradient_0.0044",
        "mpb_data_path":
            "data/eigenstates_plane_wave_method/disordered/dia/",
        "bond_radius": 0.26,
        "supercell_edge_length": 2.3094 * 3,
        "color": "tab:red",
        "ring_radius_mean": 0.677872340425531,
    },
    {
        "network_name": "$\\mathbf{ctn}$, $R=0.3$",
        "run_filename":
            "run_1/ctn_beta_0.0435_t_max_0.0238_t_gradient_0.0206",
        "mpb_data_path":
            "data/eigenstates_plane_wave_method/disordered/ctn/",
        "bond_radius": 0.3,
        "supercell_edge_length": 3.7033 * 2,
        "color": "tab:blue",
        "ring_radius_mean": 0.790776699029126,
    },
    {
        "network_name": r"Gyroid, $R=0.4$",
        "run_filename":
            "run_3/srs_beta_0.0463_t_max_0.0146_t_gradient_0.0172",
        "mpb_data_path":
            "data/eigenstates_plane_wave_method/disordered/srs/",
        "bond_radius": 0.4,
        "supercell_edge_length": 2.8284 * 3,
        "color": "orange",
        "ring_radius_mean": 1.01538461538461,
    },
]

plt.figure(figsize=(6, 4))

for config in network_configs:
    run_path = Path(config["run_filename"])
    load_path = (
        config["mpb_data_path"]
        + run_path.parent.name
        + "/"
    )
    network_filename = run_path.name
    load_filename = (
        f"{network_filename}_n_{network_index}"
        f"_br_{config['bond_radius']}_3_gamma_to_x"
    )
    mpb_path = load_path + load_filename + ".txt"
    properties_path = mpb_path.replace(
        ".txt",
        "_properties.h5"
    )

    if not os.path.isfile(mpb_path):
        print(
            f"Skipping {load_filename}: "
            f"MPB file not found at {mpb_path}"
        )
        continue

    if not os.path.isfile(properties_path):
        print(
            f"Skipping {load_filename}: mode properties file "
            f"not found at {properties_path}"
        )
        continue

    frequencies = (
        np.loadtxt(mpb_path)[:, 3:]
        / config["supercell_edge_length"]
        * config["ring_radius_mean"]
    )

    with h5py.File(properties_path, "r") as mode_file:
        if property_name not in mode_file:
            print(
                f"Skipping {load_filename}: property "
                f"'{property_name}' not found in {properties_path}"
            )
            continue
        correlation_lengths = mode_file[property_name][:]

    correlation_lengths = (
        correlation_lengths[:, :-2]
        * config["supercell_edge_length"]
        / config["ring_radius_mean"]
    )
    frequencies = frequencies[:, :-2]

    for k_point_number in range(frequencies.shape[0]):
        plt.scatter(
            frequencies[k_point_number],
            correlation_lengths[k_point_number],
            s=5,
            alpha=0.4,
            color=config["color"],
            marker=["o", "s", "^"][k_point_number],
            label=config["network_name"] if k_point_number == 0 else None,
        )

plt.xlabel(r"Frequency $\nu\, \overline{r}_s=\omega d \, \overline{r}_s / (2 \pi c)$")
plt.ylabel(r"$\xi_{|C|}/\,\overline{r}_s$")
plt.xlim(0, 0.4)
plt.ylim(0, 3.0)
plt.grid()
legend = plt.legend(markerscale=4.0)
for legend_text in legend.get_texts():
    if legend_text.get_text() == "ctn":
        legend_text.set_fontweight("bold")
plt.tight_layout()
plt.savefig(
    plot_path / "opt_chir_opt_chir_corr_length_n_3.6_comparison.pdf",
    dpi=300,
)
plt.close()