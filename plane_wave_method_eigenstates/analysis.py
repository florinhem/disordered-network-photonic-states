# import modules
import numpy as np

from scipy.ndimage import map_coordinates
from numpy.fft import fftn, ifftn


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
