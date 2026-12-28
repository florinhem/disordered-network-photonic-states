import meep as mp

# import my modules
import geometries


def fcc_k_points_total_band_structure():
    """ Get k points for total band structure of a lattice with fcc symmetry 
    like fcc or diamond """
    # set k points
    k_points = [mp.Vector3(),  # Gamma,
                mp.Vector3(1 / 2, 1 / 2, 0),  # X
                mp.Vector3(3 / 4, 2 / 4, 1 / 4),  # W
                mp.Vector3(3 / 4, 3 / 8, 3 / 8),  # K
                mp.Vector3(),  # Gamma
                mp.Vector3(1 / 2, 1 / 2, 1 / 2),  # L
                mp.Vector3(5 / 8, 5 / 8, 2 / 8),  # U
                mp.Vector3(3 / 4, 2 / 4, 1 / 4),  # W
                mp.Vector3(1 / 2, 1 / 2, 1 / 2),  # L
                mp.Vector3(3 / 4, 3 / 8, 3 / 8),  # K
                mp.Vector3(5 / 8, 5 / 8, 2 / 8),  # U
                mp.Vector3(1 / 2, 1 / 2, 0),  # X
                ]

    # set intervals between adjacent k_points for interpolation
    interpolation_k_points_list = [19, 9, 6, 20, 16, 11, 6, 13, 11, 0, 6]

    # save first k point
    total_k_points = [k_points[0]]

    for i in range(len(interpolation_k_points_list)):
        # interpolate k points
        interpolated_k_points = mp.interpolate(
            interpolation_k_points_list[i], k_points[i:i + 2])

        # extend total_k_points
        total_k_points.extend(interpolated_k_points[1:])

    return total_k_points


def bcc_k_points_total_band_structure(
        geometry_lattice=geometries.bcc_geometry_lattice()):
    """ Get k points for total band structure of a lattice with bcc symmetry.
    """
    # set k points
    k_points = [mp.Vector3(),  # Gamma,
                mp.cartesian_to_reciprocal(mp.Vector3(0, 0, 1), 
                                           geometry_lattice),  # H
                mp.cartesian_to_reciprocal(mp.Vector3(1 / 2, 1 / 2, 1 / 2), 
                                           geometry_lattice),  # N
                mp.Vector3(),  # Gamma
                mp.cartesian_to_reciprocal(mp.Vector3(1 / 2, 1 / 2, 0), 
                                           geometry_lattice),  # P
                mp.cartesian_to_reciprocal(mp.Vector3(0, 0, 1), 
                                           geometry_lattice),  # H
                mp.cartesian_to_reciprocal(mp.Vector3(1 / 2, 1 / 2, 0), 
                                           geometry_lattice),  # P
                mp.cartesian_to_reciprocal(mp.Vector3(1 / 2, 1 / 2, 1 / 2), 
                                           geometry_lattice),  # N
                ]

    # set intervals between adjacent k_points for interpolation
    interpolation_k_points_list = [19, 13, 13, 16, 16, 0, 9]

    # save first k point
    total_k_points = [k_points[0]]

    for i in range(len(interpolation_k_points_list)):
        # interpolate k points
        interpolated_k_points = mp.interpolate(
            interpolation_k_points_list[i], k_points[i:i + 2])

        # extend total_k_points
        total_k_points.extend(interpolated_k_points[1:])

    return total_k_points


def cub_three_points_Gamma_to_X():
    """ Get three points inside along the path Gamma-X in z direciton for which
    the density of states follows very nicely a cubic root behavior in the case
    of ahomogeneous material. """
    # set k points
    k_points =[
        mp.Vector3(0.,   0.,   0.195),        
        mp.Vector3(0.,   0.,   0.28),
        mp.Vector3(0.,   0.,   0.41)
    ]

    return k_points