import meep as mp
import numpy as np
from scipy.spatial import Delaunay, Voronoi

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


def fcc_k_points_total_band_structure_high_res():
    """ Get a very high resolution of k points for total band structure of 
    a lattice with fcc symmetry. """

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
    interpolation_k_points_list = [79, 39, 27, 83, 67, 47, 27, 55, 47, 0, 27]

    # save first k point
    total_k_points = [k_points[0]]

    for i in range(len(interpolation_k_points_list)):
        # interpolate k points
        interpolated_k_points = mp.interpolate(
            interpolation_k_points_list[i], k_points[i:i + 2])

        # extend total_k_points
        total_k_points.extend(interpolated_k_points[1:])

    return total_k_points


def fcc_k_points_symmetry_points():
    """ Get k points for symmetry points of a lattice with fcc symmetry. """

    # set k points
    k_points = [mp.Vector3(),  # Gamma,
                mp.Vector3(1 / 2, 1 / 2, 0),  # X
                mp.Vector3(3 / 4, 2 / 4, 1 / 4),  # W
                mp.Vector3(3 / 4, 3 / 8, 3 / 8),  # K
                mp.Vector3(1 / 2, 1 / 2, 1 / 2),  # L
                mp.Vector3(5 / 8, 5 / 8, 2 / 8),  # U
                ]

    return k_points


def fcc_k_points_gamma_to_symmetry_points(nr_k_points=200):
    """ Get k points for the path from Gamma to symmetry points of a lattice 
    with fcc symmetry. """
    # set k points
    k_points = [mp.Vector3(),  # Gamma,
                mp.Vector3(1 / 2, 1 / 2, 0),  # X
                mp.Vector3(),  # Gamma,
                mp.Vector3(1 / 2, 1 / 2, 1 / 2),  # L
                mp.Vector3(),  # Gamma,
                mp.Vector3(1, 1/2, 1/2),  
                # K plus a bit to go halfway to the next gamma point
                ]
    
    # get the distances between the k points in units of 2pi/a that should be
    # used for the interpolation
    distances = [1, 0, np.sqrt(3)/2, 0, np.sqrt(2)]

    # get the distance in k space per interpolation step by dividing the total
    # distance by the number of interpolation steps
    total_distance = sum(distances)
    distance_per_step = total_distance / nr_k_points

    # set the number of interpolation steps between the k points
    interpolation_steps = [max([0, int(d / distance_per_step)-1]) 
                           for d in distances]

    # save first k point
    total_k_points = [k_points[0]]

    for i in range(len(interpolation_steps)):
        # interpolate k points
        interpolated_k_points = mp.interpolate(
            interpolation_steps[i], k_points[i:i + 2])

        # extend total_k_points
        total_k_points.extend(interpolated_k_points[1:])


    return total_k_points


def fcc_random_k_points_inside_ibz(nr_k_points=200):
    """ Get the given number of random k points inside the irreducible
    Brillouin zone of a lattice with fcc symmetry. """

    def random_point_in_box(bounds):
        """Generate a random point within a bounding box."""
        return np.random.uniform(bounds[:, 0], bounds[:, 1])
    
    def is_inside_ibz(point):
        """Check if a point is inside the IBZ using Delaunay."""
        return delaunay.find_simplex(point) >= 0

    # set k points
    k_points = [mp.Vector3(),  # Gamma,
                mp.Vector3(1 / 2, 1 / 2, 0),  # X
                mp.Vector3(3 / 4, 2 / 4, 1 / 4),  # W
                mp.Vector3(3 / 4, 3 / 8, 3 / 8),  # K
                mp.Vector3(1 / 2, 1 / 2, 1 / 2),  # L
                mp.Vector3(5 / 8, 5 / 8, 2 / 8),  # U
                ]
    
    vertices_array = np.array([v for v in k_points])
    
    # Compute delauney triangulation of the IBZ shape for point-in-polyhedron 
    # test
    delaunay = Delaunay(vertices_array)

    # Find bounding box for efficiency
    min_bounds, max_bounds = np.min(vertices_array, axis=0), np.max(vertices_array, axis=0)
    bounds = np.column_stack((min_bounds, max_bounds))

    # Generate points inside the IBZ
    points = [np.array(k) for k in k_points]
    while len(points) < nr_k_points:
        candidate = random_point_in_box(bounds)
        if is_inside_ibz(candidate):
            points.append(candidate)

    k_points = [mp.Vector3(*point) for point in points]

    return k_points


def fcc_uniform_k_points_inside_ibz(grid_density=10):
    """Generate a uniform grid inside the bounding cuboid of the IBZ for fcc.
    """
    
    def is_inside_ibz(point):
        """Check if a point is inside the IBZ using Delaunay."""
        return delaunay.find_simplex(point) >= 0

    # set k points
    k_points = [mp.Vector3(),  # Gamma,
                mp.Vector3(1 / 2, 1 / 2, 0),  # X
                mp.Vector3(3 / 4, 2 / 4, 1 / 4),  # W
                mp.Vector3(3 / 4, 3 / 8, 3 / 8),  # K
                mp.Vector3(1 / 2, 1 / 2, 1 / 2),  # L
                mp.Vector3(5 / 8, 5 / 8, 2 / 8),  # U
                ]
    
    vertices_array = np.array([v for v in k_points])

    delaunay = Delaunay(vertices_array)

    min_bounds, max_bounds = np.min(vertices_array, axis=0), np.max(vertices_array, axis=0)
    
    # Create a uniform grid in 3D
    x_vals = np.linspace(min_bounds[0], max_bounds[0], grid_density)
    y_vals = np.linspace(min_bounds[1], max_bounds[1], grid_density)
    z_vals = np.linspace(min_bounds[2], max_bounds[2], grid_density)
    
    # Create all grid points
    grid_points = np.array(np.meshgrid(x_vals, y_vals, z_vals)).T.reshape(-1, 3)
    
    # Filter out points that are outside the IBZ
    k_grid_points = [mp.Vector3(*p) for p in grid_points if is_inside_ibz(p)]

    for k in k_points:
        if k not in k_grid_points:
            k_grid_points.append(k)
    
    return k_grid_points



def bcc_random_k_points_inside_ibz(nr_k_points=200):
    """ Get the given number of random k points inside the irreducible
    Brillouin zone of a lattice with bcc symmetry. """

    def random_point_in_box(bounds):
        """Generate a random point within a bounding box."""
        return np.random.uniform(bounds[:, 0], bounds[:, 1])
    
    def is_inside_ibz(point):
        """Check if a point is inside the IBZ using Delaunay."""
        return delaunay.find_simplex(point) >= 0

    # set k points
    k_points = [mp.Vector3(),  # Gamma,
                mp.Vector3(-1/2, 1/2, 1/2),  # H
                mp.Vector3(1/4, 1/4, 1/4),  # P
                mp.Vector3(0, 1/2, 0),  # N
                ]
    
    vertices_array = np.array([v for v in k_points])
    
    # Compute delauney triangulation of the IBZ shape for point-in-polyhedron 
    # test
    delaunay = Delaunay(vertices_array)

    # Find bounding box for efficiency
    min_bounds, max_bounds = np.min(vertices_array, axis=0), np.max(vertices_array, axis=0)
    bounds = np.column_stack((min_bounds, max_bounds))

    # Generate points inside the IBZ
    points = [np.array(k) for k in k_points]
    while len(points) < nr_k_points:
        candidate = random_point_in_box(bounds)
        if is_inside_ibz(candidate):
            points.append(candidate)

    k_points = [mp.Vector3(*point) for point in points]

    return k_points


def bcc_uniform_k_points_inside_ibz(grid_density=10, 
        geometry_lattice=geometries.bcc_geometry_lattice()):
    """Generate a uniform grid inside the bounding cuboid of the IBZ for bcc.
    """
    
    def is_inside_ibz(point):
        """Check if a point is inside the IBZ using Delaunay."""
        return delaunay.find_simplex(point) >= 0

    # set k points
    k_points = [mp.Vector3(),  # Gamma,
                mp.Vector3(-1/2, 1/2, 1/2),  # H
                mp.Vector3(1/4, 1/4, 1/4),  # P
                mp.Vector3(0, 1/2, 0),  # N
                ]
    
    vertices_array = np.array([v for v in k_points])

    delaunay = Delaunay(vertices_array)

    min_bounds, max_bounds = (np.min(vertices_array, axis=0), 
                              np.max(vertices_array, axis=0))
    
    # Create a uniform grid in 3D
    x_vals = np.linspace(min_bounds[0], max_bounds[0], grid_density)
    y_vals = np.linspace(min_bounds[1], max_bounds[1], grid_density)
    z_vals = np.linspace(min_bounds[2], max_bounds[2], grid_density)
    
    # Create all grid points
    grid_points = np.array(np.meshgrid(x_vals, y_vals, z_vals)
                           ).T.reshape(-1, 3)
    
    # Filter out points that are outside the IBZ
    k_grid_points = [mp.Vector3(*p) for p in grid_points if is_inside_ibz(p)]

    for k in k_points:
        if k not in k_grid_points:
            k_grid_points.append(k)
    
    return k_grid_points

def bcc_k_points_symmetry_points():
    """ Get k points for symmetry points of a lattice with cub symmetry. """

    geometry_lattice=geometries.bcc_geometry_lattice()
    # set k points
    k_points = [mp.Vector3(),  # Gamma,
                mp.cartesian_to_reciprocal(mp.Vector3(0, 0, 1), 
                                           geometry_lattice),  # H
                mp.cartesian_to_reciprocal(mp.Vector3(1 / 2, 1 / 2, 1 / 2), 
                                           geometry_lattice),  # N
                mp.cartesian_to_reciprocal(mp.Vector3(1 / 2, 1 / 2, 0), 
                                           geometry_lattice),  # P
                ]

    return k_points

def bcc_k_points_total_band_structure_low_res(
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
    interpolation_k_points_list = [7, 5, 5, 6, 6, 0, 4]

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


def hcp_k_points_total_band_structure(
        geometry_lattice=geometries.hcp_geometry_lattice()):
    """ Get k points for total band structure of a lattice with hcp symmetry
    like hcp. """
    # set k points
    k_points = [mp.Vector3(),  # Gamma
                mp.cartesian_to_reciprocal(
                    mp.Vector3(1 / 2, -np.sqrt(1 / 3) / 2, 0), 
                    geometry_lattice),  # M
                mp.cartesian_to_reciprocal(
                    mp.Vector3(2 / 3, 0, 0), geometry_lattice),  # K
                mp.Vector3(),  # Gamma
                mp.cartesian_to_reciprocal(
                    mp.Vector3(0, 0, np.sqrt(3 / 8) / 2), 
                    geometry_lattice),  # A
                mp.cartesian_to_reciprocal(
                    mp.Vector3(1 / 2, -np.sqrt(1 / 3) / 2, np.sqrt(3 / 8) / 2),
                    geometry_lattice),  # L
                mp.cartesian_to_reciprocal(
                    mp.Vector3(2 / 3, 0, np.sqrt(3 / 8) / 2), 
                    geometry_lattice),  # H
                mp.cartesian_to_reciprocal(
                    mp.Vector3(0, 0, np.sqrt(3 / 8) / 2), 
                    geometry_lattice),  # A
                ]

    # set intervals between adjacent k_points for interpolation
    interpolation_k_points_list = [29, 17, 33, 16, 29, 17, 33]

    # save first k point
    total_k_points = [k_points[0]]

    for i in range(len(interpolation_k_points_list)):
        # interpolate k points
        interpolated_k_points = mp.interpolate(
            interpolation_k_points_list[i], k_points[i:i + 2])

        # extend total_k_points
        total_k_points.extend(interpolated_k_points[1:])

    return total_k_points


def cub_k_points_total_band_structure():
    """ Get k points for total band structure of a lattice with cub symmetry. 
    """
    # set k points
    k_points = [mp.Vector3(),  # Gamma
                mp.Vector3(0, 1 / 2, 0),  # X
                mp.Vector3(1 / 2, 1 / 2, 0),  # M
                mp.Vector3(),  # Gamma
                mp.Vector3(1 / 2, 1 / 2, 1 / 2), # R
                mp.Vector3(0, 1 / 2, 0), # X
                mp.Vector3(1 / 2, 1 / 2, 0),  # M
                mp.Vector3(1 / 2, 1 / 2, 1 / 2)  # R
                ]

    # set intervals between adjacent k_points for interpolation
    interpolation_k_points_list = [9, 9, 15, 24, 15, 0, 9]

    # save first k point
    total_k_points = [k_points[0]]

    for i in range(len(interpolation_k_points_list)):
        # interpolate k points
        interpolated_k_points = mp.interpolate(
            interpolation_k_points_list[i], k_points[i:i + 2])

        # extend total_k_points
        total_k_points.extend(interpolated_k_points[1:])

    return total_k_points


def cub_k_points_symmetry_points():
    """ Get k points for symmetry points of a lattice with cub symmetry. """
    # set k points
    k_points = [mp.Vector3(),  # Gamma
                mp.Vector3(0, 1 / 2, 0),  # X
                mp.Vector3(1 / 2, 1 / 2, 0),  # M
                mp.Vector3(1 / 2, 1 / 2, 1 / 2), # R
                ]

    return k_points


def cub_k_points_symmetry_points_no_point_symmetries():
    """ Get k points for symmetry points of a lattice with cub symmetry. """
    # set k points
    k_points = [mp.Vector3(),  # Gamma
                mp.Vector3(1 / 2, 0, 0),  # X
                mp.Vector3(0, 1 / 2, 0),  # X'
                mp.Vector3(0, 0, 1 / 2),  # X''
                mp.Vector3(0, 1 / 2, 1 / 2),  # M
                mp.Vector3(1 / 2, 0, 1 / 2),  # M'
                mp.Vector3(1 / 2, 1 / 2, 0),  # M''
                mp.Vector3(1 / 2, 1 / 2, 1 / 2), # R
                ]

    return k_points


def cub_random_k_points(nr_k_points=50):
    """ Get random k points inside the entire Brillouin zone of a lattice with
    cub symmetry. """

    # create random k points within the first Brillouin zone that reaches from
    # -1/2 to 1/2 in each direction (in MPB units)
    k_points = [mp.Vector3(np.random.rand() - 0.5, np.random.rand() - 0.5, 
                           np.random.rand() - 0.5) for _ in range(nr_k_points)]
    
    return k_points

def gamma_point():
    """ Get only the gamma point. """
    # set k points
    k_points = [mp.Vector3()]  # Gamma

    return k_points

def cub_M_point():
    """ Get only the M point. """
    # set k points
    k_points =[mp.Vector3(1 / 2, 1 / 2, 0)]  # M

    return k_points

def cub_irreducible_brillouin_geometrical_center_point():
    """ Get only the M point. """
    # set k points
    k_points = cub_k_points_symmetry_points()
    x,y,z=np.mean(k_points,axis=0)
    k_avg=[mp.Vector3(x,y,z)]

    return k_avg

def cub_X_M_Gamma_points():
    """ Get k points for total band structure of a lattice with cub symmetry. 
    """
    # set k points
    k_points = [mp.Vector3(0, 1 / 2, 0),  # X
                mp.Vector3(1 / 2, 1 / 2, 0),  # M
                mp.Vector3(),  # Gamma
                ]

    # set intervals between adjacent k_points for interpolation
    interpolation_k_points_list = [3, 5]

    # save first k point
    total_k_points = [k_points[0]]

    for i in range(len(interpolation_k_points_list)):
        # interpolate k points
        interpolated_k_points = mp.interpolate(
            interpolation_k_points_list[i], k_points[i:i + 2])

        # extend total_k_points
        total_k_points.extend(interpolated_k_points[1:])

    return total_k_points


def cub_X_M_Gamma_nondegenerate_points():
    """ Get k points for total band structure of a lattice with cub symmetry. 
    """
    # set k points
    k_points = [mp.Vector3(0.05, 1 / 2, 0),  # X
                mp.Vector3(1 / 2, 1 / 2, 0),  # M
                mp.Vector3(0.05, 0.05, 0),  # Gamma
                ]

    # set intervals between adjacent k_points for interpolation
    interpolation_k_points_list = [3, 5]

    # save first k point
    total_k_points = [k_points[0]]

    for i in range(len(interpolation_k_points_list)):
        # interpolate k points
        interpolated_k_points = mp.interpolate(
            interpolation_k_points_list[i], k_points[i:i + 2])

        # extend total_k_points
        total_k_points.extend(interpolated_k_points[1:])

    return total_k_points


def cub_three_X_points():
    """ Get the three X points in x, y and z direction 
    """
    # set k points
    k_points = [mp.Vector3(1 / 2, 0, 0),  # X
                mp.Vector3(0, 1 / 2, 0),  # X'
                mp.Vector3(0, 0, 1 / 2),  # X''
                ]

    return k_points


def cub_k_points_total_band_structure_ORC_lattice():
    """ Get k points for total band structure of a lattice with ORC symmetry. 
    """
    # set k points
    k_points = [mp.Vector3(0.0,0.0,0.0),  # Gamma
                mp.Vector3(1/2,0.0,0.0),  # X
                mp.Vector3(1/2,1/2,0.0),  # S
                mp.Vector3(0.0,1/2,0.0),  # Y
                mp.Vector3(0.0,0.0,0.0),  # Gamma
                mp.Vector3(0.0,0.0,1/2),  # Z
                mp.Vector3(1/2,0.0,1/2),  # U
                mp.Vector3(1/2,1/2,1/2),  # R
                mp.Vector3(0.0,1/2,1/2),  # T
                mp.Vector3(0.0,0.0,1/2),  # Z

                mp.Vector3(0.0,1/2,0.0),  # Y
                mp.Vector3(0.0,1/2,1/2),  # T

                mp.Vector3(1/2,0.0,1/2),  # U
                mp.Vector3(1/2,0.0,0.0),  # X

                mp.Vector3(1/2,1/2,0.0),  # S
                mp.Vector3(1/2,1/2,1/2),  # R
                
                ]

    # set intervals between adjacent k_points for interpolation
    interpolation_k_points_list = [3]*9+[0,3,0,3,0,3]

    # save first k point
    total_k_points = [k_points[0]]

    for i in range(len(interpolation_k_points_list)):
        # interpolate k points
        interpolated_k_points = mp.interpolate(
            interpolation_k_points_list[i], k_points[i:i + 2])

        # extend total_k_points
        total_k_points.extend(interpolated_k_points[1:])

    return total_k_points

def cub_X_M_R_point():
    """ Get only the M point. """
    # set k points
    k_points =[
        mp.Vector3(1 / 2, 0, 0),        # X
        mp.Vector3(1 / 2, 1 / 2, 0),    # M
        mp.Vector3(1 / 2, 1 / 2, 1 / 2) # R
    ]

    return k_points

def cub_five_points_inside_ibz():
    """ Get five points inside the irreducible Brillouin zone for which the
    density of states follows very nicely a cubic behavior in the case of a
    homogeneous material. """
    k_points =[
        mp.Vector3(2/8,3/8,1/8),        # Center of IRBZ
        mp.Vector3(2/16,3/16,1/16),     # Point between center and Gamma
        mp.Vector3(6/16,3/16,1/16),      # Point between center and X
        mp.Vector3(6/16,7/16,1/16),      # Point between center and M
        mp.Vector3(6/16,7/16,5/16)      # Point between center and R
    ]

    return k_points


def cub_three_points_inside_ibz():
    """ Get three points inside the irreducible Brillouin zone for which the
    density of states follows very nicely a cubic root behavior in the case of 
    a homogeneous material. """
    # set k points
    k_points =[
        mp.Vector3(0.25, 0.15, 0.05),        
        mp.Vector3(0.4, 0.3, 0.1),
        mp.Vector3(0.45, 0.3, 0.25)
    ]

    return k_points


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