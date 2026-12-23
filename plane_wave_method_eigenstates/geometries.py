import meep as mp
import numpy as np
import networkx as nx
from scipy.spatial.transform import Rotation as R


def fcc_geometry_lattice():
    """ Returns the lattice of the fcc geometry. """
    geometry_lattice = mp.Lattice(
        basis1=mp.Vector3(1. / 2, 1. / 2, 0),
        basis2=mp.Vector3(0, 1. / 2, 1. / 2),
        basis3=mp.Vector3(1. / 2, 0, 1. / 2),
        basis_size=mp.Vector3(1. / np.sqrt(2), 
                              1. / np.sqrt(2), 
                              1. / np.sqrt(2)))

    return geometry_lattice


def bcc_geometry_lattice():
    """ Returns the lattice of the bcc geometry. """
    geometry_lattice = mp.Lattice(
        basis1=mp.Vector3(-1 / 2, 1 / 2, 1 / 2),
        basis2=mp.Vector3(1 / 2, -1 / 2, 1 / 2),
        basis3=mp.Vector3(1 / 2, 1 / 2, -1 / 2),
        basis_size=mp.Vector3(np.sqrt(3) / 2, 
                              np.sqrt(3) / 2, 
                              np.sqrt(3) / 2))

    return geometry_lattice


def hcp_geometry_lattice():
    """ Returns the lattice of the hcp geometry. """
    geometry_lattice = mp.Lattice(
        basis1=mp.Vector3(1. / 2, - np.sqrt(3) / 2, 0),
        basis2=mp.Vector3(1. / 2, np.sqrt(3) / 2, 0),
        basis3=mp.Vector3(0, 0, np.sqrt(8. / 3)),
        basis_size=mp.Vector3(1, 1, np.sqrt(8. / 3)))

    return geometry_lattice


def cub_geometry_lattice(cell_edge_length=1.0):
    """ Returns the lattice of the cubic geometry. """
    geometry_lattice = mp.Lattice(
        basis1=mp.Vector3(1, 0, 0),
        basis2=mp.Vector3(0, 1, 0),
        basis3=mp.Vector3(0, 0, 1),
        basis_size=mp.Vector3(cell_edge_length, 
                              cell_edge_length , 
                              cell_edge_length))

    return geometry_lattice

#TODO: add spheres at vertices whenever geometries of cylinders are generated


def rotate_point(point, rot_axis_origin, rot_axis_dir, angle):
    """
    Rotates a point in 3D space around an arbitrary axis using scipy.spatial.transform.
    
    Args:
        point (array-like): The 3D point to rotate (x, y, z).
        rot_axis_origin (array-like): A point on the rotation axis (x1, y1, z1).
        axis_dir (array-like): Direction of the rotation axis (x2, y2, z2).
        angle (float): The rotation angle in degree.
    
    Returns:
        numpy.ndarray: The rotated point (x', y', z').
    """
    # Convert inputs to numpy arrays
    point = np.array(point)
    rot_axis_origin = np.array(rot_axis_origin)
    
    # Step 1: Translate the space so that rot_axis_origin is at the origin
    translation = rot_axis_origin
    point_translated = point - translation
    
    # Step 2: Normalize axis direction
    rot_axis_dir = np.array(rot_axis_dir) / np.linalg.norm(rot_axis_dir)
    
    # Step 3: Create the rotation object
    # Rotation vector is axis direction scaled by angle 
    rotvec = rot_axis_dir * angle
    rotation = R.from_rotvec(rotvec, degrees=True)
    
    # Apply the rotation
    rotated_point_translated = rotation.apply(point_translated)
    
    # Step 4: Translate back
    rotated_point = rotated_point_translated + translation
    
    return rotated_point


def mirror_point(point, mirror_plane_origin, mirror_plane_normal):
    """
    Mirrors a point in 3D space across a plane defined by a point and a normal vector.
    
    Args:
        point (array-like): The 3D point to mirror (x, y, z).
        mirror_plane_origin (array-like): A point on the mirror plane (x1, y1, z1).
        mirror_plane_normal (array-like): Normal vector of the mirror plane (nx, ny, nz).
    
    Returns:
        numpy.ndarray: The mirrored point (x', y', z').
    """
    # Convert inputs to numpy arrays
    point = np.array(point)
    mirror_plane_origin = np.array(mirror_plane_origin)
    mirror_plane_normal = np.array(mirror_plane_normal) / np.linalg.norm(mirror_plane_normal)
    
    # Calculate the vector from the plane origin to the point
    vec_to_point = point - mirror_plane_origin
    
    # Calculate the projection of vec_to_point onto the normal
    projection_length = np.dot(vec_to_point, mirror_plane_normal)
    
    # Calculate the mirrored point
    mirrored_point = point - 2 * projection_length * mirror_plane_normal
    
    return mirrored_point


def translate_to_unitcell(
    vertices
    ):
    """ Translates all the points in the vertex array
    into the unitcell.
    """
    for i in range(int(len(vertices)/2)):
       # print("Handling bond nr", i)
       # print(vertices[2*i], vertices[2*i+1])
        for j in range(3):
            while (vertices[2*i][j] < -0.501 or vertices[2*i+1][j] < -0.501):
                vertices[2*i][j] += 1
                vertices[2*i+1][j] += 1
               # print("Shifted by 1 in direction", j)
            while (vertices[2*i][j] > 0.501 or vertices[2*i+1][j] > 0.501):
                vertices[2*i][j] -= 1
                vertices[2*i+1][j] -= 1
               # print("Shifted by -1 in direction", j)
   # print("vertices", vertices)
    return vertices


def copy_and_rotate(
    vertices,
    axis,
    shift,
    translate,
    nfold
    ):
    current_nr_vertices = len(vertices)
    for j in range(1,nfold):
        angle=j/nfold*360
        #print(angle)
        for i in range(current_nr_vertices):
            vertices.append(
                rotate_point(vertices[i], shift, axis, angle) 
                + translate)
    
    return vertices

def copy_and_glide(
    vertices,
    translate,
    normal_vector_to_mirror_plane
    ):

    normal_vector_to_mirror_plane = normal_vector_to_mirror_plane / np.linalg.norm(normal_vector_to_mirror_plane)
    
    current_nr_vertices = len(vertices)

    for i in range(current_nr_vertices):
        print(vertices[i], normal_vector_to_mirror_plane)
        vertices.append(vertices[i] - 2 * np.dot(vertices[i], normal_vector_to_mirror_plane) * normal_vector_to_mirror_plane + translate)
    
    return vertices

def translate(
    vertices,
    translate,
    ):
    nr_vertices = len(vertices)
    for i in range(nr_vertices):
        vertices[i] += translate

    return vertices

def copy_and_translate(
    vertices,
    translate,
    ):
    current_nr_vertices = len(vertices)
    for i in range(current_nr_vertices):
        vertices.append(vertices[i] + translate)
    
    return vertices

def copy_and_inverse_identity(
    vertices
    ):
    current_nr_vertices = len(vertices)
    for i in range(current_nr_vertices):
        vertices.append(-vertices[i])
    
    return vertices


def lcs_unit_cell_bonds():
    """ Returns the bonds of the cubic  unit cell of lcs network containing 24 
    vertices and 48 rods connecting them. The network is constructed by 
    creating the first bond and then applying all symmetry transformations of 
    space group 230 to it. Note that the primitive unit cell is body centered 
    cubic, and not primitive cubic."""
    
    # create the first bond
    vertices = [np.array([0.375, 0.0, 0.25]), np.array([0.5, -0.25, 0.375])]


    vertices=copy_and_rotate(
        vertices=vertices,
        axis=[0,0,1],
        shift=[0.25,0,0],
        translate=[0,0,0.5],
        nfold=2)

    print("Transformation 2 done")
    
    vertices=copy_and_rotate(
        vertices=vertices,
        axis=[0,1,0],
        shift=[0,0,0.25],
        translate=[0,0.5,0],
        nfold=2)

    print("Transformation 3 done")

    vertices=copy_and_rotate(
        vertices=vertices,
        axis=[1,1,1],
        shift=[0,0,0],
        translate=[0,0,0],
        nfold=3)

    print("Transformation 5 and 9 done")

    vertices=copy_and_rotate(
        vertices=vertices,
        axis=[1,-1,0],
        shift=[0,0.75,0.375],
        translate=[0,0,0],
        nfold=2)

    print("Transformation 14 done")

    vertices=copy_and_inverse_identity(
        vertices=vertices
    )

    print("Transformation 25 done")

    vertices=copy_and_translate(
        vertices=vertices,
        translate=[0.5,0.5,0.5]
    )

    # shift every bond, such that it fully sits in the unit cell,
    # that is, if any of its vertices is outside the unit cell, shift
    # the bond by 1 in the respective direction

    vertices=translate_to_unitcell(
        vertices=vertices)
    # print("after translate to unitcell")
    return vertices


def convert_vertices_to_geometry(
    vertices,
    network_index,
    bond_radius,
    geometry_lattice
    ):
    """ Converts the array of vertices to a array of geometries.
    In this case we have cylindres that connect the vertices.
    
    """
    geometry = []
    for i in range(int(len(vertices)/2)):
        bond_length = np.linalg.norm(vertices[2*i] - vertices[2*i+1])
        center_position =  mp.cartesian_to_lattice(mp.Vector3(
            (vertices[2*i][0] + vertices[2*i+1][0]) / 2,
            (vertices[2*i][1] + vertices[2*i+1][1]) / 2,
            (vertices[2*i][2] + vertices[2*i+1][2]) / 2),
            geometry_lattice)
        
        bond_axis = mp.cartesian_to_lattice(
            mp.Vector3(vertices[2*i+1][0] - vertices[2*i][0],
                       vertices[2*i+1][1] - vertices[2*i][1],
                       vertices[2*i+1][2] - vertices[2*i][2]),
            geometry_lattice)

        geometry.append(mp.Cylinder(
            center=center_position,
            axis=bond_axis,
            height=bond_length,
            radius=bond_radius * bond_length,
            material=mp.Medium(index=network_index)))
        
    return geometry


def lcs_unit_cell_rods(network_index=3.6, bond_radius=0.25,
    geometry_lattice=bcc_geometry_lattice()):
    """ Returns the geometry of the convectional unit cell of the lcs network 
    containing 24 vertices and 48 rods connecting them. The bond radius is 
    passed in units of the bond length. The default value
    is 0.25, which should give the fill fraction of maximal band gap for n=3.6 
    according to 10.1103/PhysRevB.68.115107. Note that the primitive 
    unit cell is body centered cubic, and not primitive cubic."""
    
    # get the bonds of the network
    vertices = lcs_unit_cell_bonds()

    geometry = convert_vertices_to_geometry(
        vertices=vertices,
        network_index=network_index,
        bond_radius=bond_radius,
        geometry_lattice=geometry_lattice
    )

    return geometry


def copy_and_rotate(
    vertices,
    axis,
    shift,
    translate,
    nfold
    ):
    current_nr_vertices = len(vertices)
    for j in range(1,nfold):
        angle=j/nfold*360
        #print(angle)
        for i in range(current_nr_vertices):
            vertices.append(
                rotate_point(vertices[i], shift, axis, angle) 
                + translate)
    
    return vertices


def copy_and_inverse_identity(
    vertices
    ):
    current_nr_vertices = len(vertices)
    for i in range(current_nr_vertices):
        vertices.append(-vertices[i])
    
    return vertices


def convert_vertices_to_geometry(
    vertices,
    network_index,
    bond_radius,
    geometry_lattice
    ):
    """ Converts the array of vertices to a list of geometries, that is 
    cylinders that connect the vertices. The bond radius is given in units of
    the bond length.
    """
    geometry = []
    for i in range(int(len(vertices)/2)):
        bond_length = np.linalg.norm(vertices[2*i] - vertices[2*i+1])
        center_position =  mp.cartesian_to_lattice(mp.Vector3(
            (vertices[2*i][0] + vertices[2*i+1][0]) / 2,
            (vertices[2*i][1] + vertices[2*i+1][1]) / 2,
            (vertices[2*i][2] + vertices[2*i+1][2]) / 2),
            geometry_lattice)
        
        bond_axis = mp.cartesian_to_lattice(
            mp.Vector3(vertices[2*i+1][0] - vertices[2*i][0],
                       vertices[2*i+1][1] - vertices[2*i][1],
                       vertices[2*i+1][2] - vertices[2*i][2]),
            geometry_lattice)

        geometry.append(mp.Cylinder(
            center=center_position,
            axis=bond_axis,
            height=bond_length,
            radius=bond_radius*bond_length,
            material=mp.Medium(index=network_index)))
        
    return geometry


def pto_unit_cell_bonds():
    """ Returns the bonds of the pto network unit cell containing 14 vertices 
    and 24 rods connecting them. The network is constructed by creating the
    first bond and then applying all symmetry transformations of space group 
    223 to it. """

    # create the first bond
    vertices = [np.array([0.25, 0.25, 0.25]), np.array([0.25, 0.00, 0.50])]

    vertices=copy_and_rotate(
        vertices=vertices,
        axis=[0,0,1],
        shift=[0,0,0],
        translate=[0,0,0],
        nfold=2)
    
    vertices=copy_and_rotate(
        vertices=vertices,
        axis=[0,1,0],
        shift=[0,0,0],
        translate=[0,0,0],
        nfold=2)

    vertices=copy_and_rotate(
        vertices=vertices,
        axis=[1,1,1],
        shift=[0,0,0],
        translate=[0,0,0],
        nfold=3)

    vertices=copy_and_rotate(
        vertices=vertices,
        axis=[1,1,0],
        shift=[0,0,0.25],
        translate=[0.5,0.5,0],
        nfold=2)

    vertices=copy_and_inverse_identity(
        vertices=vertices)
 
    return vertices


def pto_unit_cell_rods(
        network_index=3.6, 
        bond_radius=0.26,
        geometry_lattice=cub_geometry_lattice()
    ):
    
    # get the bonds of the network
    vertices = pto_unit_cell_bonds()

    geometry = convert_vertices_to_geometry(
        vertices=vertices,
        network_index=network_index,
        bond_radius=bond_radius,
        geometry_lattice=geometry_lattice
    )

    return geometry


def hcp_unit_cell_spheres(sphere_index=3.6, 
                          geometry_latte=hcp_geometry_lattice()):
    """ Returns the geometry of the hcp unit cell containing two spheres. """

    geometry = [
        mp.Sphere(
            center=mp.cartesian_to_lattice(
                mp.Vector3(-1 / 6, -1 / 3, -1 / 4), geometry_latte), 
            radius=1. / 2, material=mp.Medium(index=sphere_index)),
        mp.Sphere(
            center=mp.cartesian_to_lattice(
                mp.Vector3(1 / 6, 1 / 3, 1 / 4), geometry_latte),
            radius=1. / 2, material=mp.Medium(index=sphere_index))
    ]

    return geometry


def fcc_unit_cell_spheres(sphere_index=3.6,
                          sphere_radius=np.sqrt(2) / 4):
    """ Returns the geometry of the fcc unit cell containing one sphere. """
    geometry = [
        mp.Sphere(center=mp.Vector3(0, 0, 0), 
                  radius=sphere_radius, 
                  material=mp.Medium(index=sphere_index))
    ]

    return geometry


def diamond_unit_cell_spheres(sphere_index=3.6):
    """ Returns the geometry of the diamond unit cell containing two spheres. 
    """
    geometry = [
        mp.Sphere(center=mp.Vector3(-1 / 8, -1 / 8, -1 / 8), 
                  radius=np.sqrt(3) / 8,
                  material=mp.Medium(index=sphere_index)),
        mp.Sphere(center=mp.Vector3(1 / 8, 1 / 8, 1 / 8), 
                  radius=np.sqrt(3) / 8, 
                  material=mp.Medium(index=sphere_index))
    ]

    return geometry


def zincblende_different_n_unit_cell_spheres(first_sphere_index=1.6, 
                                             second_sphere_index=1.3):
    """ Returns the geometry of the zincblende unit cell containing two 
    spheres."""
    geometry = [
        mp.Sphere(center=mp.Vector3(-1 / 8, -1 / 8, -1 / 8), 
                  radius=np.sqrt(3) / 8,
                  material=mp.Medium(index=first_sphere_index)),
        mp.Sphere(center=mp.Vector3(1 / 8, 1 / 8, 1 / 8), 
                  radius=np.sqrt(3) / 8,
                  material=mp.Medium(index=second_sphere_index))
    ]

    return geometry


def zincblende_unit_cell_small_big_spheres(large_sphere_index=1.6, 
                                           small_sphere_index=1.3):
    """ Returns the geometry of the zincblende unit cell containing two
    spheres. """
    geometry = [
        mp.Sphere(center=mp.Vector3(-1 / 8, -1 / 8, -1 / 8),
                  radius=(np.sqrt(3) * (1 + np.sqrt(2)) 
                          / (4 * (2 + np.sqrt(2)))),
                  material=mp.Medium(index=large_sphere_index)),
        mp.Sphere(center=mp.Vector3(1 / 8, 1 / 8, 1 / 8), 
                  radius=np.sqrt(3) / (4 * (2 + np.sqrt(2))),
                  material=mp.Medium(index=small_sphere_index))
    ]

    return geometry


def interpercolating_diamnonds_unit_cell_small_big_spheres(
        large_sphere_index=1.6, 
        small_sphere_index=1.3,
        geometry_lattice=fcc_geometry_lattice()):
    """ Returns the geometry of the interpercolating diamond unit cell
    containing four spheres with two different sizes and refractive indices. 
    """
    geometry = [
        mp.Sphere(center=mp.Vector3(-1 / 8, -1 / 8, -1 / 8), 
                  radius=np.sqrt(3) / 8,
                  material=mp.Medium(index=large_sphere_index)),
        mp.Sphere(center=mp.Vector3(1 / 8, 1 / 8, 1 / 8), 
                  radius=np.sqrt(3) / 8,
                  material=mp.Medium(index=large_sphere_index)),
        mp.Sphere(center=mp.cartesian_to_lattice(
                      mp.Vector3(-3 / 8, 1 / 8, 1 / 8), geometry_lattice),
                  radius=(np.sqrt(3) / 8 / (1 + np.sqrt(2))), 
                  material=mp.Medium(index=small_sphere_index)),
        mp.Sphere(center=mp.cartesian_to_lattice(
                      mp.Vector3(3 / 8, -1 / 8, -1 / 8), geometry_lattice),
                  radius=(np.sqrt(3) / 8 / (1 + np.sqrt(2))), 
                  material=mp.Medium(index=small_sphere_index))
    ]

    return geometry


def disordered_network(load_path_filename, 
                       network_index = 3.6, 
                       bond_radius = 0.3,
                       supercell_edge_length = 6.9282032302755105):
    """ Returns the geometry of the disordered network from a gml file. The 
    returned geometry has edge length 1 and the network is scaled accordingly. 
    The bond radius is passed in units of the bond length.
    """

    graph = nx.read_gml(load_path_filename+".gml", destringizer=int)
    geometry = []

    for vertex in graph.nodes():

        position = graph.nodes[vertex]["position"]
        position_shifted = mp.Vector3(
            position["x"] / supercell_edge_length - 1/2,
            position["y"] / supercell_edge_length - 1/2,
            position["z"] / supercell_edge_length - 1/2)

        geometry.append(mp.Sphere(center=position_shifted,
                                   radius=bond_radius / supercell_edge_length,
                                   material=mp.Medium(index=network_index)))

    for bond in graph.edges():

        bond_length = np.sqrt(graph.edges[bond]["distance_squared"])
        center_position =  mp.Vector3(
            (graph.nodes[bond[0]]["position"]["x"] 
             + graph.nodes[bond[1]]["position"]["x"]) 
             / 2 / supercell_edge_length - 1/2,
            (graph.nodes[bond[0]]["position"]["y"] 
             + graph.nodes[bond[1]]["position"]["y"]) 
             / 2 / supercell_edge_length - 1/2,
            (graph.nodes[bond[0]]["position"]["z"] 
             + graph.nodes[bond[1]]["position"]["z"] ) 
             / 2 / supercell_edge_length - 1/2)
        bond_axis = mp.Vector3(graph.edges[bond]["vector"]["x"], 
                               graph.edges[bond]["vector"]["y"], 
                               graph.edges[bond]["vector"]["z"])

        geometry.append(mp.Cylinder(center=center_position,
                                    axis=bond_axis,
                                    height=bond_length/supercell_edge_length,
                                    radius=bond_radius/supercell_edge_length,
                                    material=mp.Medium(index=network_index)))
    return geometry


def dia_unit_cell_bonds():
    """ Returns the bonds of the dia network unit cell containing 8 vertices 
    and 16 rods connecting them. The network is constructed by creating the
    first bond and then applying all symmetry transformations of space group 
    227 to it. """

    # create the first bond
    vertices = [np.array([1/8, 1/8, 1/8]), np.array([-1/8, -1/8, -1/8])]

    vertices=copy_and_rotate(
        vertices=vertices,
        axis=[0,0,1],
        shift=np.array([3/8,1/8,0]),
        translate=np.array([0,0,1/2]),
        nfold=2)
    
    vertices=copy_and_rotate(
        vertices=vertices,
        axis=[0,1,0],
        shift=np.array([1/8,0,3/8]),
        translate=np.array([0,1/2,0]),
        nfold=2)

    vertices=copy_and_rotate(
        vertices=vertices,
        axis=[1,1,1],
        shift=np.array([0,0,0]),
        translate=np.array([0,0,0]),
        nfold=3)

    vertices=copy_and_rotate(
        vertices=vertices,
        axis=[1,1,0],
        shift=np.array([0,-1/4,1/4]),
        translate=np.array([1/2,1/2,0]),
        nfold=2)
    
    vertices=copy_and_inverse_identity(vertices=vertices)

    vertices=copy_and_translate(
        vertices=vertices,
        translate=np.array([0,1/2,1/2])
    )

    vertices=copy_and_translate(
        vertices=vertices,
        translate=np.array([1/2,0,1/2])
    )

    vertices=copy_and_translate(
        vertices=vertices,
        translate=np.array([1/2,1/2,0])
    )

    # For visualization purpuse:
    vertices=translate(
        vertices=vertices,
        translate=np.array([1/8,1/8,1/8]))
    
    vertices=translate_to_unitcell(
        vertices=vertices)
    
    
    
    return vertices


def dia_unit_cell_rods(
        network_index=3.6, 
        bond_radius=0.26,
        geometry_lattice=fcc_geometry_lattice()
    ):
    """ Returns the geometry of the dia unit cell containing 8 vertices
    and 16 rods connecting them. The bond radius is passed in units of the 
    bond length. The default value is 0.26, which should give
    the fill fraction of maximal band gap at n=3.6 according to
    10.1103/PhysRevB.68.115107. """
    
    # get the bonds of the network
    vertices = dia_unit_cell_bonds()

    geometry = convert_vertices_to_geometry(
        vertices=vertices,
        network_index=network_index,
        bond_radius=bond_radius,
        geometry_lattice=geometry_lattice
    )

    return geometry


def srs_unit_cell_bonds():
    """ Returns the bonds of the srd network unit cell containing 8 vertices 
    and 12 rods connecting them. The network is constructed by creating the
    first bond and then applying all symmetry transformations of space group 
    225 to it. """

    # create the first bond
    vertices = [np.array([1/8, 1/8, 1/8]), np.array([-1/8, 3/8, 1/8])]

    vertices=copy_and_rotate(
        vertices=vertices,
        axis=[0,0,1],
        shift=np.array([1/4,0,0]),
        translate=np.array([0,0,1/2]),
        nfold=2)
    
    vertices=copy_and_rotate(
        vertices=vertices,
        axis=[0,1,0],
        shift=np.array([0,0,1/4]),
        translate=np.array([0,1/2,0]),
        nfold=2)

    vertices=copy_and_rotate(
        vertices=vertices,
        axis=[1,1,1],
        shift=np.array([0,0,0]),
        translate=np.array([0,0,0]),
        nfold=3)

    vertices=copy_and_rotate(
        vertices=vertices,
        axis=[1,1,0],
        shift=np.array([0,-1/4,1/8]),
        translate=np.array([1/2,1/2,0]),
        nfold=2)

    vertices=copy_and_translate(
        vertices=vertices,
        translate=np.array([1/2,1/2,1/2])
    )

    vertices=translate_to_unitcell(
        vertices=vertices)
 
    return vertices

def srs_unit_cell_rods(
        network_index=3.6, 
        bond_radius=0.4,
        geometry_lattice=bcc_geometry_lattice()
    ):
    """ Returns the geometry of the srs unit cell containing 8 vertices
    and 12 rods connecting them. The bond radius is passed in units of the bond
    length. The default value is 0.4, which should give
    the fill fraction of maximal band gap at n=3.6 according to
    10.1103/PhysRevB.68.115107. """
    
    # get the bonds of the network
    vertices = srs_unit_cell_bonds()

    geometry = convert_vertices_to_geometry(
        vertices=vertices,
        network_index=network_index,
        bond_radius=bond_radius,
        geometry_lattice=geometry_lattice
    )

    return geometry


def pcu_unit_cell_rods(
        network_index=3.6,
        bond_radius=0.23):

    geometry = [
        mp.Cylinder(
            center=mp.Vector3(0.5, 0, 0),
            axis=mp.Vector3(1, 0, 0),
            height=1.0,
            radius=bond_radius,
            material=mp.Medium(index=network_index)
        ),
        mp.Cylinder(
            center=mp.Vector3(0, 0.5, 0),
            axis=mp.Vector3(0, 1, 0),
            height=1.0,
            radius=bond_radius,
            material=mp.Medium(index=network_index)
        ),
        mp.Cylinder(
            center=mp.Vector3(0, 0, 0.5),
            axis=mp.Vector3(0, 0, 1),
            height=1.0,
            radius=bond_radius,
            material=mp.Medium(index=network_index)
        ),
    ]

    return geometry



def srd_unit_cell_bonds():
    """ Returns the bonds of the srd network unit cell containing 10 vertices 
    and 18 rods connecting them. The network is constructed by creating the
    first bond and then applying all symmetry transformations of space group 
    208 to it. """

    # create the first bond
    vertices = [np.array([0.0, 0.25, 0.5]), np.array([0.0, 0.75, 0.5]),
                np.array([0.25, 0.25, 0.25]), np.array([0.0, 0.25, 0.5])]

    vertices=copy_and_rotate(
        vertices=vertices,
        axis=[0,0,1],
        shift=[0,0,0],
        translate=[0,0,0],
        nfold=2)
    
    vertices=copy_and_rotate(
        vertices=vertices,
        axis=[0,1,0],
        shift=[0,0,0],
        translate=[0,0,0],
        nfold=2)

    vertices=copy_and_rotate(
        vertices=vertices,
        axis=[1,1,1],
        shift=[0,0,0],
        translate=[0,0,0],
        nfold=3)

    vertices=copy_and_rotate(
        vertices=vertices,
        axis=[1,1,0],
        shift=[0,0,0.25],
        translate=[0.5,0.5,0],
        nfold=2)

    vertices=translate_to_unitcell(
        vertices=vertices)
 
    return vertices

def srd_unit_cell_rods(
        network_index=3.6, 
        bond_radius=0.27,
        geometry_lattice=cub_geometry_lattice()
    ):
    """ Returns the geometry of the srd unit cell containing 10 vertices
    and 18 rods connecting them. The bond radius is passed in units of the
    bond length. The default value is 0.27, which should give
    the fill fraction of maximal band gap at n=3.6 according to
    10.1103/PhysRevB.68.115107. """
    
    # get the bonds of the network
    vertices = srd_unit_cell_bonds()

    geometry = convert_vertices_to_geometry(
        vertices=vertices,
        network_index=network_index,
        bond_radius=bond_radius,
        geometry_lattice=geometry_lattice
    )

    return geometry



def ctn_unit_cell_bonds():
    """ Returns the bonds of the ctn network unit cell containing 28 vertices 
    and 48 rods connecting them. The network is constructed by creating the
    first bond and then applying all symmetry transformations of space group 
    220 to it. """

    # create the first bond
    x=0.2082
    V1=np.array([x, x, x])
    V2=np.array([3/8, 0.0, 1/4])

    vertices = [V1,V2]

    vertices=copy_and_rotate(
        vertices=vertices,
        axis=[0,0,1],
        shift=[1/4,0,0],
        translate=[0,0,1/2],
        nfold=2)
    
    vertices=copy_and_rotate(
        vertices=vertices,
        axis=[0,1,0],
        shift=[0,0,1/4],
        translate=[0,1/2,0],
        nfold=2)

    vertices=copy_and_rotate(
        vertices=vertices,
        axis=[1,1,1],
        shift=[0,0,0],
        translate=[0,0,0],
        nfold=3)

    vertices=copy_and_glide(
        vertices=vertices,
        translate=[1/4,1/4,1/4],
        normal_vector_to_mirror_plane=[1.0,-1.0,0.0]
    )

    vertices=copy_and_translate(
        vertices=vertices,
        translate=[1/2,1/2,1/2]
    )

    vertices=translate_to_unitcell(
        vertices=vertices)
 
    return vertices


def ctn_unit_cell_rods(
        network_index=3.6, 
        bond_radius=0.3,
        geometry_lattice=bcc_geometry_lattice()
    ):
    """ Returns the geometry of the convectional unit cell of the ctn network
    containing 26 vertices and 48 rods connecting them. The bond radius is 
    passed in units of the bond length. The default value 
    is 0.3 which can be estimated to give the maximal band gap for n=3.6. 
    Note that the primitive unit cell is body centered cubic, and not primitive 
    cubic."""
    
    # get the bonds of the network
    vertices = ctn_unit_cell_bonds()

    geometry = convert_vertices_to_geometry(
        vertices=vertices,
        network_index=network_index,
        bond_radius=bond_radius,
        geometry_lattice=geometry_lattice
    )

    return geometry


def pto_fill_void_unit_cell_bonds():
    """ Returns the bonds of the pto unitcell with 
    2 vertices that have been added in the void space
    such that the unitcell looks more uniform """

    # create the first bond
    vertices = [np.array([0.25, 0.25, 0.25]), np.array([0.25, 0.00, 0.50])]

    vertices=copy_and_rotate(
        vertices=vertices,
        axis=[0,0,1],
        shift=[0,0,0],
        translate=[0,0,0],
        nfold=2)
    
    vertices=copy_and_rotate(
        vertices=vertices,
        axis=[0,1,0],
        shift=[0,0,0],
        translate=[0,0,0],
        nfold=2)

    vertices=copy_and_rotate(
        vertices=vertices,
        axis=[1,1,1],
        shift=[0,0,0],
        translate=[0,0,0],
        nfold=3)

    vertices=copy_and_rotate(
        vertices=vertices,
        axis=[1,1,0],
        shift=[0,0,0.25],
        translate=[0.5,0.5,0],
        nfold=2)

    vertices=copy_and_inverse_identity(
        vertices=vertices)
    
    
    vertices_fill_void = [
        np.array([1/4,1/4,1/4]), np.array([1/2,1/2,1/2]),
        np.array([1/4,3/4,3/4]), np.array([1/2,1/2,1/2]),
        np.array([3/4,1/4,3/4]), np.array([1/2,1/2,1/2]),
        np.array([3/4,3/4,1/4]), np.array([1/2,1/2,1/2]),

        np.array([3/4,1/4,1/4]), np.array([1,0,0]),
        np.array([1/4,3/4,1/4]), np.array([0,1,0]),
        np.array([1/4,1/4,3/4]), np.array([0,0,1]),
        np.array([3/4,3/4,3/4]), np.array([1,1,1]),
    ]
    
    vertices = np.concatenate((vertices, vertices_fill_void), axis=0)

    return vertices


def pto_fill_void_unit_cell_rods(
        network_index=3.6, 
        bond_radius=0.26,
        geometry_lattice=cub_geometry_lattice()
    ):
    """ Returns the geometry of the pto unitcell with 
    2 vertices that have been added in the void space
    such that the unitcell looks more uniform """
    
    # get the bonds of the network
    vertices = pto_fill_void_unit_cell_bonds()

    geometry = convert_vertices_to_geometry(
        vertices=vertices,
        network_index=network_index,
        bond_radius=bond_radius,
        geometry_lattice=geometry_lattice
    )

    return geometry


def pto_half_fill_void_unit_cell_bonds():
    """ Returns the bonds of the pto unitcell with 
    2 vertices that have been added in the void space
    such that the unitcell looks more uniform """

    # create the first bond
    vertices = [np.array([0.25, 0.25, 0.25]), np.array([0.25, 0.00, 0.50])]

    vertices=copy_and_rotate(
        vertices=vertices,
        axis=[0,0,1],
        shift=[0,0,0],
        translate=[0,0,0],
        nfold=2)
    
    vertices=copy_and_rotate(
        vertices=vertices,
        axis=[0,1,0],
        shift=[0,0,0],
        translate=[0,0,0],
        nfold=2)

    vertices=copy_and_rotate(
        vertices=vertices,
        axis=[1,1,1],
        shift=[0,0,0],
        translate=[0,0,0],
        nfold=3)

    vertices=copy_and_rotate(
        vertices=vertices,
        axis=[1,1,0],
        shift=[0,0,0.25],
        translate=[0.5,0.5,0],
        nfold=2)

    vertices=copy_and_inverse_identity(
        vertices=vertices)
    
    
    vertices_fill_void = [
        np.array([1/4,1/4,1/4]), np.array([1/2,1/2,1/2]),
        np.array([1/4,3/4,3/4]), np.array([1/2,1/2,1/2]),
        np.array([3/4,1/4,3/4]), np.array([1/2,1/2,1/2]),
        np.array([3/4,3/4,1/4]), np.array([1/2,1/2,1/2]),
    ]
    
    vertices = np.concatenate((vertices, vertices_fill_void), axis=0)

    return vertices


def pto_half_fill_void_unit_cell_rods(
        network_index=3.6, 
        bond_radius=0.26,
        geometry_lattice=cub_geometry_lattice()
    ):
    """ Returns the geometry of the pto unitcell with 
    2 vertices that have been added in the void space
    such that the unitcell looks more uniform """
    
    # get the bonds of the network
    vertices = pto_half_fill_void_unit_cell_bonds()

    geometry = convert_vertices_to_geometry(
        vertices=vertices,
        network_index=network_index,
        bond_radius=bond_radius,
        geometry_lattice=geometry_lattice
    )

    return geometry


def print_fill_fraction(ms, eps_threshold):
    
    ms.init_params(p=mp.NO_PARITY, reset_fields=False)

    # Build epsilon grid (no full solve needed)
    eps = ms.get_epsilon()

    frac = np.mean(eps > eps_threshold)

    print("Volume fraction:", frac)
    return