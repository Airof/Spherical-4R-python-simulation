from vpython import *
import numpy as np

# ========================
# Basic setup
# ========================
scene.title = "Spherical 4R Linkage Simulation - Use mouse to rotate, scroll to zoom"
scene.width = 900
scene.height = 700
scene.background = color.black
scene.forward = vector(-1, -1, -1)

# ========================
# Spherical 4R parameters
# ========================
r = 1.0  # sphere radius

# Link angles (angular lengths between joints on sphere)
alpha = np.deg2rad(60)  # between u1 and u2
beta = np.deg2rad(90)   # between u2 and u3  
gamma = np.deg2rad(60)  # between u3 and u4
delta = np.deg2rad(90)  # between u4 and u1

# Fixed frame (base)
u1 = np.array([1.0, 0.0, 0.0])  # Fixed joint 1
u4 = np.array([0.0, 0.0, 1.0])  # Fixed joint 4

# ========================
# Spherical kinematics functions
# ========================
def rotation_matrix(axis, theta):
    axis = axis / np.linalg.norm(axis)
    a = np.cos(theta / 2.0)
    b, c, d = -axis * np.sin(theta / 2.0)
    return np.array([
        [a*a + b*b - c*c - d*d, 2*(b*c - a*d),     2*(b*d + a*c)],
        [2*(b*c + a*d),     a*a + c*c - b*b - d*d, 2*(c*d - a*b)],
        [2*(b*d - a*c),     2*(c*d + a*b),     a*a + d*d - b*b - c*c]
    ])

def solve_spherical_4r(input_angle):
    """Solve for joint positions given input angle"""
    # Input link rotation (u1-u2)
    R_input = rotation_matrix(u1, input_angle)
    u2 = R_input.dot(np.array([np.cos(alpha), np.sin(alpha), 0]))
    
    # Solve for u3 using spherical trigonometry
    theta = input_angle
    u3_x = np.cos(gamma) * np.sin(theta)
    u3_y = np.sin(gamma) * np.cos(theta) 
    u3_z = np.cos(beta)
    u3 = np.array([u3_x, u3_y, u3_z])
    u3 = u3 / np.linalg.norm(u3)
    
    return u2, u3

# ========================
# Visual elements
# ========================
joint_size = 0.05
rod_radius = 0.02

# Base sphere (for reference)
sphere(radius=r, opacity=0.1, color=color.gray(0.8))

# Create great circles using curves
for i, axis in enumerate([vector(1,0,0), vector(0,1,0), vector(0,0,1)]):
    circle_points = []
    for angle in np.linspace(0, 2*np.pi, 50):
        if axis.x == 1:
            pt = vector(0, np.cos(angle), np.sin(angle))
        elif axis.y == 1:
            pt = vector(np.cos(angle), 0, np.sin(angle))
        else:
            pt = vector(np.cos(angle), np.sin(angle), 0)
        circle_points.append(pt * r)
    curve(pos=circle_points, color=color.gray(0.3), radius=0.005)

# Initial joint positions
u2, u3 = solve_spherical_4r(0)

# Define joints as small spheres
J1 = sphere(pos=vector(*u1) * r, radius=joint_size, color=color.red)
J2 = sphere(pos=vector(*u2) * r, radius=joint_size, color=color.blue) 
J3 = sphere(pos=vector(*u3) * r, radius=joint_size, color=color.green)
J4 = sphere(pos=vector(*u4) * r, radius=joint_size, color=color.orange)

# Define rods connecting them
L1 = cylinder(pos=J1.pos, axis=J2.pos - J1.pos, radius=rod_radius, color=color.red)
L2 = cylinder(pos=J2.pos, axis=J3.pos - J2.pos, radius=rod_radius, color=color.blue)
L3 = cylinder(pos=J3.pos, axis=J4.pos - J3.pos, radius=rod_radius, color=color.green) 
L4 = cylinder(pos=J4.pos, axis=J1.pos - J4.pos, radius=rod_radius, color=color.orange)

# ========================
# View control variables
# ========================
auto_rotate_view = True  # Set to False if you don't want automatic rotation
view_rotation_speed = 0.2  # radians per second

# ========================
# Animation loop
# ========================
omega = 0.5  # angular speed (rad/s)
dt = 0.02
t = 0

while True:
    rate(50)
    t += dt
    
    # Input angle (crank motion)
    input_angle = omega * t
    
    # Solve for joint positions
    u2, u3 = solve_spherical_4r(input_angle)
    
    # Update positions
    J2.pos = vector(*u2) * r
    J3.pos = vector(*u3) * r
    
    # Update cylinders (rods)
    L1.axis = J2.pos - J1.pos
    L2.pos = J2.pos
    L2.axis = J3.pos - J2.pos  
    L3.pos = J3.pos
    L3.axis = J4.pos - J3.pos
    L4.axis = J1.pos - J4.pos
    
    # Auto-rotate view if enabled
    if auto_rotate_view:
        # Rotate around the up vector (y-axis)
        scene.forward = rotate(scene.forward, angle=view_rotation_speed*dt, axis=vector(0,1,0))