from vpython import *
import numpy as np

# ========================
# Basic setup
# ========================
scene.title = "Spherical 4R Linkage - Mouse: rotate, Scroll: zoom, A: auto-rotate, R: reset view"
scene.width = 900
scene.height = 700
scene.background = color.black
scene.forward = vector(-1, -1, -1)

# Store initial view
initial_forward = vector(-1, -1, -1)
initial_up = vector(0, 1, 0)

# ========================
# Spherical 4R parameters (same as before)
# ========================
r = 1.0
alpha = np.deg2rad(60)
beta = np.deg2rad(90)  
gamma = np.deg2rad(60)
delta = np.deg2rad(90)

u1 = np.array([1.0, 0.0, 0.0])
u4 = np.array([0.0, 0.0, 1.0])

def rotation_matrix(axis, theta):
    axis = axis / np.linalg.norm(axis)
    a = np.cos(theta / 2.0)
    b, c, d = -axis * np.sin(theta / 2.0)
    return np.array([
        [a*a + b*b - c*c - d*d, 2*(b*c - a*d), 2*(b*d + a*c)],
        [2*(b*c + a*d), a*a + c*c - b*b - d*d, 2*(c*d - a*b)],
        [2*(b*d - a*c), 2*(c*d + a*b), a*a + d*d - b*b - c*c]
    ])

def solve_spherical_4r(input_angle):
    R_input = rotation_matrix(u1, input_angle)
    u2 = R_input.dot(np.array([np.cos(alpha), np.sin(alpha), 0]))
    
    theta = input_angle
    u3_x = np.cos(gamma) * np.sin(theta)
    u3_y = np.sin(gamma) * np.cos(theta) 
    u3_z = np.cos(beta)
    u3 = np.array([u3_x, u3_y, u3_z])
    u3 = u3 / np.linalg.norm(u3)
    
    return u2, u3

# ========================
# Visual elements (same as before)
# ========================
joint_size = 0.05
rod_radius = 0.02

sphere(radius=r, opacity=0.1, color=color.gray(0.8))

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

u2, u3 = solve_spherical_4r(0)

J1 = sphere(pos=vector(*u1) * r, radius=joint_size, color=color.red)
J2 = sphere(pos=vector(*u2) * r, radius=joint_size, color=color.blue) 
J3 = sphere(pos=vector(*u3) * r, radius=joint_size, color=color.green)
J4 = sphere(pos=vector(*u4) * r, radius=joint_size, color=color.orange)

L1 = cylinder(pos=J1.pos, axis=J2.pos - J1.pos, radius=rod_radius, color=color.red)
L2 = cylinder(pos=J2.pos, axis=J3.pos - J2.pos, radius=rod_radius, color=color.blue)
L3 = cylinder(pos=J3.pos, axis=J4.pos - J3.pos, radius=rod_radius, color=color.green) 
L4 = cylinder(pos=J4.pos, axis=J1.pos - J4.pos, radius=rod_radius, color=color.orange)

# ========================
# Enhanced view controls
# ========================
auto_rotate_view = True
view_rotation_speed = 0.2

# Keyboard event handling
def key_handler(evt):
    global auto_rotate_view
    if evt.key == 'a' or evt.key == 'A':
        auto_rotate_view = not auto_rotate_view
        print(f"Auto-rotate: {auto_rotate_view}")
    elif evt.key == 'r' or evt.key == 'R':
        # Reset view to initial position
        scene.forward = initial_forward
        scene.up = initial_up
        print("View reset")

scene.bind('keydown', key_handler)

# ========================
# Animation loop
# ========================
omega = 0.5
dt = 0.02
t = 0

while True:
    rate(50)
    t += dt
    
    input_angle = omega * t
    u2, u3 = solve_spherical_4r(input_angle)
    
    J2.pos = vector(*u2) * r
    J3.pos = vector(*u3) * r
    
    L1.axis = J2.pos - J1.pos
    L2.pos = J2.pos
    L2.axis = J3.pos - J2.pos  
    L3.pos = J3.pos
    L3.axis = J4.pos - J3.pos
    L4.axis = J1.pos - J4.pos
    
    if auto_rotate_view:
        scene.forward = rotate(scene.forward, angle=view_rotation_speed*dt, axis=vector(0,1,0))