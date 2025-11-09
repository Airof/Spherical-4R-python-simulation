import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import fsolve
import matplotlib.animation as animation

class Spherical4RLinkage:
    def __init__(self, a1, a2, a3, a4, sphere_radius=1.0):
        """
        Spherical 4R Linkage Simulation
        
        Parameters:
        a1, a2, a3, a4: link angles (radians)
        sphere_radius: radius of the sphere
        """
        self.a1 = a1  # Fixed link angle
        self.a2 = a2  # Input link angle  
        self.a3 = a3  # Coupler link angle
        self.a4 = a4  # Output link angle
        self.R = sphere_radius
        
        # Fixed frame coordinates
        self.O1 = np.array([0, 0, 0])  # Center of sphere
        self.A = np.array([self.R, 0, 0])  # Fixed pivot 1
        
    def rotation_matrix(self, axis, angle):
        """Rotation matrix around given axis"""
        axis = axis / np.linalg.norm(axis)
        ux, uy, uz = axis
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        
        return np.array([
            [cos_a + ux**2*(1-cos_a), ux*uy*(1-cos_a) - uz*sin_a, ux*uz*(1-cos_a) + uy*sin_a],
            [uy*ux*(1-cos_a) + uz*sin_a, cos_a + uy**2*(1-cos_a), uy*uz*(1-cos_a) - ux*sin_a],
            [uz*ux*(1-cos_a) - uy*sin_a, uz*uy*(1-cos_a) + ux*sin_a, cos_a + uz**2*(1-cos_a)]
        ])
    
    def forward_kinematics(self, theta2):
        """
        Calculate positions of all joints for given input angle theta2
        
        Returns:
        A, B, C, D: positions of all joints on sphere surface
        """
        # Fixed pivots
        A = np.array([self.R * np.sin(self.a1), 0, self.R * np.cos(self.a1)])
        D = np.array([-self.R * np.sin(self.a4), 0, self.R * np.cos(self.a4)])
        
        # Input link (O1-A-B)
        axis_OA = np.array([0, 1, 0])  # Rotation axis for input
        R_input = self.rotation_matrix(axis_OA, theta2)
        B = R_input @ A
        
        # Solve for coupler and output links using spherical trigonometry
        def closure_equations(vars):
            theta3, theta4 = vars
            
            # Position of C using spherical coordinates
            # From B to C along coupler link
            axis_BC = B / np.linalg.norm(B)  # Rotation axis at B
            R_coupler = self.rotation_matrix(axis_BC, theta3)
            C_temp = R_coupler @ B
            
            # From D to C along output link  
            axis_DC = D / np.linalg.norm(D)  # Rotation axis at D
            R_output = self.rotation_matrix(axis_DC, theta4)
            C_from_D = R_output @ D
            
            # Closure constraint: both paths to C must meet
            return [C_temp[0] - C_from_D[0], 
                   C_temp[1] - C_from_D[1]]
        
        # Initial guess
        theta3_guess, theta4_guess = np.pi/2, np.pi/2
        
        try:
            solution = fsolve(closure_equations, [theta3_guess, theta4_guess])
            theta3, theta4 = solution
            
            # Calculate final positions
            axis_BC = B / np.linalg.norm(B)
            R_coupler = self.rotation_matrix(axis_BC, theta3)
            C = R_coupler @ B
            
            return A, B, C, D, theta3, theta4
            
        except:
            # Return None if solution not found
            return None, None, None, None, None, None
    
    def get_linkage_positions(self, theta2):
        """Get all joint positions for visualization"""
        A, B, C, D, theta3, theta4 = self.forward_kinematics(theta2)
        
        if A is None:
            return None
            
        # Return points on sphere surface
        points = {
            'O1': self.O1,
            'A': A, 'B': B, 'C': C, 'D': D
        }
        
        return points
    
    def animate_linkage(self, num_frames=100):
        """Create animation of the spherical 4R linkage"""
        fig = plt.figure(figsize=(12, 10))
        
        # 3D plot
        ax1 = fig.add_subplot(221, projection='3d')
        ax2 = fig.add_subplot(222, projection='3d')
        ax3 = fig.add_subplot(223)
        ax4 = fig.add_subplot(224)
        
        # Generate sphere surface for visualization
        u = np.linspace(0, 2 * np.pi, 50)
        v = np.linspace(0, np.pi, 50)
        x = self.R * np.outer(np.cos(u), np.sin(v))
        y = self.R * np.outer(np.sin(u), np.sin(v))
        z = self.R * np.outer(np.ones(np.size(u)), np.cos(v))
        
        def update(frame):
            for ax in [ax1, ax2, ax3, ax4]:
                ax.clear()
            
            theta2 = 2 * np.pi * frame / num_frames
            points = self.get_linkage_positions(theta2)
            
            if points is None:
                return
            
            # Plot 1: Full 3D view
            ax1.plot_surface(x, y, z, alpha=0.1, color='lightblue')
            self.plot_linkage(ax1, points)
            ax1.set_title('Spherical 4R Linkage - 3D View')
            ax1.set_xlabel('X')
            ax1.set_ylabel('Y')
            ax1.set_zlabel('Z')
            ax1.set_box_aspect([1,1,1])
            
            # Plot 2: Top view
            ax2.plot_surface(x, y, z, alpha=0.1, color='lightblue')
            self.plot_linkage(ax2, points)
            ax2.view_init(elev=90, azim=0)
            ax2.set_title('Top View')
            ax2.set_xlabel('X')
            ax2.set_ylabel('Y')
            ax2.set_zlabel('Z')
            
            # Plot 3: Input angle vs time
            theta2_values = 2 * np.pi * np.arange(frame + 1) / num_frames
            ax3.plot(theta2_values, np.sin(theta2_values), 'b-')
            ax3.set_xlabel('Input Angle (rad)')
            ax3.set_ylabel('sin(θ₂)')
            ax3.set_title('Input Motion')
            ax3.grid(True)
            
            # Plot 4: Linkage schematic
            self.plot_schematic(ax4, points, theta2)
            
            plt.tight_layout()
        
        anim = animation.FuncAnimation(fig, update, frames=num_frames, 
                                     interval=50, repeat=True)
        plt.show()
        return anim
    
    def plot_linkage(self, ax, points):
        """Plot the linkage on given axes"""
        if points is None:
            return
            
        # Plot joints
        joints = ['A', 'B', 'C', 'D']
        colors = ['red', 'blue', 'green', 'orange']
        
        for joint, color in zip(joints, colors):
            pos = points[joint]
            ax.scatter(*pos, color=color, s=50, label=joint)
        
        # Plot links
        links = [('O1', 'A'), ('A', 'B'), ('B', 'C'), ('C', 'D'), ('D', 'O1')]
        for start, end in links:
            start_pos = points.get(start, self.O1)
            end_pos = points[end] if end != 'O1' else self.O1
            ax.plot([start_pos[0], end_pos[0]], 
                   [start_pos[1], end_pos[1]], 
                   [start_pos[2], end_pos[2]], 'k-', linewidth=2)
        
        ax.legend()
    
    def plot_schematic(self, ax, points, theta2):
        """Plot 2D schematic of the linkage"""
        if points is None:
            return
            
        # Project points to 2D for schematic view
        A_proj = [points['A'][0], points['A'][2]]
        B_proj = [points['B'][0], points['B'][2]]
        C_proj = [points['C'][0], points['C'][2]]
        D_proj = [points['D'][0], points['D'][2]]
        O1_proj = [0, 0]
        
        # Plot schematic
        ax.plot([O1_proj[0], A_proj[0]], [O1_proj[1], A_proj[1]], 'r-', linewidth=3, label='Fixed Link')
        ax.plot([A_proj[0], B_proj[0]], [A_proj[1], B_proj[1]], 'g-', linewidth=3, label='Input Link')
        ax.plot([B_proj[0], C_proj[0]], [B_proj[1], C_proj[1]], 'b-', linewidth=3, label='Coupler Link')
        ax.plot([C_proj[0], D_proj[0]], [C_proj[1], D_proj[1]], 'm-', linewidth=3, label='Output Link')
        ax.plot([D_proj[0], O1_proj[0]], [D_proj[1], O1_proj[1]], 'c-', linewidth=3, label='Fixed Link')
        
        # Plot joints
        ax.scatter(*A_proj, color='red', s=80, zorder=5)
        ax.scatter(*B_proj, color='blue', s=80, zorder=5)
        ax.scatter(*C_proj, color='green', s=80, zorder=5)
        ax.scatter(*D_proj, color='orange', s=80, zorder=5)
        ax.scatter(*O1_proj, color='black', s=100, zorder=5)
        
        ax.set_xlabel('X')
        ax.set_ylabel('Z')
        ax.set_title(f'Linkage Schematic (θ₂ = {theta2:.2f} rad)')
        ax.legend()
        ax.grid(True)
        ax.axis('equal')

# Example usage and testing
if __name__ == "__main__":
    # Create linkage with specific angles (in radians)
    # These angles should satisfy spherical linkage constraints
    linkage = Spherical4RLinkage(
        a1=np.pi/4,    # Fixed link angle
        a2=np.pi/6,    # Input link angle  
        a3=np.pi/3,    # Coupler link angle
        a4=np.pi/4     # Output link angle
    )
    
    # Test single position
    print("Testing single position:")
    points = linkage.get_linkage_positions(np.pi/4)
    if points:
        print("Joint positions:")
        for joint, pos in points.items():
            print(f"{joint}: ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})")
    
    # Create animation
    print("\nCreating animation...")
    anim = linkage.animate_linkage(num_frames=50)
    
    # Analyze transmission angles
    print("\nAnalyzing transmission angles:")
    theta2_values = np.linspace(0, 2*np.pi, 36)
    transmission_angles = []
    
    for theta2 in theta2_values:
        A, B, C, D, theta3, theta4 = linkage.forward_kinematics(theta2)
        if A is not None:
            # Transmission angle (angle between coupler and output links)
            vec_BC = C - B
            vec_DC = C - D
            transmission_angle = np.arccos(
                np.dot(vec_BC, vec_DC) / (np.linalg.norm(vec_BC) * np.linalg.norm(vec_DC))
            )
            transmission_angles.append(transmission_angle)
    
    plt.figure(figsize=(10, 4))
    plt.plot(theta2_values[:len(transmission_angles)], np.degrees(transmission_angles))
    plt.xlabel('Input Angle θ₂ (rad)')
    plt.ylabel('Transmission Angle (degrees)')
    plt.title('Transmission Angle Analysis')
    plt.grid(True)
    plt.show()