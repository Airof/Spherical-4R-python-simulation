import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation

class FastSpherical4RLinkage:
    def __init__(self, a1, a2, a3, a4, sphere_radius=1.0):
        self.a1 = a1
        self.a2 = a2  
        self.a3 = a3
        self.a4 = a4
        self.R = sphere_radius
        
        # Precompute trigonometric constants
        self.s1, self.c1 = np.sin(a1), np.cos(a1)
        self.s2, self.c2 = np.sin(a2), np.cos(a2)
        self.s3, self.c3 = np.sin(a3), np.cos(a3)
        self.s4, self.c4 = np.sin(a4), np.cos(a4)
        
        # Fixed pivots (precomputed)
        self.A = np.array([self.R * self.s1, 0, self.R * self.c1])
        self.D = np.array([-self.R * self.s4, 0, self.R * self.c4])
        
        # Pre-allocate arrays for animation
        self.theta2_range = np.linspace(0, 2*np.pi, 200)
        self.precomputed_positions = self.precompute_trajectory()
    
    def precompute_trajectory(self):
        """Precompute all positions for animation - runs once"""
        positions = []
        
        for theta2 in self.theta2_range:
            A, B, C, D = self.forward_kinematics_fast(theta2)
            if A is not None:
                positions.append((A, B, C, D))
            else:
                # Use previous valid position if current fails
                positions.append(positions[-1] if positions else (self.A, self.A, self.A, self.D))
        
        return positions
    
    def forward_kinematics_fast(self, theta2):
        """Optimized forward kinematics using vectorized operations"""
        try:
            # Input link rotation
            c2, s2 = np.cos(theta2), np.sin(theta2)
            B = np.array([
                self.R * self.s1 * c2,
                self.R * self.s1 * s2, 
                self.R * self.c1
            ])
            
            # Use spherical trigonometry for closure
            # cos(a3) = cos(a2)cos(a4) + sin(a2)sin(a4)cos(θ4 - θ2)
            # This can be solved analytically
            
            # Simplified analytical solution
            cos_phi = (self.c3 - self.c2 * self.c4) / (self.s2 * self.s4)
            cos_phi = np.clip(cos_phi, -1, 1)  # Avoid numerical errors
            
            # Two possible solutions (elbow up/down)
            phi = np.arccos(cos_phi)
            theta4 = theta2 + phi  # Using one branch
            
            # Output link position
            C = np.array([
                -self.R * self.s4 * np.cos(theta4),
                -self.R * self.s4 * np.sin(theta4),
                self.R * self.c4
            ])
            
            return self.A, B, C, self.D
            
        except:
            return None, None, None, None
    
    def animate_fast(self):
        """Fast animation using precomputed data"""
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # Create sphere surface (once)
        u = np.linspace(0, 2 * np.pi, 30)
        v = np.linspace(0, np.pi, 30)
        x = self.R * np.outer(np.cos(u), np.sin(v))
        y = self.R * np.outer(np.sin(u), np.sin(v))
        z = self.R * np.outer(np.ones_like(u), np.cos(v))
        
        sphere = ax.plot_surface(x, y, z, alpha=0.1, color='lightblue')
        
        # Initialize plot objects
        links_lines = []
        joint_dots = []
        
        def init():
            ax.clear()
            ax.plot_surface(x, y, z, alpha=0.1, color='lightblue')
            ax.set_xlim([-1.5, 1.5])
            ax.set_ylim([-1.5, 1.5])
            ax.set_zlim([-1.5, 1.5])
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            ax.set_title('Fast Spherical 4R Linkage Simulation')
            return []
        
        def update(frame):
            ax.clear()
            ax.plot_surface(x, y, z, alpha=0.1, color='lightblue')
            
            # Get precomputed positions
            A, B, C, D = self.precomputed_positions[frame]
            
            # Plot links
            links = [(self.A, A), (A, B), (B, C), (C, D), (D, self.A)]
            for start, end in links:
                ax.plot([start[0], end[0]], [start[1], end[1]], [start[2], end[2]], 
                       'k-', linewidth=3)
            
            # Plot joints
            joints = [A, B, C, D]
            colors = ['red', 'blue', 'green', 'orange']
            for joint, color in zip(joints, colors):
                ax.scatter(*joint, color=color, s=100)
            
            ax.set_xlim([-1.5, 1.5])
            ax.set_ylim([-1.5, 1.5])
            ax.set_zlim([-1.5, 1.5])
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            ax.set_title(f'Fast Spherical 4R Linkage - Frame {frame}')
            
            return []
        
        anim = animation.FuncAnimation(fig, update, frames=len(self.theta2_range),
                                     init_func=init, blit=False, interval=20)
        plt.show()
        return anim

# Benchmark and test
if __name__ == "__main__":
    import time
    
    # Create linkage
    linkage = FastSpherical4RLinkage(
        a1=np.pi/4, a2=np.pi/6, a3=np.pi/3, a4=np.pi/4
    )
    
    # Benchmark
    print("Benchmarking fast implementation...")
    start_time = time.time()
    
    # Test multiple positions
    test_angles = np.linspace(0, 2*np.pi, 1000)
    positions = []
    
    for angle in test_angles:
        pos = linkage.forward_kinematics_fast(angle)
        positions.append(pos)
    
    end_time = time.time()
    print(f"Processed {len(test_angles)} positions in {end_time - start_time:.4f} seconds")
    print(f"Average time per position: {(end_time - start_time) / len(test_angles) * 1000:.4f} ms")
    
    # Run animation
    print("Starting fast animation...")
    linkage.animate_fast()