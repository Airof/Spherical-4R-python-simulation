import numpy as np
from numba import jit, njit
import matplotlib.pyplot as plt

@njit(fastmath=True)
def spherical4r_kinematics_numba(a1, a2, a3, a4, R, theta2):
    """Ultra-fast numba compiled kinematics"""
    s1, c1 = np.sin(a1), np.cos(a1)
    s2, c2 = np.sin(a2), np.cos(a2)
    s3, c3 = np.sin(a3), np.cos(a3)
    s4, c4 = np.sin(a4), np.cos(a4)
    
    # Fixed points
    A = np.array([R * s1, 0.0, R * c1])
    D = np.array([-R * s4, 0.0, R * c4])
    
    # Input link
    c2t, s2t = np.cos(theta2), np.sin(theta2)
    B = np.array([R * s1 * c2t, R * s1 * s2t, R * c1])
    
    # Output link (simplified analytical solution)
    cos_phi = (c3 - c2 * c4) / (s2 * s4)
    cos_phi = max(min(cos_phi, 1.0), -1.0)  # Clamp
    phi = np.arccos(cos_phi)
    theta4 = theta2 + phi
    
    C = np.array([-R * s4 * np.cos(theta4), -R * s4 * np.sin(theta4), R * c4])
    
    return A, B, C, D

class NumbaSpherical4RLinkage:
    def __init__(self, a1, a2, a3, a4, sphere_radius=1.0):
        self.params = (a1, a2, a3, a4, sphere_radius)
        
    def compute_trajectory(self, num_points=1000):
        """Compute entire trajectory efficiently"""
        theta2_range = np.linspace(0, 2*np.pi, num_points)
        trajectory = []
        
        for theta2 in theta2_range:
            pos = spherical4r_kinematics_numba(*self.params, theta2)
            trajectory.append(pos)
        
        return trajectory

# Performance test
if __name__ == "__main__":
    import time
    
    # Test Numba performance
    linkage = NumbaSpherical4RLinkage(np.pi/4, np.pi/6, np.pi/3, np.pi/4)
    
    # Warm up JIT
    _ = linkage.compute_trajectory(10)
    
    # Benchmark
    start = time.time()
    trajectory = linkage.compute_trajectory(100000)
    end = time.time()
    
    print(f"Numba performance: {100000} positions in {end-start:.4f} seconds")
    print(f"Average: {(end-start) / 100000 * 1e6:.2f} μs per position")