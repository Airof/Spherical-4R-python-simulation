import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

class GPUSpherical4RLinkage:
    def __init__(self, a1, a2, a3, a4, sphere_radius=1.0, device='cuda'):
        self.device = device if torch.cuda.is_available() else 'cpu'
        
        # Convert to tensors
        self.a1 = torch.tensor(a1, device=self.device)
        self.a2 = torch.tensor(a2, device=self.device)
        self.a3 = torch.tensor(a3, device=self.device)
        self.a4 = torch.tensor(a4, device=self.device)
        self.R = torch.tensor(sphere_radius, device=self.device)
        
        # Precompute trigonometric constants
        self.s1, self.c1 = torch.sin(self.a1), torch.cos(self.a1)
        self.s2, self.c2 = torch.sin(self.a2), torch.cos(self.a2)
        self.s3, self.c3 = torch.sin(self.a3), torch.cos(self.a3)
        self.s4, self.c4 = torch.sin(self.a4), torch.cos(self.a4)
        
        # Fixed pivots
        self.A = torch.tensor([self.R * self.s1, 0, self.R * self.c1], device=self.device)
        self.D = torch.tensor([-self.R * self.s4, 0, self.R * self.c4], device=self.device)
    
    def forward_kinematics_batch(self, theta2_batch):
        """Process multiple angles simultaneously on GPU"""
        # Input link rotations (vectorized)
        c2, s2 = torch.cos(theta2_batch), torch.sin(theta2_batch)
        
        B = torch.stack([
            self.R * self.s1 * c2,
            self.R * self.s1 * s2,
            self.R * self.c1 * torch.ones_like(theta2_batch)
        ], dim=1)
        
        # Analytical solution for output angles
        cos_phi = (self.c3 - self.c2 * self.c4) / (self.s2 * self.s4)
        cos_phi = torch.clamp(cos_phi, -1, 1)
        phi = torch.acos(cos_phi)
        
        theta4 = theta2_batch + phi
        
        # Output link positions
        C = torch.stack([
            -self.R * self.s4 * torch.cos(theta4),
            -self.R * self.s4 * torch.sin(theta4),
            self.R * self.c4 * torch.ones_like(theta4)
        ], dim=1)
        
        # Repeat fixed points for batch
        A_batch = self.A.unsqueeze(0).repeat(len(theta2_batch), 1)
        D_batch = self.D.unsqueeze(0).repeat(len(theta2_batch), 1)
        
        return A_batch, B, C, D_batch
    
    def benchmark_gpu(self, num_samples=10000):
        """Benchmark GPU performance"""
        # Generate test angles on GPU
        theta2_batch = torch.linspace(0, 2*np.pi, num_samples, device=self.device)
        
        # Warm up GPU
        _ = self.forward_kinematics_batch(theta2_batch[:100])
        
        # Time the computation
        start_time = torch.cuda.Event(enable_timing=True)
        end_time = torch.cuda.Event(enable_timing=True)
        
        start_time.record()
        A, B, C, D = self.forward_kinematics_batch(theta2_batch)
        end_time.record()
        
        torch.cuda.synchronize()
        elapsed_time = start_time.elapsed_time(end_time)
        
        print(f"GPU Performance:")
        print(f"Processed {num_samples} positions in {elapsed_time:.2f} ms")
        print(f"Average: {elapsed_time / num_samples * 1000:.4f} μs per position")
        print(f"Throughput: {num_samples / (elapsed_time / 1000):.0f} positions/second")
        
        return A.cpu().numpy(), B.cpu().numpy(), C.cpu().numpy(), D.cpu().numpy()

# Usage example
if __name__ == "__main__":
    # Test GPU version
    if torch.cuda.is_available():
        print("GPU available - using CUDA acceleration")
        gpu_linkage = GPUSpherical4RLinkage(
            a1=np.pi/4, a2=np.pi/6, a3=np.pi/3, a4=np.pi/4
        )
        
        # Benchmark
        A, B, C, D = gpu_linkage.benchmark_gpu(100000)
        
        # Plot results
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # Plot trajectory of point B
        ax.scatter(B[:, 0], B[:, 1], B[:, 2], c='blue', alpha=0.1, s=1)
        ax.scatter(C[:, 0], C[:, 1], C[:, 2], c='red', alpha=0.1, s=1)
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('GPU-Accelerated Spherical 4R Linkage Trajectories')
        plt.show()
    else:
        print("CUDA not available - using CPU version")