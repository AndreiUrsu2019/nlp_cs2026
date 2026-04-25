import torch
import time
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from engine.layers import MambaLiteBlock

def benchmark_mamba():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = MambaLiteBlock(d_model=256).to(device)
    
    for T in [128, 256, 512]:
        x = torch.randn(4, T, 256, device=device)
        start = time.perf_counter()
        _ = model(x)
        torch.mps.synchronize()
        print(f"T={T:4d} | Time: {(time.perf_counter()-start)*1000:.2f} ms")

if __name__ == "__main__":
    benchmark_mamba()