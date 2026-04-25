import torch
import time
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from engine.layers import MixerBlock, gMLPBlock

def benchmark(block_class, n, d, device):
    m = block_class(n, d, d*4).to(device)
    x = torch.randn(8, n, d, device=device)
    
    # Warmup
    for _ in range(5): m(x)
    if device == "mps": torch.mps.synchronize()
    
    start = time.perf_counter()
    for _ in range(30): m(x)
    if device == "mps": torch.mps.synchronize()
    return (time.perf_counter() - start) / 30 * 1000

if __name__ == "__main__":
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Benchmarking on {dev.upper()}...\n")
    print(f"{'N':>6} | {'Mixer (ms)':>12} | {'gMLP (ms)':>12}")
    print("-" * 35)
    
    for n in [128, 512, 1024, 2048]:
        t_m = benchmark(MixerBlock, n, 512, dev)
        t_g = benchmark(gMLPBlock, n, 512, dev)
        print(f"{n:>6} | {t_m:>12.4f} | {t_g:>12.4f}")