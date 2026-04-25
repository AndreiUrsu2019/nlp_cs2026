import torch 
import time
import numpy as np

def estimate_matmul_cost(M, K, N, dtype=torch.float32):
   
    flops = 2 * M * N * K
    # Memorie în bytes (A + B + C)
    bytes_per_elem = torch.tensor([], dtype=dtype).element_size()
    memory_bytes = (M*K + K*N + M*N) * bytes_per_elem
    
    return flops, memory_bytes

def benchmark_matmul(M, K, N, device="cpu", num_repeats=100):
    # Shape Discipline
    assert M > 0 and K > 0 and N > 0, "Dimensiunile trebuie să fie pozitive"
    
    # Inițializare matrici
    A = torch.randn(M, K, device=device)
    B = torch.randn(K, N, device=device)
    
    # 1. Warmup 
    for _ in range(10):
        torch.matmul(A, B)
    
    if device == "mps": torch.mps.synchronize()
    
    # 2. Timing loop
    start_time = time.perf_counter()
    for _ in range(num_repeats):
        C = torch.matmul(A, B)
    
    if device == "mps": torch.mps.synchronize()
    end_time = time.perf_counter()
    
    avg_time = (end_time - start_time) / num_repeats
    flops, _ = estimate_matmul_cost(M, K, N)
    gflops_per_sec = (flops / avg_time) / 1e9
    
    return avg_time, gflops_per_sec

if __name__ == "__main__":
    # Testăm 
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Rulăm benchmark pe: {device.upper()}")
    
    # Dimensiuni tipice de Transformer (N=1024 seq len, D=768 hidden dim)
    M, K, N = 1024, 768, 768
    
    t, gflops = benchmark_matmul(M, K, N, device=device)
    flops, mem = estimate_matmul_cost(M, K, N)
    
    print("-" * 30)
    print(f"Shape: {M}x{K} @ {K}x{N}")
    print(f"Estimat: {flops/1e6:.2f} MegaFLOPs")
    print(f"Memorie: {mem/1e6:.2f} MB")
    print(f"Timp mediu: {t*1000:.4f} ms")
    print(f"Performanță: {gflops:.2f} GFLOPS/s")