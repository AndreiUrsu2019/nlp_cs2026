import torch
from matmul_bench import benchmark_matmul, estimate_matmul_cost 

def run_scaling_study():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    n_values = [128, 512, 1024, 2048, 4096, 8192]
    D = 768 

    print(f"{'N (Size)':>10} | {'Time (ms)':>12} | {'GFLOPS/s':>12} | {'Mem (MB)':>10}")
    print("-" * 55)

    for N in n_values:
        try:
            flops, mem_bytes = estimate_matmul_cost(N, D, D)
            
            avg_time, gflops = benchmark_matmul(N, D, D, device=device, num_repeats=50)
            
            print(f"{N:>10} | {avg_time*1000:>12.4f} | {gflops:>12.2f} | {mem_bytes/1e6:>10.2f}")
        except Exception as e:
            print(f"{N:>10} | Eroare: OOM (Out of Memory) la 8GB RAM")
            break

if __name__ == "__main__":
    run_scaling_study()