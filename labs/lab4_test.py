import torch
from engine.layers import MixerBlock

def test_mixer_shapes():
    B, N, D = 8, 128, 512  # Batch, Sequence, Model Dim
    model = MixerBlock(n_tokens=N, d_model=D, d_ff=1024)
    
    x = torch.randn(B, N, D)
    y = model(x)
    
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {y.shape}")
    
    if x.shape == y.shape:
        print("Shape preservation passed!")
    else:
        print("Shape mismatch!")

if __name__ == "__main__":
    test_mixer_shapes()