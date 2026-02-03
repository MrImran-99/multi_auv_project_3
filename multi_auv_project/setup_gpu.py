"""
File: setup_gpu.py
Description: GPU setup and verification script for PyTorch CUDA.

Usage:
    python setup_gpu.py --check        # Check GPU availability
    python setup_gpu.py --install      # Install GPU-enabled PyTorch
    python setup_gpu.py --benchmark    # Run GPU benchmark
"""

import argparse
import subprocess
import sys
import os


def check_gpu() -> bool:
    """
    Check if GPU is available for PyTorch.
    
    Returns:
        True if GPU is available.
    """
    try:
        import torch
        
        print("=" * 60)
        print("GPU Availability Check")
        print("=" * 60)
        
        print(f"\nPyTorch version: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            print(f"CUDA version: {torch.version.cuda}")
            print(f"cuDNN version: {torch.backends.cudnn.version()}")
            print(f"Number of GPUs: {torch.cuda.device_count()}")
            
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                print(f"\nGPU {i}: {props.name}")
                print(f"  - Compute capability: {props.major}.{props.minor}")
                print(f"  - Total memory: {props.total_memory / 1e9:.2f} GB")
                print(f"  - Multi-processor count: {props.multi_processor_count}")
            
            print("\n✓ GPU is available and ready for training!")
            return True
        else:
            print("\n✗ No GPU available. Training will run on CPU.")
            print("\nTo install GPU-enabled PyTorch, run:")
            print("  python setup_gpu.py --install")
            return False
            
    except ImportError:
        print("✗ PyTorch is not installed.")
        print("Run: pip install torch")
        return False


def install_gpu_pytorch(cuda_version: str = "11.8") -> None:
    """
    Install GPU-enabled PyTorch.
    
    Args:
        cuda_version: CUDA version (11.8 or 12.1).
    """
    print("=" * 60)
    print("Installing GPU-enabled PyTorch")
    print("=" * 60)
    
    # Map CUDA version to PyTorch index URL
    cuda_urls = {
        "11.8": "https://download.pytorch.org/whl/cu118",
        "12.1": "https://download.pytorch.org/whl/cu121",
        "12.4": "https://download.pytorch.org/whl/cu124",
    }
    
    if cuda_version not in cuda_urls:
        print(f"Unsupported CUDA version: {cuda_version}")
        print(f"Supported versions: {list(cuda_urls.keys())}")
        return
    
    url = cuda_urls[cuda_version]
    
    print(f"\nInstalling PyTorch with CUDA {cuda_version}...")
    print(f"Using index URL: {url}")
    
    # Uninstall existing PyTorch
    print("\nUninstalling existing PyTorch...")
    subprocess.run([
        sys.executable, "-m", "pip", "uninstall", "-y",
        "torch", "torchvision", "torchaudio"
    ], capture_output=True)
    
    # Install GPU-enabled PyTorch
    print("\nInstalling GPU-enabled PyTorch...")
    result = subprocess.run([
        sys.executable, "-m", "pip", "install",
        "torch", "torchvision", "torchaudio",
        "--index-url", url
    ])
    
    if result.returncode == 0:
        print("\n✓ GPU-enabled PyTorch installed successfully!")
        print("Run 'python setup_gpu.py --check' to verify.")
    else:
        print("\n✗ Installation failed.")
        print("Please check your internet connection and try again.")


def run_benchmark() -> None:
    """Run GPU benchmark to test performance."""
    try:
        import torch
        import time
        
        print("=" * 60)
        print("GPU Performance Benchmark")
        print("=" * 60)
        
        if not torch.cuda.is_available():
            print("\n✗ No GPU available for benchmarking.")
            return
        
        device = torch.device("cuda")
        
        # Warmup
        print("\nWarming up GPU...")
        x = torch.randn(1000, 1000, device=device)
        torch.matmul(x, x)
        torch.cuda.synchronize()
        
        # Matrix multiplication benchmark
        sizes = [1000, 2000, 4000, 8000]
        print("\nMatrix Multiplication Benchmark (A @ A^T):")
        print("-" * 40)
        
        for size in sizes:
            x = torch.randn(size, size, device=device)
            
            torch.cuda.synchronize()
            start = time.time()
            
            for _ in range(10):
                torch.matmul(x, x.T)
            
            torch.cuda.synchronize()
            elapsed = (time.time() - start) / 10
            
            gflops = (2 * size ** 3) / elapsed / 1e9
            print(f"  {size}x{size}: {elapsed*1000:.2f} ms, {gflops:.1f} GFLOPS")
        
        # Neural network benchmark
        print("\nNeural Network Forward Pass Benchmark:")
        print("-" * 40)
        
        import torch.nn as nn
        
        batch_sizes = [32, 64, 128, 256]
        model = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 3),
        ).to(device)
        
        for batch_size in batch_sizes:
            x = torch.randn(batch_size, 256, device=device)
            
            torch.cuda.synchronize()
            start = time.time()
            
            for _ in range(1000):
                _ = model(x)
            
            torch.cuda.synchronize()
            elapsed = (time.time() - start) / 1000
            
            throughput = batch_size / elapsed
            print(f"  Batch {batch_size}: {elapsed*1000:.3f} ms, {throughput:.0f} samples/s")
        
        # Memory usage
        print("\nGPU Memory Usage:")
        print("-" * 40)
        print(f"  Allocated: {torch.cuda.memory_allocated() / 1e6:.1f} MB")
        print(f"  Cached: {torch.cuda.memory_reserved() / 1e6:.1f} MB")
        
        print("\n✓ Benchmark complete!")
        
    except ImportError:
        print("✗ PyTorch is not installed.")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="GPU Setup for Multi-AUV Training")
    parser.add_argument("--check", action="store_true", help="Check GPU availability")
    parser.add_argument("--install", action="store_true", help="Install GPU-enabled PyTorch")
    parser.add_argument("--cuda", type=str, default="11.8", 
                       help="CUDA version for installation (11.8, 12.1, 12.4)")
    parser.add_argument("--benchmark", action="store_true", help="Run GPU benchmark")
    
    args = parser.parse_args()
    
    if args.install:
        install_gpu_pytorch(args.cuda)
    elif args.benchmark:
        run_benchmark()
    elif args.check:
        check_gpu()
    else:
        # Default: check GPU
        check_gpu()


if __name__ == "__main__":
    main()