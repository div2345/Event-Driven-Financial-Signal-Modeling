import torch
import sys

def check_gpu():
    print(f"Python Version: {sys.version}")
    print(f"PyTorch Version: {torch.__version__}")
    
    cuda_available = torch.cuda.is_available()
    print(f"CUDA Available: {cuda_available}")
    
    if cuda_available:
        print(f"Device Name: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
        
        # Test Tensor Move
        try:
            x = torch.tensor([1.0]).cuda()
            print("Successfully moved tensor to GPU.")
        except Exception as e:
            print(f"Failed to move tensor to GPU: {e}")
    else:
        print("WARNING: Running on CPU only!")

if __name__ == "__main__":
    check_gpu()
