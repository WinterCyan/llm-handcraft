import torch

if __name__ == '__main__':
    dim = 52
    a = torch.arange(0,dim//2) / (dim//2-1)

    print(a)