import torch

if __name__ == '__main__':
    import torch

    # 整数类型保持（注意可能溢出）
    x_int = torch.tensor([1, 2, 3], dtype=torch.float32)
    x_mean = x_int.pow(2).mean(-1,keepdim=True)
    print(x_mean)  # torch.int32
    print(x_mean.shape)