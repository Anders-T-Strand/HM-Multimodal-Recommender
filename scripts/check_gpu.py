"""Phase 0 GPU check: confirm PyTorch sees the GPU and can run real work on it."""
import time

import torch


def main() -> None:
    print(f"torch {torch.__version__} | built for CUDA {torch.version.cuda} | cuDNN {torch.backends.cudnn.version()}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available. Check the driver and that torch is a +cuXXX build.")

    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    cap = torch.cuda.get_device_capability(dev)
    print(f"device: {props.name} | sm_{cap[0]}{cap[1]} | {props.total_memory / 1024**3:.1f} GiB")
    print(f"arch list in this build: {torch.cuda.get_arch_list()}")
    if f"sm_{cap[0]}{cap[1]}" not in torch.cuda.get_arch_list():
        raise SystemExit("This torch build has no kernels for the device architecture.")

    # Correctness: GPU matmul must match CPU in fp32.
    torch.manual_seed(0)
    a = torch.randn(1024, 1024)
    b = torch.randn(1024, 1024)
    ref = a @ b
    out = (a.to(dev) @ b.to(dev)).cpu()
    max_err = (out - ref).abs().max().item()
    print(f"fp32 matmul max abs error vs CPU: {max_err:.2e}")
    assert torch.allclose(out, ref, atol=1e-2, rtol=1e-3), "GPU matmul disagrees with CPU"

    # Throughput: bf16 matmul, the dtype training will mostly use.
    n = 8192
    x = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
    y = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
    for _ in range(3):
        x @ y
    torch.cuda.synchronize()
    iters = 20
    t0 = time.perf_counter()
    for _ in range(iters):
        x @ y
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    print(f"bf16 {n}x{n} matmul: {dt * 1e3:.2f} ms ({2 * n**3 / dt / 1e12:.0f} TFLOPS)")

    # A tiny autograd step so backward kernels are exercised too.
    lin = torch.nn.Linear(512, 256).to(dev)
    loss = lin(torch.randn(64, 512, device=dev)).pow(2).mean()
    loss.backward()
    assert lin.weight.grad is not None and torch.isfinite(lin.weight.grad).all()
    print("autograd backward on GPU: ok")
    print("GPU check passed.")


if __name__ == "__main__":
    main()
