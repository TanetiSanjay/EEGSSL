import signal
import threading
import time
import torch

stop_event = threading.Event()


def _handle_signal(signum, frame):
    stop_event.set()


def stress_gpu(device_idx: int, size: int = 8192, dtype: torch.dtype = torch.float16):
    device = torch.device(f"cuda:{device_idx}")
    torch.cuda.set_device(device)

    # Double-buffered tensors so matmul stays queued while new matrices are generated
    a1 = torch.randn((size, size), device=device, dtype=dtype)
    b1 = torch.randn((size, size), device=device, dtype=dtype)
    a2 = torch.randn((size, size), device=device, dtype=dtype)
    b2 = torch.randn((size, size), device=device, dtype=dtype)

    stream = torch.cuda.Stream(device=device)
    iters = 0
    t0 = time.perf_counter()

    with torch.cuda.stream(stream):
        while not stop_event.is_set():
            c1 = torch.matmul(a1, b1)
            c2 = torch.matmul(a2, b2)
            # Keep results referenced and occasionally refresh inputs so it's not a pure no-op
            a1 = c1.to(dtype)
            b2 = c2.to(dtype)
            iters += 2

            if iters % 100 == 0:
                stream.synchronize()
                elapsed = time.perf_counter() - t0
                tflops = (iters * 2 * (size ** 3)) / max(elapsed, 1e-9) / 1e12
                print(f"[cuda:{device_idx}] iters={iters}  ~{tflops:.2f} TFLOP/s", flush=True)

    stream.synchronize()


def main():
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    count = torch.cuda.device_count()
    if count < 2:
        raise RuntimeError(f"Expected at least 2 CUDA GPUs, found {count}.")

    # FP16/BF16 hits Tensor Cores hardest; use torch.float32 if your GPUs lack FP16 tensor cores
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    size = 8192 * 4

    threads = [
        threading.Thread(target=stress_gpu, args=(0, size, dtype), daemon=True),
        threading.Thread(target=stress_gpu, args=(1, size, dtype), daemon=True),
    ]
    for t in threads:
        t.start()

    print("Running infinite matmul on cuda:0 and cuda:1. Press Ctrl+C to stop.")
    while not stop_event.is_set():
        time.sleep(0.5)

    for t in threads:
        t.join(timeout=5.0)
    print("Stopped cleanly.")


if __name__ == "__main__":
    main()