# S1 · GPU Software & Hardware Stack (`STACK.md`)

> Số liệu môi trường được ghi nhận trực tiếp từ [results/env.json](../../results/env.json) khi chạy S1 trên Google Colab với GPU **NVIDIA Tesla T4**.

---

## 1. Chuỗi stack từ phần cứng đến framework (Máy chạy S1)

```text
[6] Ứng dụng / Pipeline         lab/s1/pipeline.py (ResNet-18, uint8 GPU preproc, FP16 AMP + channels_last)
        │
[5] Deep Learning Framework     PyTorch 2.14.1+cu130 · Python 3.13.16 · Linux 6.6.159+ (x86_64, 2 vCPU)
        │
[4] Thư viện GPU chuyên dụng    cuDNN 92800 (v9.28.0) + cuBLAS (Tensor Core FP16)
        │
[3] CUDA Runtime & Compiler     CUDA Runtime 13.0 (torch_cuda: "13.0")
        │
[2] Kernel Driver & Driver API  NVIDIA Driver 580.82.07 (libcuda.so / nvidia.ko)
        │
[1] Phần cứng GPU               NVIDIA Tesla T4 · kiến trúc Turing · Compute Capability [7, 5] (sm_75) · 15,360 MiB VRAM
```

---

## 2. Trả lời hai câu hỏi kiến trúc stack

### Câu 1: Một wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?

- **Lỗi gặp phải:** Khi gọi thao tác CUDA đầu tiên (ví dụ `torch.empty(1, device="cuda")` hoặc `model.to("cuda")`), PyTorch ném lỗi:
  ```text
  RuntimeError: The NVIDIA driver on your system is too old (found version ...).
  Please update your GPU driver by downloading and installing a new version from the URL: ...
  ```
  (hoặc ở mức C/CUDA trực tiếp là mã lỗi `cudaErrorInsufficientDriver`: `CUDA driver version is insufficient for CUDA runtime version`).
- **Tầng xảy ra lỗi:** Nằm ở **ranh giới giữa CUDA Runtime (`libcudart`, tầng [3]) và CUDA Driver API (`libcuda.so` / `nvidia.ko`, tầng [2])**. Driver NVIDIA hỗ trợ tương thích ngược (driver `580.82.07` chạy được CUDA 13.0 trở xuống), nhưng không tương thích xuôi: nếu PyTorch wheel yêu cầu phiên bản driver tối thiểu cao hơn driver hiện có trên máy, `libcuda.so` sẽ từ chối khởi tạo ngữ cảnh CUDA ngay trước khi phóng kernel xuống GPU.

### Câu 2: Một image chỉ build cho `sm_90` chạy trên GPU của bạn (Tesla T4, `sm_75`) sẽ ra sao?

- **Kết quả khi chạy:** Chương trình chạy ở phía CPU bình thường đến khi phóng kernel CUDA đầu tiên xuống Tesla T4, lúc đó PyTorch dừng lại với lỗi:
  ```text
  RuntimeError: CUDA error: no kernel image is available for execution on the device
  ```
- **Nguyên nhân kỹ thuật:**
  - Tesla T4 của máy này có Compute Capability **`[7, 5]` (`sm_75`, kiến trúc Turing)**, trong khi `sm_90` là kiến trúc **Hopper** (H100).
  - Tập lệnh máy nhị phân GPU (**SASS**) của `sm_90` dùng các instruction thế hệ Hopper mà phần cứng `sm_75` không giải mã được. Nếu image chỉ biên dịch nhị phân riêng cho `sm_90` mà không kèm fatbin `sm_75` hay PTX tương thích (từ `compute_75` trở xuống) để driver JIT lại, driver CUDA không tìm được kernel hợp lệ cho T4 và ném lỗi ngay khi gọi kernel.
