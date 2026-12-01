# S1 · GPU Software & Hardware Stack (`STACK.md`)

> **Khai báo môi trường thực tế:** Máy cá nhân hiện tại chạy `Linux 7.3.4-1-cachyos` (`x86_64`, 8 logical CPUs) với GPU tích hợp `Intel UHD Graphics 620` và GPU rời cũ `AMD Topaz XT (Radeon R7 M260/M265/.../625 Mobile)`, **không có GPU NVIDIA CUDA hoặc AMD ROCm được PyTorch hỗ trợ**. Vì vậy phần S1 dùng [fixtures/s1_example.json](../../fixtures/s1_example.json) sao chép nguyên trạng sang [results/s1.json](../../results/s1.json) (`valid: false`, `gpu: "Tesla T4 (placeholder)"`) theo đúng [docs/setup.md](../../docs/setup.md) §4 để tiếp tục S2 và S3. Chuỗi stack bên dưới mô tả cấu trúc chuẩn của **GPU mục tiêu NVIDIA Tesla T4 (Colab/Cloud)** đối chiếu với môi trường local.

---

## 1. Chuỗi stack từ phần cứng đến framework (Target: NVIDIA Tesla T4 trên Linux/Colab)

```text
[6] Ứng dụng / Pipeline         lab/s1/pipeline.py (ResNet-18, DataLoader, AMP/FP16)
        │
[5] Deep Learning Framework     PyTorch + torchvision (torch.cuda, torch.autocast, GradScaler)
        │
[4] Thư viện GPU chuyên dụng    cuDNN (Conv2d, BatchNorm, ReLU kernels) + cuBLAS (GEMM / Tensor Cores)
        │
[3] CUDA Runtime & Compiler     libcudart.so (CUDA Runtime API) + NVRTC / PTX JIT
        │
[2] Kernel Driver & Driver API  NVIDIA Kernel Module (nvidia.ko) + libcuda.so (CUDA Driver API)
        │
[1] Phần cứng GPU               NVIDIA Tesla T4 · kiến trúc Turing · Compute Capability sm_75 (16 GB GDDR6, Tensor Cores FP16/INT8)
```

Trên máy local hiện tại ([results/local.json](../../results/local.json)):
- **OS & Kernel:** Linux `7.3.4-1-cachyos`, `x86_64`, Python `3.13.18` (`.venv`)
- **Accelerator:** không có thiết bị CUDA/ROCm (`torch: null` trong `local.json`, chưa có `results/env.json` từ GPU thật)

---

## 2. Trả lời hai câu hỏi kiến trúc stack

### Câu 1: Một wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?

- **Lỗi gặp phải:** Khi gọi thao tác CUDA đầu tiên (ví dụ `torch.cuda.is_available()` trả về `False` kèm cảnh báo hoặc `torch.empty(1, device="cuda")` ném ngoại lệ), hệ thống báo:
  ```text
  RuntimeError: The NVIDIA driver on your system is too old (found version ...).
  Please update your GPU driver by downloading and installing a new version from the URL: ...
  ```
  hoặc ở mức C/CUDA trực tiếp là mã lỗi `cudaErrorInsufficientDriver`:
  ```text
  CUDA driver version is insufficient for CUDA runtime version
  ```
- **Tầng xảy ra lỗi:** Nằm ở **ranh giới giữa CUDA Runtime (`libcudart`, tầng [3]) và CUDA Driver API (`libcuda.so` / `nvidia.ko`, tầng [2])**. Theo mô hình tương thích của NVIDIA, CUDA Driver có tính tương thích ngược (driver mới chạy được runtime cũ), nhưng **không tương thích xuôi**: một bản CUDA Runtime mới hơn yêu cầu phiên bản driver tối thiểu tương ứng; khi `libcudart` khởi tạo ngữ cảnh qua `libcuda.so`, driver kiểm tra phiên bản tối thiểu và từ chối ngay trước khi nạp bất kỳ kernel nào xuống phần cứng. (Lưu ý: với minor version compatibility trong cùng major CUDA 12.x, `cuda-compat` có thể hỗ trợ phần nào trên datacenter, nhưng nếu vượt ngưỡng major/minor hỗ trợ của driver thì vẫn lỗi ở tầng Driver API).

### Câu 2: Một image chỉ build cho `sm_90` chạy trên GPU của bạn (ví dụ Tesla T4 `sm_75`) sẽ ra sao?

- **Kết quả khi chạy:** Chương trình chạy ở phía CPU/host bình thường cho đến khi phóng kernel CUDA đầu tiên lên GPU (ví dụ lớp `Conv2d` hoặc phép toán tensor trên `cuda`), lúc đó PyTorch sẽ ném lỗi:
  ```text
  RuntimeError: CUDA error: no kernel image is available for execution on the device
  ```
- **Nguyên nhân kỹ thuật:**
  - `sm_90` là mã kiến trúc phần cứng **Hopper** (H100). Tập lệnh máy GPU (**SASS**) của `sm_90` không tương thích nhị phân với các thế hệ cũ hơn như **Turing (`sm_75`, Tesla T4)** — cũng như không thể chạy trên phần cứng local không hỗ trợ CUDA.
  - Nếu image/wheel được biên dịch **chỉ** kèm SASS cho `sm_90` (tức không đóng gói `compute_75` hay PTX trung gian để JIT biên dịch lại lúc runtime), driver CUDA không tìm thấy kernel image phù hợp cho thiết bị `sm_75` nên thất bại ngay tại bước nạp module/kernel.
  - (Để hỗ trợ đa thế hệ GPU, bản build phải compile dạng fatbin chứa nhiều `sm_xx` hoặc nhúng PTX ở kiến trúc thấp hơn như `compute_75` để JIT trên driver mới.)
