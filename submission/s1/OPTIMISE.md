# S1 · Phân tích tối ưu Pipeline GPU (`OPTIMISE.md`)

> Tất cả số liệu bên dưới được đo trực tiếp trên **NVIDIA Tesla T4 (`15,360 MiB`, `sm_75`, CUDA `13.0`, PyTorch `2.14.1+cu130`, 2 vCPU)** với `submission/student.txt = 2A202603559`. Bảng tổng hợp từ [results/s1/profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json) và các file `results/s1/bench_*.json`.

---

## 1. Bảng kết quả thực nghiệm qua các tag

| Tag | Commit | Train `img/s` (speed-up) | `loss_tail` | Infer `img/s` (speed-up) | Batch | `p50` / `p95` (ms) | `T_cold` (s) | Agreement |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | `ec9b987` | 787.3 (1.00×) | 1.8585 | 1,881.2 (1.00×) | 16 | 3.32 / 3.85 | 0.18 | 1.000 |
| `batch_io` | `5f14666` | 2,120.9 (2.69×) | 1.6714 | 3,225.8 (1.71×) | 256 | 22.71 / 23.76 | 0.51 | 1.000 |
| `gpu_preproc` | `82637a3` | 2,091.5 (2.66×) | 1.7513 | 12,204.7 (6.49×) | 256 | 17.27 / 18.88 | 0.47 | 0.996 |
| **`amp` (exported)** | `9512559` | 1,664.1 (2.11×) | 1.7406 | **25,697.8 (13.66×)** | 256 | **6.61 / 8.49** | **0.41** | **0.996** |
| `workers8` *(không giúp ích)* | `88b4c7b` | 2,465.6 (3.13×) | 1.6974 | 22,501.6 (11.96×) | 256 | 6.63 / 8.31 | 0.54 | 0.996 |

- **Tag được export sang [results/s1.json](../../results/s1.json):** `amp` (`X_gpu_img_s = 25,697.75 img/s`, `p50 = 6.61 ms`, `p95 = 8.49 ms`, `T_cold_s = 0.41 s`, `valid = true`).
- **Ràng buộc chất lượng:** Mọi lượt tối ưu đều đạt `agreement >= 0.996` (vượt xa ngưỡng `0.98`) và `loss_tail_mean` từ `1.6714–1.7513` đều tốt hơn baseline (`1.8585`).

---

## 2. Chuỗi chẩn đoán → sửa → đo lại cho từng tag

### 1) `baseline` — Profile trước khi sửa
- **Profile ([profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json)):**
  - `data_wait_ms = 5.92 ms` (~24.8% thời gian mỗi step), `compute_ms = 17.95 ms` (~75.2%).
- **Nút thắt quan sát thấy:**
  1. `BATCH_SIZE = 16`, `INFER_BATCH = 16` quá nhỏ trên GPU 15 GB VRAM → kernel launch overhead và bộ nhớ lấn át tính toán SM.
  2. `NUM_WORKERS = 0` buộc tiến trình chính vừa chạy PIL resize `32×32 → 64×64` + `ToTensor/Normalize` bằng CPU vừa phóng kernel GPU.
  3. `loss.item()` gọi ở mỗi step trong `train_one_epoch` ép CPU–GPU đồng bộ 625 lần/epoch.

### 2) `batch_io` (`ec9b987` → `5f14666`)
- **Nút thắt:** DataLoader đơn luồng (`NUM_WORKERS=0`), batch 16 nhỏ và đồng bộ `.item()` từng bước.
- **Thay đổi:** Tăng `BATCH_SIZE=64`, `INFER_BATCH=256`, `NUM_WORKERS=2`, bật `pin_memory=True`, `persistent_workers=True`, `non_blocking=True`, `opt.zero_grad(set_to_none=True)`, và gom tensor `loss.detach()` trên GPU chỉ đồng bộ `.cpu()` cuối epoch (trừ in log mỗi 100 bước).
- **Trước → Sau:**
  - Train: `787.3 → 2,120.9 img/s` (**2.69×**, `12.70s → 4.72s`).
  - Infer: `1,881.2 → 3,225.8 img/s` (**1.71×**, `p95: 3.85ms → 23.76ms` vì batch tăng 16× lên 256).
- **Vì sao:** Batch lớn hơn giảm số lần phóng kernel (625 → 157 steps train; 125 → 8 batches infer), `NUM_WORKERS=2` tận dụng đủ 2 vCPU của Colab để chuẩn bị batch song song với GPU và bỏ sync `.item()` giúp CUDA stream chạy liền mạch.

### 3) `gpu_preproc` (`5f14666` → `82637a3`)
- **Nút thắt:** Dù đã tăng `NUM_WORKERS=2`, mỗi item vẫn phải tạo `PIL.Image`, resize lên 64×64 rồi chuyển thành `float32` trên CPU — khiến lưu lượng truyền qua bus PCIe lớn gấp 4× và 2 vCPU vẫn bị nghẽn bởi `PIL` ở `infer` batch 256 (infer mới tăng `1.71×`).
- **Thay đổi:** Nạp sẵn tensor `uint8` kích thước `(N, 3, 32, 32)` trong `ParcelImages.__init__`, truyền thẳng `uint8` qua PCIe, rồi chạy `F.interpolate(..., size=(64, 64), mode="bilinear")` và chuẩn hóa `(x - mean) / std` ngay trên GPU (`_preprocess_gpu`), đồng thời tăng `BATCH_SIZE=128` và bật `cudnn.benchmark = True`.
- **Trước → Sau:**
  - Infer: `3,225.8 → 12,204.7 img/s` (**tăng thêm 3.78×**, đạt **6.49×** so với baseline; `p95` giảm từ `23.76 ms → 18.88 ms`).
  - Train: `2,091.5 img/s` (`2.66×`, tương đương `batch_io` vì với batch 128 phần lớn thời gian train nằm ở backward/optimizer FP32).
- **Vì sao:** Loại bỏ hoàn toàn CPU PIL resize và giảm 4× kích thước truyền H2D (`uint8` 32×32 so với `float32` 64×64).

### 4) `amp` (`82637a3` → `9512559`) — Tag tốt nhất
- **Nút thắt:** Mô hình và phép tính convolution/GEMM vẫn chạy ở FP32 (NCHW), chưa khai thác Tensor Cores FP16 của Tesla T4 (`sm_75`).
- **Thay đổi:** Bật `torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler` trong `train_one_epoch`, và chuyển model + input sang `torch.float16` với `memory_format=torch.channels_last` (NHWC) khi inference.
- **Trước → Sau:**
  - Infer: `12,204.7 → 25,697.8 img/s` (**tăng thêm 2.11×**, đạt **13.66×** so với baseline; `p50: 6.61 ms`, `p95: 8.49 ms`, `cold: 0.41 s`, `agreement = 0.996`).
  - Train: `2,091.5 → 1,664.1 img/s` (`2.11×` so với baseline).
- **Vì sao:** Ở inference (`channels_last` + FP16), Tensor Cores của T4 và băng thông bộ nhớ giảm một nửa giúp latency 1 batch 256 ảnh giảm từ `18.88 ms` xuống `8.49 ms`. Riêng ở train 1 epoch (chỉ có `ceil(10000/128) = 79` step, ~4–6 giây), `GradScaler` + cast weight mỗi step tạo chi phí Python/kernel nhỏ (~1.2s tổng) nên train 1 epoch hơi chậm hơn FP32 batch 128 một chút, trong khi inference bứt phá gấp đôi.

---

## 3. Thay đổi **không giúp ích**: `workers8` (`9512559` → `88b4c7b`)

- **Giả thuyết thử nghiệm:** Thử tăng `NUM_WORKERS` từ `2` lên `8` (gấp 4× số worker) để xem có đẩy tốc độ inference lên cao hơn `25,697.8 img/s` không.
- **Kết quả đo được trên Colab (2 vCPU):**
  - **Inference throughput giảm `-12.4%`:** `25,697.8 img/s` (`amp`, `NUM_WORKERS=2`) **tụt xuống `22,501.6 img/s`** (`workers8`, `NUM_WORKERS=8`).
  - **Cold start tăng `+31.7%`:** `0.41 s → 0.54 s` (do phải spawn 8 process DataLoader ở lượt pass 1).
  - (Train tăng lên `2,465.6 img/s` nhờ 8 worker đẩy prefetch khi CPU/GPU chạy lâu hơn trong 1 epoch, nhưng với **service inference** — mục tiêu export của S1 và đầu vào của S2/S3 — thay đổi này phản tác dụng rõ rệt).
- **Giải thích:** VM Colab chỉ có **`cpu_count = 2` vCPU** ([results/env.json](../../results/env.json)). Với `infer_loader()` chỉ có 8 batch (2,000 ảnh test / 256), dữ liệu `uint8` nằm gọn trong RAM (~6 MB) nên 2 worker đã đủ bão hòa; ép lên 8 worker tạo ra chi phí khởi tạo process, chia sẻ bộ nhớ IPC và tranh chấp lập lịch trên 2 lõi CPU, làm chậm tổng thời gian inference và đội thêm cold start.
