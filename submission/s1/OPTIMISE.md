# S1 · Phân tích tối ưu Pipeline GPU (`OPTIMISE.md`)

> **Khai báo minh bạch về dữ liệu S1 (theo [docs/setup.md](../../docs/setup.md) §4 & [RULES.md](../../RULES.md)):**
> Do máy thực hành chỉ có CPU (`x86_64`, 8 logical CPUs) và GPU tích hợp Intel UHD 620 / AMD Topaz XT (không có NVIDIA CUDA hay AMD ROCm được PyTorch nhận diện), phần S1 **không có số đo chạy trên GPU thật**.
> File [results/s1.json](../../results/s1.json) được sao chép nguyên bản từ [fixtures/s1_example.json](../../fixtures/s1_example.json) (`valid: false`, `gpu: "Tesla T4 (placeholder)"`, `X_gpu_img_s: 2500.0`, `T_cold_s: 20.0`, `p95_ms: 110.0`, `batch: 256`).
> File [lab/s1/pipeline.py](../../lab/s1/pipeline.py) được giữ nguyên trạng baseline để sẵn sàng chạy `profile` và `bench` khi có runtime Colab/Kaggle T4 GPU; không bịa đặt bất kỳ file `bench_*.json` hay `profile_*_summary.json` nào.

---

## 1. Giá trị đầu vào S1 chuyển sang S2 & S3 (từ fixture dự phòng)

| Tham số | Giá trị trong `results/s1.json` | Nguồn | Trạng thái |
|---|---:|---|---|
| `gpu` | `Tesla T4 (placeholder)` | [fixtures/s1_example.json](../../fixtures/s1_example.json) | Fixture dự phòng |
| `valid` | `false` | [fixtures/s1_example.json](../../fixtures/s1_example.json) | Chưa đo GPU thật |
| `X_gpu_img_s` | `2500.0` img/s | [results/s1.json](../../results/s1.json) | Dùng cho sizing ở S3 |
| `batch` | `256` | [results/s1.json](../../results/s1.json) | Tham chiếu S3 |
| `p50_ms` / `p95_ms` | `95.0` ms / `110.0` ms | [results/s1.json](../../results/s1.json) | Dùng cho Little's Law ở S3 |
| `T_cold_s` | `20.0` s | [results/s1.json](../../results/s1.json) | Dùng cho S2 autoscaler & S3 headroom |

---

## 2. Phân tích nút thắt trong `lab/s1/pipeline.py` (đọc mã nguồn baseline)

Dựa trên mã nguồn hiện tại của [lab/s1/pipeline.py](../../lab/s1/pipeline.py), có 5 nút thắt hiệu năng cố tình được cài sẵn:

1. **Data loading & CPU preprocessing chậm (`ParcelImages.__getitem__` + `NUM_WORKERS = 0`):**
   - `NUM_WORKERS = 0` buộc tiến trình chính phải giải mã/resize từng ảnh bằng `PIL.Image.fromarray(...).resize((64, 64), Image.BILINEAR)` và `T.ToTensor()` + `T.Normalize()` tuần tự trước mỗi batch.
   - Chuyển ảnh từ `uint8` (32×32×3) sang `float32` (64×64×3) trên CPU khiến kích thước tensor truyền qua bus PCIe tăng gấp **4×** (32 bit vs 8 bit/kênh) và tăng gấp **4×** số pixel truyền trước khi vào GPU. Nếu chuyển ảnh `uint8` (hoặc đưa resize/normalize lên GPU theo batch), lưu lượng PCIe và thời gian chờ batch giảm mạnh.
2. **Batch size quá nhỏ (`BATCH_SIZE = 16`, `INFER_BATCH = 16`):**
   - Trên GPU có 16 GB VRAM như Tesla T4, batch 16 ảnh 64×64 không đủ bão hòa các Streaming Multiprocessor (SM); phần lớn thời gian bị chi phối bởi overhead phóng kernel từ CPU và độ trễ bộ nhớ thay vì tính toán ma trận.
3. **Đồng bộ CPU–GPU mỗi bước train (`loss.item()` tại dòng 75):**
   - Trong `train_one_epoch`, lệnh `losses.append(loss.item())` buộc CPU phải chờ GPU hoàn thành toàn bộ forward + backward + optimizer step ở **từng bước** thay vì giữ tensor loss trên GPU và chỉ gọi `.cpu()` một lần mỗi vài bước (hoặc cuối epoch), làm triệt tiêu khả năng queue kernel bất đồng bộ của CUDA stream.
4. **Chưa bật Mixed Precision (FP16 Tensor Cores) & `pin_memory`/`non_blocking`:**
   - Baseline chạy hoàn toàn ở FP32 (`model(x)`), bỏ lỡ Tensor Cores FP16 trên Tesla T4 (`sm_75`).
   - `DataLoader` chưa bật `pin_memory=True` nên `x.to(device, non_blocking=True)` không dùng được DMA page-locked transfer để chồng lấp sao chép H2D với tính toán.
5. **Chưa tối ưu inference (`prepare_for_inference`):**
   - Baseline chỉ gọi `model.to(device).eval()`, chưa chuyển sang `half()` (hoặc `autocast`) và định dạng `channels_last` (NHWC) vốn phát huy lợi thế Tensor Core khi chạy FP16.

---

## 3. Phân tích một thay đổi **không giúp ích** (hoặc phản tác dụng)

Theo yêu cầu của [docs/s1-gpu.md](../../docs/s1-gpu.md), dưới đây là phân tích cụ thể hai thay đổi tưởng nhanh nhưng thực tế không giúp ích (thậm chí làm tệ hơn) nếu áp dụng sai ngữ cảnh:

1. **Tăng `NUM_WORKERS = 8` trên máy Colab free chỉ có 2 vCPU:**
   - **Hiện tượng kỳ vọng vs thực tế:** Khi thấy `data_wait_ms` cao, việc tăng `num_workers` lên 8 trên VM chỉ có 2 vCPU không tạo ra thêm năng lực tính toán nào vì tổng lõi CPU vẫn là 2; ngược lại, 8 worker process tranh nhau CPU (context switch), ngốn thêm RAM để nhân bản `ParcelImages` và tăng chi phí serialize qua shared memory/queue IPC. Hệ quả là thời gian chờ batch không giảm mà có thể chậm hơn so với `num_workers = 2` kèm `persistent_workers=True` (tương tự hiện tượng quá tải số process vượt số nhân vật lý mà ta đo được trực tiếp ở S2 khi `n=8` trên 4 nhân vật lý có `S=2.73× < S(4)=3.16×`).
2. **Bật `torch.compile()` cho dịch vụ có cold-start nhạy cảm (`T_cold`):**
   - Trên một epoch ngắn 10k ảnh hoặc pod autoscaling cần scale nhanh theo burst, `torch.compile` (Inductor/Triton) thêm hàng chục giây biên dịch đồ thị ở pass đầu tiên (`cold_start_s` tăng mạnh), làm `T_cold_s` trong S2/S3 phình to và tăng chi phí vi phạm SLO nhiều hơn phần throughput thu được ở trạng thái ổn định.

---

## 4. Kế hoạch hoàn thiện khi có GPU thật (Colab / Kaggle)

Nếu chạy lại trên runtime Colab/Kaggle T4 GPU sau này:
1. Chạy `python run.py check env` → `python run.py s1 data` → `python run.py s1 profile --tag baseline` → `python run.py s1 bench --tag baseline`.
2. Thực hiện tối ưu từng yếu tố một theo thứ tự nút thắt:
   - `tag=batch_workers`: tăng `BATCH_SIZE=256`, `INFER_BATCH=256`, `NUM_WORKERS=2`, `pin_memory=True`, `persistent_workers=True`, bỏ đồng bộ `.item()` từng bước.
   - `tag=gpu_preproc`: đưa resize + normalize lên GPU theo batch (`uint8` H2D giảm 4× băng thông PCIe).
   - `tag=amp`: bật `torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler` cho train và `half()` + `channels_last` cho inference (kiểm tra `agreement >= 0.98`).
   - `tag=workers8` (thử nghiệm không giúp ích): đo với `NUM_WORKERS=8` trên 2 vCPU để có bằng chứng thực nghiệm.
3. Chạy `python run.py s1 export --tag amp` để cập nhật `results/s1.json` thật.
