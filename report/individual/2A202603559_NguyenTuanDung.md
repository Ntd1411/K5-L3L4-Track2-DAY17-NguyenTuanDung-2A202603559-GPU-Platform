# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- **Họ và tên:** Nguyễn Tuấn Dũng
- **MSSV:** `2A202603559` ([submission/student.txt](../../submission/student.txt))
- **Lớp:** K5 · dùng chung L3/L4 · Track 2 · Day 17
- **Email:** dungnguyentuan080@gmail.com
- **Link repo bài nộp:** https://github.com/Ntd1411/K5-L3L4-Track2-DAY17-NguyenTuanDung-2A202603559-GPU-Platform
- **Ngày học Day17 theo lịch lớp:** Day 17 (theo lịch LMS lớp K5 Track 2)
- **Môi trường S1 và laptop S2:** Laptop Linux `7.3.4-1-cachyos` (`x86_64`, 8 logical CPUs / 4 physical cores, Python `3.13.18` trong `.venv`), GPU trên máy là Intel UHD Graphics 620 + AMD Topaz XT (không có NVIDIA CUDA / AMD ROCm được PyTorch nhận diện). Xem [results/local.json](../../results/local.json).
- **Nguồn S1:** Dùng **fixture dự phòng** từ [fixtures/s1_example.json](../../fixtures/s1_example.json) sao chép nguyên trạng sang [results/s1.json](../../results/s1.json) (`valid: false`, `gpu: "Tesla T4 (placeholder)"`, `X_gpu_img_s: 2500.0`, `T_cold_s: 20.0`) theo đúng hướng dẫn [docs/setup.md](../../docs/setup.md) §4, do máy thực hành không có CUDA/ROCm GPU. Không tự sửa số đo hoặc giả lập kết quả GPU.

---

## 2. Tóm tắt cách làm

1. **CP1 (Chuẩn bị):** Thiết lập `.venv`, ghi MSSV `2A202603559`, chạy `python run.py check local` (đạt `py_ok: true`, `spawn_ok: true`, `io_ok: true`, `suggested_n_workers: 8`), sao chép nguyên trạng fixture S1 sang `results/s1.json` (commit `c85cf03`).
2. **S1 (GPU Stack & Phân tích nút thắt):** Khảo sát chuỗi stack NVIDIA Tesla T4 (`sm_75`) vs môi trường local và phân tích 5 nút thắt cố ý trong [lab/s1/pipeline.py](../../lab/s1/pipeline.py) (DataLoader `NUM_WORKERS=0` + resize CPU, batch 16 nhỏ, đồng bộ `loss.item()` mỗi bước, chưa dùng AMP FP16 và `pin_memory`), đồng thời giữ nguyên code baseline để sẵn sàng đo trên Colab/Kaggle khi có GPU (commit `007756b`).
3. **S2 (Cụm Worker & Autoscaler):** Lưu và commit dự đoán [predictions.yaml](../../submission/s2/predictions.yaml) với `n_workers: 8` **trước khi đo** (commit `5b2a82b`). Sửa lỗi `demo_spawn.py`, `executors.py` (`run_processes` + `run_async`), `shard.py` và cài đặt `policy_queue` (commit `79ccfa1`), sau đó chạy đủ `matrix`, `scale`, `shard`, `autoscale`, `export` (commit `462aaf1`).
4. **S3 (Thiết kế Scale 100×):** Thiết kế hệ thống **LogiX-VN Parcel Visual Classification & Sorting** mở rộng từ 40 req/s lên 4,000 req/s (3 tầng: `preprocess-gateway`, `vision-inference`, `routing-dispatch`), gắn trực tiếp số liệu S1/S2 và viết 3 manifest Kubernetes (commit `d6ed604`).

---

## 3. Kết quả và bằng chứng

### S1 — GPU (dùng fixture dự phòng)

- [STACK.md](../../submission/s1/STACK.md): Chuỗi stack từ phần cứng `sm_75` đến `pipeline.py`, giải thích lỗi lệch driver–CUDA runtime (`cudaErrorInsufficientDriver` ở tầng Driver API) và lỗi ảnh biên dịch `sm_90` chạy trên `sm_75` (`no kernel image is available for execution on the device`).
- [OPTIMISE.md](../../submission/s1/OPTIMISE.md): Khai báo minh bạch dùng fixture [fixtures/s1_example.json](../../fixtures/s1_example.json) → [results/s1.json](../../results/s1.json) (`X_gpu_img_s = 2500.0`, `p95_ms = 110.0`, `T_cold_s = 20.0`, `valid: false`); phân tích nút thắt trong `pipeline.py` và hai thay đổi không giúp ích (`NUM_WORKERS=8` trên VM 2 vCPU; `torch.compile` làm tăng `T_cold_s`).
- *Lưu ý:* Không có `results/env.json` hay `results/s1/bench_*.json` vì chưa chạy trên GPU thật (điểm script S1 = `0/25` theo rubric).

### S2 — Cụm worker

- **Dự đoán trước đo:** [submission/s2/predictions.yaml](../../submission/s2/predictions.yaml) (commit `5b2a82b`, timestamp trước `matrix.json`).
- **Phân tích tổng hợp:** [submission/s2/FINDINGS.md](../../submission/s2/FINDINGS.md) và [results/s2.json](../../results/s2.json).
- **Bằng chứng chi tiết:**
  - `spawn`: [lab/s2/demo_spawn.py](../../lab/s2/demo_spawn.py) chạy sạch với `mp.set_start_method("spawn", force=True)`.
  - `matrix` (12/12 ô): [results/s2/matrix.json](../../results/s2/matrix.json) (`W1`: threads `0.99×`, processes `2.56×`, async `0.99×`; `W2`: threads `4.34×`, processes `3.40×`, async `1.00×`; `W3`: threads `7.71×`, processes `5.55×`, async `7.49×`).
  - `scale` W1 & Amdahl: [results/s2/scale_w1_processes.json](../../results/s2/scale_w1_processes.json) (`n=1: 2.93s`, `n=2: 1.50s (1.95×)`, `n=4: 0.93s (3.16×)`, `n=8: 1.07s (2.73×)`), phần tuần tự Amdahl $s = 0.1689$ (trên $n \in \{2,4,8\}$) hoặc $s = 0.0687$ (trên vùng 4 nhân vật lý $n \in \{2,4\}$).
  - `shard`: [lab/s2/shard.py](../../lab/s2/shard.py) & [results/s2/shard.json](../../results/s2/shard.json) — 6,000 kiện hàng xử lý đúng 1 lần (`duplicates = 0`, `missing = 0`, `imbalance = 1.02×`).
  - `autoscale` (`seed = 1272`, `T_cold = 20.0s`): [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json) (`p95 = 141.0s`, `cost = 25,458.8`, `scale_changes = 0`) vs. [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json) (`p95 = 14.0s`, `cost = 2,691.4`, `scale_changes = 9` — rẻ hơn **9.46×**).

### S3 — Thiết kế scale

- **Ứng dụng chọn:** LogiX-VN Parcel Visual Classification & Sorting (`4,000 req/s` peak, `SLO p95 = 200 ms`).
- **Thông số & Công thức:** [submission/s3/design.yaml](../../submission/s3/design.yaml).
- **Tài liệu trả lời đủ 8 câu hỏi:** [submission/s3/DESIGN.md](../../submission/s3/DESIGN.md) (`run.py s3 check` đạt **22/22**).
- **Manifests (3 file):**
  - [01-vision-inference.yaml](../../submission/s3/manifests/01-vision-inference.yaml) (`Deployment` với `nvidia.com/gpu: 1`, `startupProbe`, `readinessProbe` `/readyz`)
  - [02-vision-autoscaling.yaml](../../submission/s3/manifests/02-vision-autoscaling.yaml) (KEDA `ScaledObject` theo `queue_depth` + `cron` làm ấm ca tối + `PodDisruptionBudget`)
  - [03-preprocess-gateway.yaml](../../submission/s3/manifests/03-preprocess-gateway.yaml) (`Deployment`, `Service`, `HPA` theo CPU)

---

## 4. Quyết định kỹ thuật

1. **Dùng `asyncio` / threads cho tầng IO và `queue_depth` thay cho HPA CPU (commit `79ccfa1`):**
   - Trong [results/s2/matrix.json](../../results/s2/matrix.json), tác vụ IO `W3` (60 ms) đạt **7.49×** với `asyncio` và **7.71×** với `threads`, nhưng chỉ tiêu tốn **15% CPU** khi bận 100% ([sim.py](../../lab/s2/sim.py)). Vì thế ở S3, tầng `routing-dispatch` dùng `asyncio` và `vision-inference` / `routing-dispatch` đều scale theo `queue_depth` thay vì CPU.
2. **Sửa sharding bằng full ID + `hashlib.blake2b` thay cho prefix + `hash()`:**
   - Giải quyết triệt để hai lỗi độc lập: lệch tải theo kho `"HCM"` (45%) và `PYTHONHASHSEED` ngẫu nhiên giữa các process `spawn`, đưa imbalance về **1.02×** với 0 mất/0 trùng.
3. **Con số sẵn sàng bảo vệ trong vấn đáp 2 phút:**
   - **Con số:** `replicas_peak = 3` GPU Tesla T4 ở tầng `vision-inference` (trong [design.yaml](../../submission/s3/design.yaml)).
   - **Nguồn & đơn vị:** Tính từ $\lceil \lambda_{\text{peak}} \cdot \text{share} / (X_{\text{gpu}} \cdot \rho) \rceil = \lceil 4000 \times 1.0 / (2500 \times 0.7) \rceil = \lceil 2.29 \rceil = 3$ replica (đơn vị: pod/GPU), với $\lambda_{\text{peak}} = 4,000\text{ img/s}$, $X_{\text{gpu}} = 2,500\text{ img/s}$ từ [results/s1.json](../../results/s1.json), hệ số sử dụng mục tiêu $\rho = 0.7$.
   - **Khi điều kiện đầu vào đổi:** Nếu độ trễ mỗi tầng vẫn giữ $\le 185\text{ ms}$ nhưng $T_{\text{cold}} = 20\text{ s}$ không đổi mà $\lambda_{\text{peak}}$ tăng gấp đôi lên $8,000\text{ img/s}$, số replica tối thiểu lên $\lceil 8000 / 1750 \rceil = 5$ GPU và headroom cần hấp thụ khi spike tăng lên $\lambda \cdot T_{\text{cold}} = 160,000$ khung hình. Ngược lại, nếu dùng TensorRT INT8 tăng $X_{\text{gpu}}$ lên $4,500\text{ img/s}$, số GPU peak ở 4,000 req/s giảm từ 3 xuống $\lceil 4000 / (4500 \times 0.7) \rceil = 2$ GPU.

---

## 5. Khó khăn và cách xử lý

- **Không có CUDA/ROCm GPU cục bộ:** Máy chạy Intel UHD 620 + AMD Topaz XT nên không chạy được `run.py check env` hoặc `run.py s1 bench` trên GPU thật. Đã xử lý đúng quy định tại [docs/setup.md](../../docs/setup.md) §4 bằng cách sao chép nguyên vẹn `fixtures/s1_example.json` sang `results/s1.json`, khai báo rõ `valid: false` trong toàn bộ hồ sơ S1/S3 và giữ `lab/s1/pipeline.py` ở trạng thái gốc để có thể chạy bổ sung trên Colab nếu cần.
- **Hiện tượng giảm hiệu suất khi `n=8` trên laptop 4 nhân vật lý:** Trong `s2 scale --w w1 --mode processes --ns 1,2,4,8`, `n=4` đạt `3.16×` (0.93s) nhưng `n=8` chậm lại thành `2.73×` (1.07s). Quan sát thực nghiệm cho thấy 8 process CPU-bound trên CPU 4 nhân vật lý (8 luồng SMT) gây tranh chấp tài nguyên thực thi và tăng chi phí `spawn`.

---

## 6. Tự đánh giá

- **Đối chiếu Checkpoint:**
  - CP1: Đạt phần laptop (`results/local.json`, `submission/student.txt`), phần GPU dùng fixture dự phòng.
  - CP2 (S1): Hoàn thành tài liệu `STACK.md` và `OPTIMISE.md`, chưa có số đo GPU thật.
  - CP3–CP4 (S2): Đạt **30/30** điểm script công khai (`predictions` lưu trước matrix, `12/12` ô matrix, `demo_spawn` sạch, `shard` 0 mất/0 trùng `1.02×`, `policy_queue` đạt 8/8 trên toàn bộ seed công khai với tỷ lệ `0.61×–0.97×` so với reference cost, có đường scaling W1).
  - CP5 (S3): Đạt **12/12** điểm script công khai (`22/22` kiểm tra `s3 check`), đủ 8 câu hỏi và 3 manifest hợp lệ.
- **Kết quả tự kiểm (`python run.py grade`):** **42/67** điểm script công khai (trong đó `0/25` tại S1 do dùng fixture dự phòng, `30/30` tại S2, `12/12` tại S3); không có bất kỳ cảnh báo sửa đổi `FROZEN`. Phần điểm **J (33 điểm)** và vấn đáp 2 phút do TA chấm riêng.
- **Sử dụng công cụ AI:** Có sử dụng trợ lý AI (Antigravity) trong quá trình kiểm tra cấu trúc repo, rà soát cú pháp `spawn`/`asyncio`/sharding/autoscaler, và kiểm thử tính nhất quán YAML/công thức. Mọi kết quả đo S2 (`matrix`, `scale`, `shard`, `autoscale`), kiểm thử seed ẩn và kiểm tra `s3 check` / `grade` đều được chạy thực tế trên máy cá nhân và đối chiếu trực tiếp từ output lệnh.

---

## 7. Tài liệu tham khảo

- Tài liệu hướng dẫn và mã nguồn khóa của đề bài: [README.md](../../README.md), [docs/s1-gpu.md](../../docs/s1-gpu.md), [docs/s2-cluster.md](../../docs/s2-cluster.md), [docs/s3-design.md](../../docs/s3-design.md).
- Tài liệu Python chuẩn (`multiprocessing` spawn context, `asyncio.Semaphore`, `hashlib.blake2b`): https://docs.python.org/3/library/
- Tài liệu Kubernetes Probes & KEDA ScaledObject (Prometheus / Cron triggers): https://keda.sh/docs/
