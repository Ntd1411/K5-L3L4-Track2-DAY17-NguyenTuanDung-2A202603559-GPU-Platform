# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- **Họ và tên:** Nguyễn Tuấn Dũng
- **MSSV:** `2A202603559` ([submission/student.txt](../../submission/student.txt))
- **Lớp:** K5 · dùng chung L3/L4 · Track 2 · Day 17
- **Email:** dungnguyentuan080@gmail.com
- **Link repo bài nộp:** https://github.com/Ntd1411/K5-L3L4-Track2-DAY17-NguyenTuanDung-2A202603559-GPU-Platform
- **Ngày học Day17 theo lịch lớp:** Day 17 (theo lịch LMS lớp K5 Track 2)
- **Môi trường S1 (GPU):** Google Colab (`Linux 6.6.159+`, `x86_64`, 2 vCPU, Python `3.13.16`), GPU **NVIDIA Tesla T4 (`15,360 MiB`, `sm_75`)**, Driver `580.82.07`, CUDA `13.0`, cuDNN `92800`, PyTorch `2.14.1+cu130` ([results/env.json](../../results/env.json)).
- **Môi trường S2/S3 (laptop):** Laptop Linux `7.3.4-1-cachyos` (`x86_64`, 8 logical CPUs / 4 physical cores, Python `3.13.18` trong `.venv`) ([results/local.json](../../results/local.json)).
- **Nguồn S1:** Số đo thực tế trên **GPU Tesla T4 thật** (`valid: true`), không dùng fixture dự phòng.

---

## 2. Tóm tắt cách làm

1. **CP1 (Chuẩn bị):** Thiết lập `.venv`, ghi MSSV `2A202603559`, kiểm tra môi trường laptop (`run.py check local`) và môi trường GPU Colab (`run.py check env`).
2. **S1 (GPU Profiling & Tối ưu):** Profile baseline trên Tesla T4 (`data_wait = 5.92 ms`, `compute = 17.95 ms`), tối ưu từng bước qua 4 lượt độc lập (`batch_io` → `gpu_preproc` → `amp` → thử nghiệm không giúp ích `workers8`), đạt **25,697.8 img/s** inference (**13.66×** baseline, `agreement = 0.996`) và **2,465.6 img/s** train (**3.13×**), giữ code và commit khớp SHA cho từng tag (`ec9b987` → `5732bca`).
3. **S2 (Cụm Worker & Autoscaler):** Lưu và commit dự đoán [predictions.yaml](../../submission/s2/predictions.yaml) với `n_workers: 8` **trước khi đo** (`5b2a82b`). Sửa `demo_spawn.py`, `executors.py` (`run_processes` + `run_async`), `shard.py` và cài đặt `policy_queue` (`79ccfa1`), sau đó đo `matrix`, `scale`, `shard` (`462aaf1`) và chạy lại `autoscale` với `T_cold_s = 0.41 s` thật (`37f89cd`).
4. **S3 (Thiết kế Scale 100×):** Thiết kế hệ thống **LogiX-VN Parcel Visual Classification & Sorting** cho `40,000 frames/s` peak (`SLO p95 ≤ 200 ms`, 3 tầng: `preprocess-gateway`, `vision-inference`, `routing-dispatch`) gắn trực tiếp số liệu S1/S2 và 3 manifest Kubernetes (`e8abb52`).

---

## 3. Kết quả và bằng chứng

### S1 — GPU thật (Tesla T4)

- **Bằng chứng môi trường & phân tích:** [results/env.json](../../results/env.json), [STACK.md](../../submission/s1/STACK.md), [OPTIMISE.md](../../submission/s1/OPTIMISE.md), [results/s1.json](../../results/s1.json).
- **Profile baseline:** [results/s1/profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json) (`data_wait_ms = 5.92 ms`, `compute_ms = 17.95 ms`).
- **Các tag benchmark & commit tương ứng:**
  - `baseline` (`ec9b987`, [bench_baseline.json](../../results/s1/bench_baseline.json)): train `787.3 img/s`, infer `1,881.2 img/s` (`batch=16`, `p95=3.85ms`, `cold=0.18s`).
  - `batch_io` (`5f14666`, [bench_batch_io.json](../../results/s1/bench_batch_io.json)): train `2,120.9 img/s` (`2.69×`), infer `3,225.8 img/s` (`1.71×`, `batch=256`).
  - `gpu_preproc` (`82637a3`, [bench_gpu_preproc.json](../../results/s1/bench_gpu_preproc.json)): train `2,091.5 img/s` (`2.66×`), infer `12,204.7 img/s` (`6.49×`).
  - **`amp` — exported best** (`9512559`, [bench_amp.json](../../results/s1/bench_amp.json)): train `1,664.1 img/s` (`2.11×`), infer **`25,697.8 img/s` (`13.66×`)**, `p50=6.61 ms`, `p95=8.49 ms`, `cold=0.41 s`, `agreement=0.996`.
  - `workers8` *(thay đổi không giúp ích)* (`88b4c7b`, [bench_workers8.json](../../results/s1/bench_workers8.json)): tăng `NUM_WORKERS=8` trên Colab 2 vCPU làm **infer tụt `-12.4%`** (`25,697.8 → 22,501.6 img/s`) và **cold start tăng `+31.7%`** (`0.41s → 0.54s`), trong khi train đạt `2,465.6 img/s` (`3.13×`).

### S2 — Cụm worker

- **Dự đoán trước đo:** [submission/s2/predictions.yaml](../../submission/s2/predictions.yaml) (commit `5b2a82b`).
- **Phân tích tổng hợp:** [submission/s2/FINDINGS.md](../../submission/s2/FINDINGS.md) và [results/s2.json](../../results/s2.json).
- **Bằng chứng chi tiết:**
  - `spawn`: [lab/s2/demo_spawn.py](../../lab/s2/demo_spawn.py) chạy sạch với `mp.set_start_method("spawn", force=True)`.
  - `matrix` (12/12 ô): [results/s2/matrix.json](../../results/s2/matrix.json) (`W1`: threads `0.99×`, processes `2.56×`, async `0.99×`; `W2`: threads `4.34×`, processes `3.40×`, async `1.00×`; `W3`: threads `7.71×`, processes `5.55×`, async `7.49×`).
  - `scale` W1 & Amdahl: [results/s2/scale_w1_processes.json](../../results/s2/scale_w1_processes.json) (`n=1: 2.93s`, `n=2: 1.50s (1.95×)`, `n=4: 0.93s (3.16×)`, `n=8: 1.07s (2.73×)`), phần tuần tự Amdahl $s = 0.1689$ (trên $n \in \{2,4,8\}$) hoặc $s = 0.0687$ (trên vùng 4 nhân vật lý $n \in \{2,4\}$).
  - `shard`: [lab/s2/shard.py](../../lab/s2/shard.py) & [results/s2/shard.json](../../results/s2/shard.json) — 6,000 kiện xử lý đúng 1 lần (`duplicates = 0`, `missing = 0`, `imbalance = 1.02×`).
  - `autoscale` (`seed = 1272`, `T_cold = 0.41 s` từ `results/s1.json`): [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json) (`p95 = 141.0s`, `cost = 25,458.8`, `scale_changes = 0`) vs. [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json) (`p95 = 1.0s`, `slo_violation = 0.0%`, `cost = 470.0`, `scale_changes = 7` — rẻ hơn **54.17×**).

### S3 — Thiết kế scale

- **Ứng dụng chọn:** LogiX-VN Parcel Visual Classification & Sorting (`40,000 frames/s` peak, `SLO p95 = 200 ms`).
- **Thông số & Công thức:** [submission/s3/design.yaml](../../submission/s3/design.yaml).
- **Tài liệu trả lời đủ 8 câu hỏi:** [submission/s3/DESIGN.md](../../submission/s3/DESIGN.md) (`run.py s3 check` đạt **22/22**).
- **Manifests (3 file):**
  - [01-vision-inference.yaml](../../submission/s3/manifests/01-vision-inference.yaml)
  - [02-vision-autoscaling.yaml](../../submission/s3/manifests/02-vision-autoscaling.yaml)
  - [03-preprocess-gateway.yaml](../../submission/s3/manifests/03-preprocess-gateway.yaml)

---

## 4. Quyết định kỹ thuật

1. **Đẩy resize/normalize `uint8` lên GPU + FP16 `channels_last` (`82637a3`, `9512559`):**
   - Loại bỏ nút thắt PIL/PCIe ở CPU giúp inference tăng từ `3,225.8` → `12,204.7 img/s`, sau đó FP16 Tensor Core + `channels_last` nhân tiếp lên **`25,697.8 img/s`** (`13.66×` baseline).
2. **Dùng `asyncio` / `policy_queue` cho tầng IO và `blake2b` full-ID sharding (`79ccfa1`):**
   - Trong [matrix.json](../../results/s2/matrix.json), `W3` IO đạt `7.49×` với `asyncio` nhưng chỉ ăn `15%` CPU khiến HPA CPU bỏ mặc queue dâng lên 1,173 tác vụ (`p95 = 141.0s`). `policy_queue` giảm `p95` về `1.0s` và `0.61×–0.97×` chi phí tham chiếu trên 6 seed công khai.
3. **Con số sẵn sàng bảo vệ trong vấn đáp 2 phút:**
   - **Con số:** `replicas_peak = 3` GPU Tesla T4 ở tầng `vision-inference` (trong [design.yaml](../../submission/s3/design.yaml)).
   - **Nguồn & đơn vị:** Tính từ $\lceil \lambda_{\text{peak}} \cdot \text{share} / (X_{\text{gpu}} \cdot \rho) \rceil = \lceil 40,000 \times 1.0 / (25,697.75 \times 0.7) \rceil = \lceil 2.22 \rceil = 3$ replica (đơn vị: pod/GPU), với $X_{\text{gpu}} = 25,697.75\text{ img/s}$ đo thực tế tại [results/s1.json](../../results/s1.json) và $\rho = 0.7$.
   - **Khi điều kiện đầu vào đổi:** Nếu $\lambda_{\text{peak}}$ tăng gấp đôi lên $80,000\text{ frames/s}$, số GPU tăng lên $\lceil 80,000 / 17,988.4 \rceil = 5$ GPU; nếu dùng TensorRT INT8 đẩy $X_{\text{gpu}}$ lên $40,000\text{ img/s}$, số GPU ở peak giảm xuống $\lceil 40,000 / 28,000 \rceil = 2$ GPU.

---

## 5. Khó khăn và cách xử lý

- **Treo ở bước tải CIFAR-10 từ `cs.toronto.edu` khi chạy Colab lần đầu:** Đã khắc phục bằng cách tải trước `cifar-10-python.tar.gz` từ Google Cloud Storage mirror rồi chạy `python run.py s1 data` để nén `data/cifar10k.npz` chuẩn.
- **Hiện tượng giảm hiệu năng khi vượt số nhân vật lý/vCPU:** Quan sát thấy ở cả hai phần — trên Colab 2 vCPU (`workers8` làm inference tụt từ `25,697.8 → 22,501.6 img/s`) và trên laptop 4 nhân vật lý (`s2 scale` tại `n=8` tụt từ `3.16×` xuống `2.73×`).

---

## 6. Tự đánh giá

- **Đối chiếu Checkpoint:**
  - CP1: Đạt cả `results/env.json` (Colab T4) và `results/local.json` (laptop).
  - CP2 (S1): **25/25** điểm script công khai (`baseline` hợp lệ trên T4, 4 lượt tối ưu `agreement >= 0.996`, infer speed-up `13.66×` ≥ `3.0×`, train speed-up `3.13×` ≥ `1.8×`, `loss_tail` đều tốt hơn baseline, `s1.json` export hợp lệ, có `STACK.md` và `OPTIMISE.md` giải thích rõ `workers8` không giúp ích).
  - CP3–CP4 (S2): **30/30** điểm script công khai (`predictions` lưu trước matrix, `12/12` matrix, `demo_spawn` sạch, `shard` 0 mất/0 trùng `1.02×`, `policy_queue` 8/8 trên toàn bộ seed công khai, có đường scaling W1 và `FINDINGS.md`).
  - CP5 (S3): **12/12** điểm script công khai (`22/22` kiểm tra `s3 check`, đủ 8 câu hỏi và 3 manifest).
- **Kết quả tự kiểm:** `python run.py status` đạt **14/14**, `python run.py grade` đạt **67/67** điểm script công khai, `sha256sum -c FROZEN.sha256` đạt `OK` 15/15 (không có cảnh báo sửa file khóa). Phần **J (33 điểm)** và vấn đáp 2 phút do TA chấm riêng.
- **Sử dụng công cụ AI:** Có sử dụng trợ lý AI (Antigravity) để cấu trúc notebook chạy Colab T4, rà soát code S1/S2 và kiểm tra tính nhất quán YAML/công thức S3. Toàn bộ số liệu đo GPU T4 (`env.json`, `bench_*.json`, `profile_baseline_summary.json`, `s1.json`) và số liệu CPU laptop (`local.json`, `matrix.json`, `scale`, `shard`, `autoscale`) đều được chạy và kiểm chứng trực tiếp từ output thật.

---

## 7. Tài liệu tham khảo

- Tài liệu và mã nguồn khóa của đề bài: [README.md](../../README.md), [docs/s1-gpu.md](../../docs/s1-gpu.md), [docs/s2-cluster.md](../../docs/s2-cluster.md), [docs/s3-design.md](../../docs/s3-design.md).
- PyTorch AMP & Channels Last Memory Format: https://pytorch.org/docs/stable/amp.html
- Tài liệu Python chuẩn (`multiprocessing` spawn context, `asyncio.Semaphore`, `hashlib.blake2b`): https://docs.python.org/3/library/
- Tài liệu Kubernetes Probes & KEDA ScaledObject: https://keda.sh/docs/
