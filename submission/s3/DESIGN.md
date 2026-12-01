# S3 · Thiết kế Scale Hệ thống Phân loại Ảnh Kiện hàng LogiX-VN (100×)

> **Lưu ý minh bạch về nguồn số liệu:** Phần S1 (`X_gpu_img_s = 2500.0 img/s`, `p95 = 110.0 ms`, `T_cold_s = 20.0 s`) sử dụng dữ liệu từ [results/s1.json](../../results/s1.json) (sao chép từ [fixtures/s1_example.json](../../fixtures/s1_example.json) theo [docs/setup.md](../../docs/setup.md) §4 do máy local không có CUDA/ROCm GPU). Phần S2 (`queue_policy_p95_wait_s = 14.0 s`, `cpu_policy_p95_wait_s = 141.0 s`, hiệu năng `asyncio` & sharding) là số đo thật từ [results/s2.json](../../results/s2.json). Mọi con số dưới đây khớp tuyệt đối với [design.yaml](design.yaml).

---

## 1. Ứng dụng và tải

- **Ứng dụng:** **LogiX-VN Parcel Visual Classification & Sorting** — nhận ảnh chụp 64×64 từ camera băng chuyền tại trạm phân loại, chạy ResNet-18 phân loại kiện hàng vào 10 nhóm, sau đó gọi dịch vụ định tuyến kho (WMS/PLC) để kích hoạt cần gạt máng trượt.
- **Đường đi của một request:**
  `Camera băng chuyền` → **`preprocess-gateway`** (nhận ảnh `uint8`, kiểm tra metadata/shard theo ID kiện hàng, gom batch) → **`vision-inference`** (GPU ResNet-18 FP16 batching) → **`routing-dispatch`** (gọi API WMS/PLC ghi nhận máng trượt) → `PLC băng chuyền`.
- **Giả định tải & lý do:**
  - Nguyên mẫu 1 trạm trên máy đơn phục vụ **40 parcels/s** (~3.45M kiện/ngày).
  - Mở rộng **100×** phục vụ **20 trung tâm phân loại vùng**, mỗi trung tâm vận hành 5 băng chuyền cao tốc (tối đa 40 kiện/s/băng chuyền = 200 kiện/s/trạm) ⇒ **`peak_rps (λ_peak) = 4,000 req/s`**.
  - Cao điểm rơi vào khung giờ đóng hàng flash-sale (18:00–22:00); tải trung bình cả ngày 24h là **1,000 req/s** ⇒ **`peak_to_avg = 4.0`**.
  - Khoảng cách vật lý từ cổng camera tới cần gạt đầu tiên trên băng chuyền tốc độ 2 m/s cho phép tổng thời gian xử lý đầu-cuối **`SLO p95 ≤ 200 ms`**.
  - *Kịch bản nếu giả định sai:* Nếu mùa mega-sale (11.11 / Tết) tải vượt ngưỡng lên 6,000 req/s, `vision-inference` cho phép scale tối đa `maxReplicaCount: 6` trong KEDA và áp dụng cơ chế shed khung hình kiểm tra hậu kiểm (audit frames) để giữ SLO cho khung hình kích hoạt cần gạt.

---

## 2. Nút thắt nằm ở đâu, và biết bằng cách nào?

1. **Tầng `preprocess-gateway` — CPU-bound (giải mã/validate & batching nhẹ):**
   - **Dẫn chứng từ S1 & S2:** Phân tích S1 ([OPTIMISE.md](../s1/OPTIMISE.md)) chỉ ra resize/normalize bằng PIL trên CPU và chuyển `float32` qua PCIe làm nghẽn CPU; do đó gateway chỉ xử lý decode/validate `uint8` nhẹ rồi đẩy resize/normalize sang GPU theo batch. Ở S2 ([matrix.json](../../results/s2/matrix.json)), tác vụ C-extension (`w2_checksum`) scale tốt theo nhân (`4.34×` với threads), trong khi pure Python (`w1`) bị GIL khóa (`0.99×`) và `processes` chịu định luật Amdahl $s \approx 16.9\%$. Vì vậy gateway chạy nhiều worker/pod CPU độc lập và hạn chế logic Python nặng.
   - **Sharding dữ liệu:** Nếu định tuyến theo tiền tố kho (`"HCM"` = 45% lưu lượng ở S2 [shard.json](../../results/s2/shard.json)) sẽ gây lệch tải nghiêm trọng; dùng hash tất định trên toàn bộ `parcel_id` giúp cân bằng `1.02×`.
2. **Tầng `vision-inference` — GPU-bound:**
   - **Dẫn chứng từ S1 ([results/s1.json](../../results/s1.json)):** 1 GPU Tesla T4 đạt `X_gpu = 2,500 img/s` ở `batch = 256` với `p95 = 110.0 ms` và `T_cold = 20.0 s`. Tại 4,000 req/s, đây là tầng đắt nhất và có `T_cold` dài nhất (20 s), quyết định headroom hệ thống.
3. **Tầng `routing-dispatch` — IO-bound:**
   - **Dẫn chứng từ S2 ([matrix.json](../../results/s2/matrix.json) & [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json)):** Một lời gọi mạng 60 ms (`W3`) khiến CPU chỉ bận ~15% (`CPU_PER_BUSY = 0.15`), nên HPA theo CPU hoàn toàn mù (`p95 wait = 141.0 s`, vi phạm 94.3%). Ngược lại, dùng `asyncio` (`7.49×` với `n=8` trên 1 thread) và scale theo độ sâu hàng đợi (`policy_queue`, `p95 wait = 14.0 s`, chi phí giảm `9.46×`) giải quyết triệt để nút thắt IO.

---

## 3. Sizing (đối chiếu `design.yaml`)

Công thức chuẩn:
$$\text{replicas\_peak} = \left\lceil \frac{\lambda \cdot \text{share}}{X \cdot \rho} \right\rceil, \qquad L = \lambda_{\text{tier}} \cdot W$$

| Tầng | Bound | $\lambda \cdot \text{share}$ | $X$ (req/s) | $\rho$ | `replicas_peak` | `replicas_min` | $W$ (s) | In-flight $L = \lambda W$ | $T_{\text{cold}}$ (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `preprocess-gateway` | CPU | 4,000 | 500 | 0.70 | $\lceil 4000 / 350 \rceil = \mathbf{12}$ | 3 | 0.015 | **60.0** | 5.0 |
| `vision-inference` | GPU (T4) | 4,000 | **2,500** | 0.70 | $\lceil 4000 / 1750 \rceil = \mathbf{3}$ | 1 | **0.110** | **440.0** | **20.0** |
| `routing-dispatch` | IO | 4,000 | 800 | 0.70 | $\lceil 4000 / 560 \rceil = \mathbf{8}$ | 2 | 0.060 | **240.0** | 6.0 |

- **Kiểm tra tổng độ trễ SLO p95:** $15\text{ ms} + 110\text{ ms} + 60\text{ ms} = \mathbf{185\text{ ms}} < 200\text{ ms}$ (còn biên 15 ms cho mạng nội bộ cụm).
- **Headroom cho Cold Start GPU:**
  $$\text{Headroom} = \lambda_{\text{peak}} \cdot T_{\text{cold}} = 4,000 \times 20.0 = \mathbf{80,000\text{ frames}}$$
  Nếu tải nhảy đột ngột từ 1,000 lên 4,000 req/s khi chỉ có 1 GPU (`2,500 req/s`), hàng đợi tích lũy $(4,000 - 2,500) \times 20 = 30,000$ khung hình trong 20s chờ pod mới — vượt xa SLO 200 ms. Vì vậy kiến trúc kết hợp **scale chủ động theo lịch ca 17:45 (`Cron` lên tối thiểu 2 GPU trước giờ cao điểm 18:00)** và **scale theo `queue_depth`** để không bị bất ngờ bởi `T_cold = 20s`.

---

## 4. Kiến trúc hệ thống

```mermaid
flowchart LR
  Cam["20 Regional Hubs<br/>(4,000 req/s peak)"] --> GW["preprocess-gateway<br/>(Deployment · 3..12 pods)<br/>scale: CPU 70%"]
  GW -->|"uint8 batch + NATS/Redis Queue"| GPU["vision-inference<br/>(InferenceService · 1..3 T4 GPUs)<br/>scale: KEDA queue_depth + Cron"]
  GPU -->|"class_id + confidence"| IO["routing-dispatch<br/>(Deployment · 2..8 asyncio pods)<br/>scale: queue_depth (NOT CPU!)"]
  IO -->|"60 ms REST/gRPC"| WMS["WMS & Conveyor PLC"]
  Prom["Prometheus + DCGM"] -. "queue_depth, latency" .-> KEDA["KEDA / HPA"]
  KEDA -.-> GPU
  KEDA -.-> IO
```

- **Tại sao KHÔNG scale `vision-inference` và `routing-dispatch` theo CPU?**
  Như đã chứng minh ở S2 ([autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json)), dịch vụ IO-bound chỉ đạt ~15% CPU khi bão hòa, còn pod GPU chạy kernel trên CUDA nên CPU host cũng thấp dù hàng đợi GPU đang đầy. Nếu dùng HPA CPU mặc định, autoscaler sẽ giữ nguyên 1 replica và làm p95 tăng vọt lên hàng chục/trăm giây (`141.0 s` trong mô phỏng S2 vs `14.0 s` của `policy_queue`).

---

## 5. Chiến lược GPU & Chia sẻ tài nguyên

- **Loại & số lượng GPU:** **NVIDIA Tesla T4 (`sm_75`, 16 GB GDDR6)** — **1 GPU/replica**, tối thiểu **1** GPU (ban đêm), cao điểm **3** GPU (với `maxReplicaCount: 6` dự phòng).
- **Chế độ chia sẻ (`dedicated`):** Chọn **1 GPU chuyên dụng (`nvidia.com/gpu: 1`)** cho mỗi pod `vision-inference` vì:
  - T4 không hỗ trợ MIG phần cứng (MIG chỉ có từ Ampere A100/H100).
  - Ở `batch = 256`, mô hình đã đạt 70% công suất bão hòa (`1,750 / 2,500 img/s` mỗi GPU) và SLO rất gắt (`p95 = 110 ms` trên tổng `200 ms`). Dùng time-slicing hoặc MPS chia sẻ GPU với workload khác sẽ gây nhiễu đuôi latency (tail-latency jitter), dễ làm kiện hàng chạy qua khỏi cần gạt.
- **Đa nhóm & Quota (Kueue):** Trong cụm GPU dùng chung của công ty (nhiều team: Sorting Production, Model Training/Retrain, BI Analytics):
  - Phân bổ bằng **Kueue `ClusterQueue` / `LocalQueue`**: `logix-sorting` (team Production) được cấp **3 T4 guaranteed quota** với `PreemptionPolicy: PreemptLowerPriority` (`priorityClassName: production-critical`), có thể mượn tối đa thêm 3 GPU rỗi từ cụm Training khi mega-sale; các job training/batch của team R&D chạy ở `BestEffort` và tự nhường GPU khi Production cần.

---

## 6. Manifest Kubernetes (`submission/s3/manifests/`)

1. [01-vision-inference.yaml](manifests/01-vision-inference.yaml): `Deployment` cho `vision-inference` với `nvidia.com/gpu: 1` (số nguyên), `startupProbe` bảo vệ 20s cold start, `readinessProbe` chỉ pass khi `/readyz` xác nhận đã load ResNet-18 và warmup FP16 xong, cùng `Service`.
2. [02-vision-autoscaling.yaml](manifests/02-vision-autoscaling.yaml): KEDA `ScaledObject` scale theo `vision_queue_depth` (Prometheus query) kết hợp `cron` trigger làm ấm 2 replica lúc 17:45 trước ca flash-sale 18:00, kèm `stabilizationWindowSeconds: 45` khi scale-down (tránh trả lại `T_cold = 20s`), và `PodDisruptionBudget` (`minAvailable: 1`).
3. [03-preprocess-gateway.yaml](manifests/03-preprocess-gateway.yaml): `Deployment`, `Service` và `HorizontalPodAutoscaler` (CPU 70%) cho `preprocess-gateway`.

---

## 7. Khi hệ thống hỏng (4 tình huống đặc thù)

| Tình huống hỏng cụ thể | Dấu hiệu phát hiện (Metric) | Phản ứng & Giảm thiểu tác động |
|---|---|---|
| **1. Burst băng chuyền đầu ca flash-sale vượt headroom `80,000` frames (`λ·T_cold`)** | `logix_vision_queue_waiting_frames > 500` hoặc queue wait p95 > `120 ms` trong 2 chu kỳ 5s | Cron KEDA tự bật sẵn 2 GPU lúc 17:45; bật dynamic batching tối đa `256` và tạm bỏ qua khung hình audit chất lượng phụ. |
| **2. Camera mờ/che khuất tạo bão confidence thấp (`< 0.65`)** | Tỷ lệ dự đoán `confidence < 0.65` > `8%` trong 1 phút tại một `hub_id/lane_id` cụ thể | Chuyển tự động lane đó sang máng kiểm tra thủ công (default manual chute) và cảnh báo kỹ thuật viên trạm vệ sinh ống kính, không để retry làm nghẽn batch GPU. |
| **3. Dịch vụ WMS/PLC bên ngoài chậm (> 300 ms, nghẽn IO)** | `routing-dispatch` p95 latency > `120 ms` hoặc pool kết nối > `85%` trong khi CPU pod vẫn `< 25%` | `asyncio` đặt timeout cứng `80 ms`; quá hạn sẽ định tuyến theo bảng phân vùng dự phòng cục bộ tại trạm và ghi bất đồng bộ về WMS sau để không vỡ SLO `200 ms`. |
| **4. Pod GPU OOM hoặc lỗi phần cứng CUDA Xid mất 1/3 công suất cao điểm** | `readinessProbe /readyz` thất bại hoặc `DCGM_FI_DEV_XID_ERRORS > 0` | Kubernetes cắt pod khỏi Service ngay lập tức; 2 GPU còn lại gánh 4,000 req/s ở mức ~80% tải (vẫn < 5,000 img/s trần) trong khi Kueue cấp node T4 dự phòng. |

---

## 8. Chi phí & Phương án rẻ hơn

### Chi phí phương án thiết kế chính (On-Demand Tesla T4)
- **Đơn giá tham chiếu:** AWS `g4dn.xlarge` (1× T4, 4 vCPU, 16 GB RAM) = **`$0.526 / GPU-giờ`**.
- **GPU-giờ/ngày tối thiểu (1 replica × 24h):** **`24.0 GPU-h/ngày`** (`$12.62/ngày`).
- **GPU-giờ/ngày trần peak (3 replicas × 24h):** **`72.0 GPU-h/ngày`** (`$37.87/ngày`).
- **Thực tế theo đường tải trong ngày (`peak_to_avg = 4.0`):** 4h cao điểm (3 GPU) + 8h trung bình (2 GPU) + 12h thấp điểm (1 GPU) = **40 GPU-h/ngày** (`$21.04/ngày` tiền GPU). Cộng thêm tầng CPU (`preprocess-gateway` + `routing-dispatch`, trung bình ~`$18.00/ngày`), tổng chi phí hạ tầng đạt **~$39.04/ngày**.
- **Lưu lượng trung bình ngày:** $1,000 \text{ req/s} \times 86,400 \text{ s} = 86.4\text{M requests/ngày}$.
- **Chi phí / 1,000 requests:**
  $$\frac{\$39.04}{86,400} \approx \mathbf{\$0.00045 \text{ / 1,000 requests}} \quad (\text{riêng GPU là } \$0.00024 / 1\text{k req})$$

### Phương án rẻ hơn & Cái giá phải trả (kèm điểm hòa vốn)
- **Phương án thay thế:** Chuyển model ResNet-18 sang **TensorRT INT8** + chạy **Spot T4 GPU** (`~$0.16/GPU-h`, rẻ hơn 70%) cho 2 replica scale thêm, chỉ giữ **1 On-Demand GPU** làm nền (`replicas_min = 1`).
  - *Lợi ích:* TensorRT INT8 trên T4 có thể đẩy throughput từ 2,500 lên ~4,500 img/s (giảm từ 3 xuống 2 GPU ở peak) và Spot giảm ~70% đơn giá cho GPU burst ⇒ chi phí GPU giảm từ `$21.04/ngày` xuống còn **`~$8.8/ngày`** (tổng chi phí giảm ~31%).
  - *Cái giá phải trả:*
    1. **Rủi ro thu hồi Spot (Spot interruption):** mất đột ngột replica GPU khi cloud đòi lại node, phải chịu **20s `T_cold`** khởi động node thay thế.
    2. **Rủi ro độ chính xác INT8:** cần tập calibration đại diện cho mọi ánh sáng trạm kho; nếu mất `> 2%` agreement so với FP32 sẽ tăng tỷ lệ phân loại nhầm kiện hàng.
    3. **Công sức vận hành:** thêm pipeline build TensorRT engine theo đúng kiến trúc GPU (`sm_75`) và fallback sang On-Demand khi Spot hết capacity.
  - **Điểm hòa vốn:** Nếu chi phí kỹ thuật để vận hành/hiệu chuẩn TensorRT INT8 + xử lý Spot fallback tốn khoảng ~12 giờ kỹ sư/tháng (~$300/tháng) mà chỉ tiết kiệm ~$12.2/ngày (~$366/tháng) ở quy mô 3 GPU, phương án tối ưu hóa cực đoan này gần như chỉ **hòa vốn khi hệ thống lớn hơn ≥ 4–5 GPU trung bình** (~> 1.500–2.000 req/s trung bình hoặc nhiều cụm regional tách rời). Ở quy mô 1–3 GPU hiện tại, dùng FP16 On-Demand + 1 Spot dự phòng burst là cân bằng nhất giữa độ tin cậy và chi phí.
