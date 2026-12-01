# S3 · Thiết kế Scale Hệ thống Phân loại Ảnh Kiện hàng LogiX-VN (100×)

> **Nguồn bằng chứng thực nghiệm:** Toàn bộ số liệu S1 (`X_gpu_img_s = 25,697.75 img/s`, `batch = 256`, `p50 = 6.61 ms`, `p95 = 8.49 ms`, `T_cold_s = 0.41 s`, `valid: true`) lấy từ [results/s1.json](../../results/s1.json) đo trực tiếp trên **NVIDIA Tesla T4**; số liệu S2 (`queue_policy_p95_wait_s = 1.0 s`, `cpu_policy_p95_wait_s = 141.0 s`, hiệu năng `asyncio` & sharding) lấy từ [results/s2.json](../../results/s2.json). Mọi con số trong tài liệu này khớp tuyệt đối với [design.yaml](design.yaml).

---

## 1. Ứng dụng và tải

- **Ứng dụng:** **LogiX-VN Parcel Visual Classification & Sorting** — thu nhận ảnh chụp 4 góc nhìn trên băng chuyền tại trạm phân loại, chạy ResNet-18 phân loại kiện hàng vào 10 nhóm, sau đó tổng hợp kết quả và gọi dịch vụ định tuyến kho (WMS/PLC) để kích hoạt cần gạt máng trượt.
- **Đường đi của một request:**
  `Camera băng chuyền (4 góc/kiện)` → **`preprocess-gateway`** (nhận `uint8`, validate & gom batch) → **`vision-inference`** (GPU Tesla T4 ResNet-18 FP16 `channels_last`, resize/normalize trên GPU) → **`routing-dispatch`** (1 lần gọi WMS/PLC cho 4 khung hình của cùng kiện hàng) → `PLC băng chuyền`.
- **Giả định tải & lý do:**
  - Nguyên mẫu 1 trạm xử lý **400 frames/s** (100 kiện/s × 4 camera).
  - Mở rộng **100×** phục vụ **20 trung tâm phân loại vùng**, mỗi trung tâm vận hành 5 băng chuyền cao tốc (100 kiện/s/băng chuyền × 4 camera = 2,000 frames/s/trạm) ⇒ **`peak_rps (λ_peak) = 40,000 frames/s`** (tương ứng **10,000 kiện/s** vào tầng định tuyến).
  - Cao điểm rơi vào ca đóng hàng flash-sale 18:00–22:00; tải trung bình cả ngày 24h là **10,000 frames/s** ⇒ **`peak_to_avg = 4.0`**.
  - Khoảng cách vật lý từ cổng camera tới cần gạt đầu tiên trên băng chuyền tốc độ 2 m/s cho phép tổng độ trễ đầu-cuối **`SLO p95 ≤ 200 ms`**.
  - *Kịch bản nếu giả định sai:* Nếu mùa mega-sale lưu lượng tăng vọt lên 60,000 frames/s, KEDA cho phép `vision-inference` scale tới `maxReplicaCount: 6` và `preprocess-gateway` tạm shed khung hình audit phụ để bảo toàn SLO cho khung hình kích hoạt cần gạt.

---

## 2. Nút thắt nằm ở đâu, và biết bằng cách nào?

1. **Tầng `preprocess-gateway` — CPU-bound:**
   - **Dẫn chứng từ S1 & S2:** Tại S1 ([OPTIMISE.md](../s1/OPTIMISE.md)), đưa resize/normalize từ CPU sang GPU với tensor `uint8` giúp throughput inference nhảy vọt từ `3,225.8` lên `12,204.7 img/s` (`3.78×`), chứng minh CPU vướng nặng khi xử lý PIL. Ngoài ra `workers8` (`NUM_WORKERS=8` trên 2 vCPU) làm tụt throughput `-12.4%` (`25,697.8 → 22,501.6 img/s`). Ở S2 ([matrix.json](../../results/s2/matrix.json)), tác vụ C-extension (`w2_checksum`) scale `4.34×` với threads, trong khi pure Python (`w1`) bị GIL giữ (`0.99×`) và `processes` chịu định luật Amdahl $s \approx 16.9\%$. Do đó gateway chỉ decode/validate `uint8` nhẹ, chạy nhiều replica CPU độc lập và chia shard bằng hash tất định (`blake2b`, `imbalance = 1.02×` tại [shard.json](../../results/s2/shard.json)) thay vì theo kho `"HCM"` (45%).
2. **Tầng `vision-inference` — GPU-bound:**
   - **Dẫn chứng từ S1 ([results/s1.json](../../results/s1.json)):** Trên Tesla T4 thật với FP16 + `channels_last` + GPU preproc (`batch = 256`), 1 GPU đạt **`X_gpu = 25,697.75 img/s`**, **`p95 = 8.49 ms`**, **`T_cold = 0.41 s`**. Ở tải 40,000 frames/s, đây là tầng có đơn giá GPU cao nhất và cần quy hoạch headroom cẩn thận khi mở pod mới.
3. **Tầng `routing-dispatch` — IO-bound:**
   - **Dẫn chứng từ S2 ([matrix.json](../../results/s2/matrix.json) & [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json)):** Lời gọi mạng 60 ms (`W3`) khiến CPU chỉ bận ~15% (`CPU_PER_BUSY = 0.15`), nên HPA CPU hoàn toàn mù (`p95 wait = 141.0 s`, 94.3% vi phạm SLO). Dùng `asyncio` (`7.49×` ở `n=8`) và scale theo độ sâu hàng đợi (`policy_queue`: `p95 wait = 1.0 s`, 0% vi phạm SLO, chi phí rẻ hơn **54.17×**) giải quyết dứt điểm nút thắt IO.

---

## 3. Sizing (đối chiếu `design.yaml`)

Công thức chuẩn:
$$\text{replicas\_peak} = \left\lceil \frac{\lambda \cdot \text{share}}{X \cdot \rho} \right\rceil, \qquad L = \lambda_{\text{tier}} \cdot W$$

| Tầng | Bound | $\lambda \cdot \text{share}$ | $X$ (req/s) | $\rho$ | `replicas_peak` | `replicas_min` | $W$ (s) | In-flight $L = \lambda W$ | $T_{\text{cold}}$ (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `preprocess-gateway` | CPU | 40,000 | 4,000 | 0.70 | $\lceil 40000 / 2800 \rceil = \mathbf{15}$ | 4 | 0.015 | **600.0** | 5.0 |
| `vision-inference` | GPU (T4) | 40,000 | **25,697.75** | 0.70 | $\lceil 40000 / 17988.4 \rceil = \mathbf{3}$ | 1 | **0.0085** | **340.0** | **0.41** |
| `routing-dispatch` | IO | 10,000 (`0.25`) | 2,000 | 0.70 | $\lceil 10000 / 1400 \rceil = \mathbf{8}$ | 2 | 0.060 | **600.0** | 6.0 |

- **Kiểm tra tổng độ trễ SLO p95:** $15\text{ ms} + 8.49\text{ ms} + 60\text{ ms} = \mathbf{83.5\text{ ms}} \ll 200\text{ ms}$ (dư 116.5 ms cho mạng truyền hình ảnh và PLC).
- **Headroom cho Cold Start GPU:**
  - *In-process warmup đo ở S1 (`T_cold_s = 0.41 s`):* $\lambda_{\text{peak}} \cdot T_{\text{cold}} = 40,000 \times 0.41 = \mathbf{16,400\text{ frames}}$ (nếu pod đã sẵn sàng runtime, model load & warmup FP16 chỉ mất 0.41 s).
  - *Cold boot cả container Kubernetes mới (~20 s kéo image/khởi tạo CUDA):* $40,000 \times 20 = \mathbf{800,000\text{ frames}}$. Do đó hệ thống vẫn kết hợp **Cron pre-scale** lúc 17:45 lên tối thiểu 2 GPU trước ca cao điểm 18:00 và **KEDA queue_depth** để tránh độ trễ cấp node.

---

## 4. Kiến trúc hệ thống

```mermaid
flowchart LR
  Cam["20 Regional Hubs<br/>(40,000 frames/s peak)"] --> GW["preprocess-gateway<br/>(Deployment · 4..15 pods)<br/>scale: CPU 70%"]
  GW -->|"uint8 batch + NATS Queue"| GPU["vision-inference<br/>(InferenceService · 1..3 T4 GPUs)<br/>scale: KEDA queue_depth + Cron"]
  GPU -->|"aggregate 4 frames -> 10k parcels/s"| IO["routing-dispatch<br/>(Deployment · 2..8 asyncio pods)<br/>scale: queue_depth (NOT CPU!)"]
  IO -->|"60 ms REST/gRPC"| WMS["WMS & Conveyor PLC"]
  Prom["Prometheus + DCGM"] -. "queue_depth, latency" .-> KEDA["KEDA / HPA"]
  KEDA -.-> GPU
  KEDA -.-> IO
```

- **Tại sao KHÔNG scale `vision-inference` và `routing-dispatch` theo CPU?**
  Như đã đo ở S2 ([autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json)), dịch vụ IO-bound chỉ dùng ~15% CPU khi bão hòa, còn pod GPU chạy kernel trên CUDA nên CPU host (~2 vCPU trong `env.json`) cũng không phản ánh tải hàng đợi GPU. Dùng HPA CPU khiến cụm đứng yên ở 1 replica (`p95 = 141.0 s`), trong khi scale theo hàng đợi giữ `p95 = 1.0 s` và `0%` vi phạm SLO.

---

## 5. Chiến lược GPU & Chia sẻ tài nguyên

- **Loại & số lượng GPU:** **NVIDIA Tesla T4 (`sm_75`, 15,360 MiB)** — **1 GPU/replica**, tối thiểu **1** GPU (ban đêm, đủ `25,697 img/s > 10,000`), cao điểm **3** GPU (trần `~77,093 img/s`, chạy ở 51.9% với tải 40,000 frames/s).
- **Chế độ chia sẻ (`dedicated`):** Chọn **1 GPU chuyên dụng (`nvidia.com/gpu: 1`)** cho mỗi pod `vision-inference` vì T4 không hỗ trợ MIG phần cứng, và với `batch = 256` (~22–52% mỗi GPU tùy mức tải), time-slicing hay MPS với job training bên ngoài có thể gây nhiễu tail latency vượt biên SLO băng chuyền.
- **Đa nhóm & Quota (Kueue):** Dùng **Kueue `ClusterQueue` / `LocalQueue`**: team Production (`logix-sorting`) giữ **3 T4 guaranteed quota** (`priorityClassName: production-critical`, được phép preempt job training R&D), và có thể mượn tối đa 3 T4 rỗi khi mega-sale.

---

## 6. Manifest Kubernetes (`submission/s3/manifests/`)

1. [01-vision-inference.yaml](manifests/01-vision-inference.yaml): `Deployment` cho `vision-inference` (`nvidia.com/gpu: 1` số nguyên, `2` vCPU khớp cấu hình Colab đo được, `startupProbe`, `readinessProbe` `/readyz` chỉ pass sau khi warmup FP16 `channels_last` xong) + `Service`.
2. [02-vision-autoscaling.yaml](manifests/02-vision-autoscaling.yaml): KEDA `ScaledObject` scale theo `vision_queue_depth` + `cron` trigger làm ấm 2 GPU lúc 17:45 + `PodDisruptionBudget` (`minAvailable: 1`).
3. [03-preprocess-gateway.yaml](manifests/03-preprocess-gateway.yaml): `Deployment`, `Service` và `HPA` (CPU 70%, `minReplicas: 4`, `maxReplicas: 20`) cho `preprocess-gateway`.

---

## 7. Khi hệ thống hỏng (4 tình huống đặc thù)

| Tình huống hỏng cụ thể | Dấu hiệu phát hiện (Metric) | Phản ứng & Giảm thiểu tác động |
|---|---|---|
| **1. Burst băng chuyền kích hoạt cấp pod GPU mới (~20s boot container > 0.41s warmup)** | `logix_vision_queue_waiting_frames > 512` hoặc queue wait p95 > `40 ms` trong 2 chu kỳ 5s | Cron KEDA bật sẵn 2 GPU lúc 17:45; dynamic `batch=256` hấp thụ burst và tạm bỏ qua khung hình audit phụ. |
| **2. Camera mờ/che khuất tạo bão confidence thấp (`< 0.65`)** | Tỷ lệ dự đoán `confidence < 0.65` > `8%` trong 1 phút tại một `hub_id/lane_id` | Chuyển tự động lane đó sang máng kiểm tra thủ công và báo bảo trì camera tại trạm, không retry làm nghẽn batch GPU. |
| **3. Dịch vụ WMS/PLC bên ngoài chậm (> 300 ms, nghẽn IO)** | `routing-dispatch` p95 latency > `120 ms` hoặc pool kết nối > `85%` trong khi CPU pod `< 25%` | `asyncio` đặt timeout cứng `80 ms`; quá hạn sẽ định tuyến theo bảng cục bộ tại trạm và đồng bộ bất đồng bộ về sau để giữ tổng độ trễ `< 200 ms`. |
| **4. Pod GPU OOM hoặc lỗi CUDA Xid mất 1/3 công suất cao điểm** | `readinessProbe /readyz` thất bại hoặc `DCGM_FI_DEV_XID_ERRORS > 0` | Kubernetes rút pod khỏi Service ngay; **2 T4 còn lại đạt trần `51,395 img/s`** nên vẫn gánh được `40,000 frames/s` ở mức tải **77.8%** trong khi Kueue dựng pod thay thế. |

---

## 8. Chi phí & Phương án rẻ hơn

### Chi phí phương án thiết kế chính (On-Demand Tesla T4)
- **Đơn giá tham chiếu:** AWS `g4dn.xlarge` (`1× T4`) = **`$0.526 / GPU-giờ`**.
- **GPU-giờ/ngày tối thiểu (1 replica × 24h):** **`24.0 GPU-h/ngày`** (`$12.62/ngày`).
- **GPU-giờ/ngày trần peak (3 replicas × 24h):** **`72.0 GPU-h/ngày`** (`$37.87/ngày`).
- **Thực tế theo đường tải trong ngày (`peak_to_avg = 4.0`):** 4h cao điểm (3 GPU) + 8h trung bình (2 GPU) + 12h thấp điểm (1 GPU) = **40 GPU-h/ngày** (`$21.04/ngày` GPU) + `~$24.00/ngày` tầng CPU/IO (`preprocess-gateway` + `routing-dispatch`) = **`$45.04/ngày`**.
- **Lưu lượng trung bình ngày:** $10,000\text{ frames/s} \times 86,400\text{ s} = 864\text{M frames/ngày}$ (`864,000` lô 1,000 frames).
- **Chi phí / 1,000 requests (frames):**
  $$\frac{\$45.04}{864,000} \approx \mathbf{\$0.000052 \text{ / 1,000 frames}} \quad (\text{tương đương } \$0.000208 / 1,000\text{ kiện hàng 4 góc})$$

### Phương án rẻ hơn & Cái giá phải trả (kèm điểm hòa vốn)
- **Phương án thay thế:** Chuyển model sang **TensorRT INT8** + chạy **Spot T4 GPU** (`~$0.16/GPU-h`, rẻ hơn 70%) cho 2 replica burst, giữ **1 On-Demand T4** làm nền.
  - *Lợi ích:* TensorRT INT8 trên T4 đẩy throughput từ `25,698` lên `~40,000+ img/s` (cần tối đa 2 GPU ở peak) và Spot giảm ~70% chi phí GPU burst ⇒ tiền GPU giảm từ `$21.04/ngày` xuống còn **`~$10.2/ngày`** (tiết kiệm ~`$10.8/ngày` ≈ `$324/tháng`).
  - *Cái giá phải trả:* (1) Rủi ro Spot bị cloud thu hồi giữa ca phải chịu ~20s boot pod mới; (2) Cần bộ ảnh calibration INT8 chuẩn cho từng trạm để không tụt `agreement < 0.98`; (3) Phải duy trì pipeline build TensorRT engine đúng kiến trúc `sm_75`.
  - **Điểm hòa vốn:** Nếu công sức duy trì pipeline TensorRT INT8 + Spot fallback tốn ~12 giờ kỹ sư/tháng (~`$300/tháng`), mức tiết kiệm `$324/tháng` tại quy mô 3 GPU chỉ vừa **chạm điểm hòa vốn**; phương án này chỉ thực sự sinh lời rõ rệt khi cụm vượt **≥ 5–6 GPU trung bình** (~> 100,000 frames/s).
