# S2 · Phân tích kết quả Cụm Worker & Autoscaler

> Số liệu trong báo cáo này được đo trực tiếp trên laptop Linux (`x86_64`, 8 logical CPUs / 4 physical cores, Python `3.13.18`, start method `spawn`) với `n_workers = 8` (theo gợi ý từ [results/local.json](../../results/local.json)) và `T_cold = 0.41 s` đo thật từ [results/s1.json](../../results/s1.json). File dự đoán [predictions.yaml](predictions.yaml) được tạo và commit trước khi chạy matrix (`5b2a82b`).

---

## 1. Bảng dự đoán vs. số đo thực tế (`matrix`, `n = 8`)

Nguồn: [results/s2/matrix.json](../../results/s2/matrix.json) (đạt **12/12 ô**).

| Workload | Mode | Dự đoán (`S`) | Đo được (`S`) | Thời gian (s) | Chênh lệch & Giải thích |
|---|---|---:|---:|---:|---|
| **W1** (`route_cost`, 16 tasks) | `sequential` | 1.00× | 1.00× | 2.711 | Baseline tuần tự trên 1 core. |
| **W1** | `threads` | 0.90× | **0.99×** | 2.748 | Sát dự đoán: toán tử Python thuần giữ GIL, 8 thread chạy tuần tự cộng nhẹ chi phí chuyển ngữ cảnh. |
| **W1** | `processes` | 4.50× | **2.56×** | 1.059 | Chậm hơn dự đoán (2.56× vs 4.50×) do 2 nguyên nhân thực tế: (1) laptop chỉ có **4 nhân vật lý** (8 luồng SMT/Hyper-Threading) nên chạy 8 process CPU-bound tranh chấp ALU/cache; (2) khởi tạo 8 process theo `spawn` (mỗi process import lại interpreter) và chia 16 task cho 8 worker mất overhead cố định đáng kể trên tổng thời gian ~1s. |
| **W1** | `async` | 1.00× | **0.99×** | 2.736 | Chính xác: coroutine CPU-bound không có `await` chặn toàn bộ event loop đơn luồng. |
| **W2** (`sha256` 160 MB, 16 tasks) | `sequential` | 1.00× | 1.00× | 6.477 | Baseline tuần tự. |
| **W2** | `threads` | 4.50× | **4.34×** | 1.493 | Rất sát dự đoán: `hashlib.sha256` nhả GIL trong tầng C, 8 thread tận dụng song song 4 nhân vật lý/8 luồng mà không tốn chi phí `spawn`. |
| **W2** | `processes` | 4.20× | **3.40×** | 1.903 | Thấp hơn dự đoán một chút vì ngoài giới hạn 4 nhân vật lý và băng thông bộ nhớ khi 8 worker hash 160 MB/task, `processes` còn phải trả thêm chi phí `spawn` 8 Python interpreter mới (~0.4s hơn `threads`). |
| **W2** | `async` | 1.00× | **1.00×** | 6.448 | Chính xác: vòng lặp `h.update()` chạy đồng bộ trên event loop nên không song song hóa được. |
| **W3** (`remote_call` 60 ms, 96 tasks) | `sequential` | 1.00× | 1.00× | 5.932 | 96 × 60 ms ≈ 5.76s + overhead kết nối TCP cục bộ. |
| **W3** | `threads` | 7.50× | **7.71×** | 0.770 | Sát dự đoán: socket `recv/readline` nhả GIL khi chờ IO mạng, 8 thread phục vụ đồng thời 96 request trong ~12 đợt × 60 ms ≈ 0.72s. |
| **W3** | `processes` | 5.50× | **5.55×** | 1.070 | Gần như trùng khớp dự đoán (5.55× vs 5.50×): song song hóa IO được 96 request nhưng mất ~0.3s khởi động pool 8 process theo `spawn`. |
| **W3** | `async` | 7.80× | **7.49×** | 0.793 | Sát dự đoán: `asyncio.Semaphore(8)` + `asyncio.gather` ghép kênh 8 kết nối đồng thời trên 1 thread, độ trễ chỉ ~0.07s overhead ngoài thời gian chờ mạng 0.72s. |

---

## 2. Đường cong Scaling W1 & Định luật Amdahl

Nguồn: [results/s2/scale_w1_processes.json](../../results/s2/scale_w1_processes.json) (`w1`, `processes`, `ns = 1, 2, 4, 8`).

| `n` workers | Thời gian (s) | Speed-up `S(n)` | Hiệu suất `S(n)/n` |
|---:|---:|---:|---:|
| 1 | 2.935 | 1.00× | 100% |
| 2 | 1.501 | 1.95× | 98% |
| 4 | 0.929 | 3.16× | 79% |
| 8 | 1.073 | 2.73× | 34% |

Áp dụng định luật Amdahl:
$$S(n) = \frac{1}{s + \frac{1 - s}{n}} \iff \frac{1}{S(n)} - \frac{1}{n} = s\left(1 - \frac{1}{n}\right)$$

- **Fit bình phương tối thiểu trên toàn bộ $n \in \{2, 4, 8\}$:**
  $$s = 0.1689 \quad (\approx 16.9\% \text{ phần tuần tự}), \quad S_{\max} = \frac{1}{s} \approx 5.92\times$$
- **Fit trên vùng nhân vật lý thực $n \in \{2, 4\}$ (trước điểm bão hòa SMT tại $n=8$):**
  $$s = 0.0687 \quad (\approx 6.9\% \text{ phần tuần tự}), \quad S_{\max} \approx 14.55\times$$

**Ý nghĩa của phần tuần tự $s$:**
Phần không thể song song hóa $s \approx 6.9\%\text{–}16.9\%$ đến từ:
1. Thời gian process cha khởi tạo `ProcessPoolExecutor` theo chế độ `spawn` (khởi động Python interpreter con, import lại module `lab.s2.workloads`),
2. Chi phí `pickle` serialize/deserialize danh sách 16 task và thu kết quả qua pipe/queue IPC,
3. Hiện tượng nghẽn phần cứng từ $n=4$ lên $n=8$: máy chỉ có 4 nhân vật lý (8 luồng SMT), nên khi tăng lên 8 process CPU-bound, thời gian chạy thực tế tăng nhẹ từ `0.93s` lên `1.07s` (`S(8) = 2.73× < S(4) = 3.16×`), kéo hiệu suất xuống còn 34%.

---

## 3. Sửa lỗi `demo_spawn.py` và chia dữ liệu (`shard.py`)

### `demo_spawn.py`
- **Lỗi ban đầu:** `ProcessPoolExecutor(2)` đặt ở top-level ngoài `if __name__ == "__main__":`. Dưới `spawn`, mỗi worker con import lại `lab.s2.demo_spawn` và tự tạo thêm pool con mới vô hạn (`RuntimeError` / đệ quy tạo process).
- **Cách sửa:** Đưa khối `mp.set_start_method("spawn", force=True)` và `with ProcessPoolExecutor(...)` vào trong `if __name__ == "__main__":`. Sau khi sửa, `python run.py s2 spawn` chạy sạch và in `[0, 1, 4, 9, 16, 25, 36, 49]`.

### `shard.py` — Hai lỗi riêng biệt và kết quả sau sửa
1. **Lỗi 1 — Lệch tải theo kho (`shard_key`):** Ban đầu `shard_key` chỉ lấy tiền tố kho (`parcel_id.split("-")[0]`). Trong tập 6.000 kiện ([distdata.py](../../lab/s2/distdata.py)), kho `"HCM"` chiếm 9/20 = 45% tổng số kiện và `"HN"` chiếm 25%, khiến một worker phải gánh phần lớn tải (hoặc nhiều kho lớn dồn vào cùng rank).
2. **Lỗi 2 — Hash không ổn định giữa các process (`shard_of`):** Hàm `hash(key)` tích hợp của Python dùng `PYTHONHASHSEED` ngẫu nhiên cho mỗi process mới tạo bởi `spawn`. Do mỗi process con tự tính `hash(key) % n` với seed khác nhau, cùng một kiện hàng có thể bị **nhiều process nhận trùng** hoặc **không process nào nhận (bị mất)**.

**Cách sửa trong [lab/s2/shard.py](../../lab/s2/shard.py):**
- `shard_key(parcel_id)` trả về toàn bộ `parcel_id` duy nhất (`"HCM-0042-0000137"`) để phân tán đều.
- `shard_of(key, n)` dùng `hashlib.blake2b(key.encode("utf-8"), digest_size=8)` lấy số nguyên 64-bit chia lấy dư cho `n`, đảm bảo kết quả nhất quán tuyệt đối giữa mọi process `spawn`.

**Kết quả đo ([results/s2/shard.json](../../results/s2/shard.json)):**
- Tổng số kiện: **6,000** trên 4 process (`rank 0: 1495`, `rank 1: 1526`, `rank 2: 1502`, `rank 3: 1477`)
- `processed_once`: **6,000** · `duplicates`: **0** · `missing`: **0** · `imbalance`: **1.02×** (đạt chuẩn `≤ 1.25×`).

---

## 4. So sánh Autoscaler: Policy A (`policy_cpu`) vs. Policy B (`policy_queue`)

Chạy trên trace `seed = 1272` (từ MSSV `2A202603559`), `T_cold = 0.41 s` (từ [results/s1.json](../../results/s1.json) thật trên Tesla T4), `capacity = 8 tasks/s/worker`, `SLO = 2.0 s`:

| Chỉ số | Policy A (`policy_cpu`) | Policy B (`policy_queue`) | Nhận xét |
|---|---:|---:|---|
| Nguồn kết quả | [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json) | [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json) | Cùng seed `1272`, `cold_s = 0.41s` |
| **p95 wait latency** | **141.0 s** | **1.0 s** | Giảm **141×** độ trễ đuôi (đạt chuẩn SLO `≤ 2.0s`) |
| **SLO violation rate (> 2s)** | **94.3%** | **0.0%** | Không có bất kỳ tác vụ nào trễ quá SLO 2s |
| **Worker-seconds** | 225 | 470 | B tăng thêm worker đúng lúc cao điểm |
| **Late task-seconds** | **126,169** | **0** | Triệt tiêu hoàn toàn độ trễ vượt SLO |
| **Tổng chi phí** (`worker_s + 0.2 × late`) | **25,458.8** | **470.0** | **Policy B rẻ hơn 54.17×** so với Policy A |
| **Số lần scale (`scale_changes`)** | 0 | 7 | Policy A không scale lần nào suốt 225s |

### Tại sao Policy A (`policy_cpu`, kiểu HPA) thất bại?
- Worker ở đây là **IO-bound** (`CPU_PER_BUSY = 0.15` trong [sim.py](../../lab/s2/sim.py)): ngay cả khi worker chạy 100% công suất (8 tasks/s) và hàng đợi dâng lên **1,173 tác vụ**, mức sử dụng CPU chỉ đạt **15%**, thấp xa ngưỡng mục tiêu **60%** của HPA (`ratio = 0.15 / 0.60 = 0.25`).
- Kết quả là `policy_cpu` giữ nguyên `1 worker` từ đầu tới cuối (`scale_changes = 0`), để hàng đợi phình to và mất hơn 220 giây mới xả hết, khiến `p95_wait_s = 141.0s`.

### Cách `policy_queue` giải quyết ([lab/s2/policy.py](../../lab/s2/policy.py))
- Ước lượng tốc độ đến thực tế $\hat{\lambda}$ qua biến thiên hàng đợi $\Delta\text{waiting}/\Delta t$ cộng công suất phục vụ hiện tại (`obs.ready * obs.capacity`), làm mượt bằng EMA bất đối xứng (tăng nhanh khi tải tăng, giảm chậm khi tải hạ).
- Tính số worker mục tiêu = phần duy trì tốc độ đến (`est_lam / (0.85 * capacity)`) + phần xả backlog trong cửa sổ `max(5s, 0.4 * cold_s)`.
- Vì `sim.py` tính `cur = ready + starting`, hàm trả về tổng số worker mong muốn nên các worker đang khởi động (`starting`) được tính đúng một lần.
- Áp dụng cửa sổ giữ ổn định trước khi scale-down (`20–35s` tùy `cold_s`) để tránh tắt worker quá sớm khi tải chùng xuống rồi lại phải trả thêm cold start.
- Ngoài ra, kiểm thử trên 6 cặp seed/cold-start công khai (`10s` và `40s`) trong `grader/reference_costs.json` cho thấy chi phí của `policy_queue` đạt **0.61×–0.97×** mức tham chiếu (đều thấp hơn ngưỡng 1.25×).
