# S2 · Kết quả & Phân tích Cụm Worker trên Laptop

> Thực hiện trên laptop 8 luồng logic (`Windows 10`), giữ nguyên cơ chế `spawn`. File dự đoán [predictions.yaml](predictions.yaml) được lưu và commit ở mốc `580bd45` **trước** khi chạy đo `s2 matrix`. Tổng hợp kết quả nằm tại [results/s2.json](../../results/s2.json).

---

## 1. Ma trận thực thi: Dự đoán vs Thực tế (`n_workers = 4`)

Nguồn đo thực tế: [results/s2/matrix.json](../../results/s2/matrix.json) (`12/12` ô chạy sạch sau khi sửa `if __name__ == "__main__":` ở [demo_spawn.py](../../lab/s2/demo_spawn.py), bỏ `lambda` ở `run_processes` và cài `asyncio.Semaphore(n)` trong `run_async` của [executors.py](../../lab/s2/executors.py)).

| Workload | `sequential` (đo) | `threads` (Dự đoán / Đo) | `processes` (Dự đoán / Đo) | `async` (Dự đoán / Đo) |
|---|---:|---:|---:|---:|
| **`w1` — Python thuần (GIL, 16 tasks)** | `2.12s` (`1.00×`) | `0.90×` / **`1.08×`** (`1.97s`) | `3.00×` / **`1.42×`** (`1.49s`) | `1.00×` / **`1.04×`** (`2.03s`) |
| **`w2` — `sha256` C (nhả GIL, 16 tasks)** | `1.55s` (`1.00×`) | `3.60×` / **`3.56×`** (`0.44s`) | `2.80×` / **`1.52×`** (`1.02s`) | `1.00×` / **`0.95×`** (`1.64s`) |
| **`w3` — Socket IO 60ms (96 tasks)** | `6.79s` (`1.00×`) | `3.80×` / **`4.27×`** (`1.59s`) | `3.20×` / **`3.30×`** (`2.06s`) | `3.90×` / **`4.17×`** (`1.63s`) |

### Giải thích các ô dự đoán sát và các ô đoán lệch

1. **Những ô khớp rất sát bản chất lý thuyết:**
   * **`w2/threads` (dự đoán `3.60×` vs đo `3.56×`):** `hashlib.sha256` giải phóng **GIL** bên trong mã C khi băm khối `160 MB`, giúp 4 thread chạy song song thật trên 4 nhân CPU mà không tốn chi phí tạo tiến trình.
   * **`w1/threads` (`0.90×` vs `1.08×`) và `w1/async` (`1.00×` vs `1.04×`):** Vòng lặp Python thuần giữ chặt GIL và không có `await` IO nên cả hai hầu như không tăng tốc (~`1.0×`, sai lệch nhỏ chỉ là dao động đo lường).
   * **`w2/async` (`1.00×` vs `0.95×`):** Event loop chạy đơn luồng, gọi hàm C đồng bộ không nhường quyền nên tổng thời gian bằng tuần tự + chút overhead vòng lặp.
2. **Các ô lệch lớn nhất (`w1/processes`: dự đoán `3.00×` vs đo `1.42×`; `w2/processes`: `2.80×` vs `1.52×`):**
   * Trên Windows, `ProcessPoolExecutor` dùng **`spawn`**, phải khởi động mới 4 tiến trình Python, import lại module và truyền tuple task qua IPC.
   * Vì thời gian chạy tuần tự của `w1` (`2.12s`) và `w2` (`1.55s`) khá ngắn, chi phí khởi tạo `spawn` cố định khoảng **`0.5–0.9s`** ăn mất một nửa lợi ích đa nhân (`2.12/4 + ~0.9s ≈ 1.49s` $\rightarrow$ chỉ còn `1.42×` thay vì `3.00×`).
   * Ngược lại, ở **`w3/processes`** (`6.79s` tuần tự), phần chờ IO dài hơn nên tỷ trọng overhead `spawn` nhỏ đi (`6.79/4 + ~0.4s ≈ 2.06s` $\rightarrow$ đạt `3.30×`, sát mức dự đoán `3.20×`).
3. **Vì sao `w3/threads` (`4.27×`) và `w3/async` (`4.17×`) hơi vượt `4.00×`?**
   * Một phần do dao động jitter của bộ định thời OS/socket giữa lượt đo `sequential` (96 kết nối tuần tự, chịu 96 lần wake-up riêng lẻ) so với chạy đồng thời 4 kết nối (mỗi socket không chịu overhead lập lịch nối tiếp 96 lần trên `iosrv.py`).

---

## 2. Đường cong Scaling W1 & Định luật Amdahl

Đo với `python run.py s2 scale --w w1 --mode processes --ns 1,2,4,8` ([scale_w1_processes.json](../../results/s2/scale_w1_processes.json)). Áp dụng công thức Amdahl $S(n) = \frac{1}{s + \frac{1-s}{n}} \Rightarrow s = \frac{\frac{1}{S(n)} - \frac{1}{n}}{1 - \frac{1}{n}}$:

| Số process `n` | Thời gian (s) | Speed-up $S(n)$ | Hiệu suất $S(n)/n$ | Hệ số tuần tự $s$ suy ra |
|---:|---:|---:|---:|---:|
| `1` | `2.54s` | `1.00×` | `100%` | — (mốc cơ sở) |
| `2` | `1.73s` | `1.47×` | `74%` | `0.359` (~`36%` tuần tự) |
| `4` | `1.47s` | `1.73×` | `43%` | `0.438` (~`44%` tuần tự) |
| `8` | `1.66s` | `1.54×` | `19%` | `0.601` (suy giảm do overhead) |

* **Nhận xét về phần không song song được ($s$):**
  * Trong bài toán 16 task `w1`, phần "tuần tự" thực chất không chỉ là code không song song mà gồm **chi phí `spawn` $n$ process con, serialize/deserialize IPC và đồng bộ trả kết quả**.
  * Khi tăng từ `n=4` lên **`n=8`**, thời gian không giảm mà còn **chậm đi (`1.47s → 1.66s`)**, hiệu suất tụt xuống còn `19%`. Lý do: chi phí khởi tạo `spawn` tăng tuyến tính theo số worker `n` trong khi mỗi worker chỉ gánh 2 task (~`0.3s` tính toán) — cộng thêm tranh chấp nhân vật lý (laptop có 8 luồng logic, không phải 8 nhân vật lý độc lập hoàn toàn). Vì vậy với khối lượng công việc ngắn trên `spawn`, **điểm tối ưu là `n=4`**, không phải cứ tăng `n` là nhanh hơn.

---

## 3. Sharding & So sánh hai Policy Autoscaler

### 3.1. Chia dữ liệu (`s2 shard`)
* **2 lỗi trong starter:** (1) `shard_key` cắt mỗi mã kho (`HCM`, `HN`, ...), mà kho `HCM` chiếm tới 45% kiện hàng nên gây lệch tải nặng (`imbalance > 2.0×`); (2) `shard_of` dùng hàm `hash()` tích hợp của Python vốn ngẫu nhiên hóa theo `PYTHONHASHSEED` ở mỗi process `spawn`, gây mất và trùng kiện hàng.
* **Sau khi sửa ([shard.py](../../lab/s2/shard.py), [shard.json](../../results/s2/shard.json)):** Chia theo toàn bộ `parcel_id` kết hợp `hashlib.blake2b` tất định across-process cho 6,000 kiện trên 4 worker:
  * `processed_once = 6000`, `duplicates = 0`, `missing = 0`.
  * Số kiện mỗi rank: `1525 / 1447 / 1481 / 1547` $\rightarrow$ **`imbalance = 1.03×`** (đạt yêu cầu $\le 1.25\times$).

### 3.2. Autoscaler: `policy_cpu` vs `policy_queue`

Chạy mô phỏng trên seed cá nhân **`1609`** với **`T_cold = 0.370s`** (từ [results/s1.json](../../results/s1.json)), mỗi worker IO-bound phục vụ tối đa `capacity = 8 tasks/s` và khi bận 100% chỉ tiêu thụ **`15%` CPU** ([sim.py](../../lab/s2/sim.py)):

| Chỉ số (seed `1609`) | `policy_cpu` (HPA kiểu CPU, target `60%`) | `policy_queue` (dựa trên arrival rate + queue) | Chênh lệch |
|---|---:|---:|---|
| **`p95_wait_s`** | **`206.0 s`** | **`1.0 s`** | Giảm `206×` (đạt SLO $\le 2.0\text{s}$) |
| **`slo_violation_rate`** | `95.5%` | **`0.0%`** | Xóa sạch vi phạm SLO |
| **`worker_seconds`** | `292` | `530` | Dùng thêm `238` worker-giây để dập burst |
| **`late_task_seconds`** | `232,969` | **`0`** | Không còn tồn đọng kéo dài |
| **Tổng `cost`** | **`46,885.8`** | **`530.0`** | **Rẻ hơn `88.5×`** |
| **`scale_changes`** | `0` (bất động ở `1` worker) | `7` | Phản ứng kịp theo burst rồi hạ có kiểm soát |

* **Vì sao `policy_cpu` thất bại hoàn toàn?** Worker làm tác vụ IO-bound (`w3`) phần lớn thời gian nằm chờ socket nên dù bận `100%` công suất, mức CPU trung bình tối đa chỉ đạt **`15%`** — luôn thấp xa ngưỡng mục tiêu `target = 0.60` (`60%`). HPA tưởng worker đang rảnh nên **`scale_changes = 0`**, giữ nguyên 1 worker khiến hàng đợi dồn lên tới > 1,700 task và độ trễ p95 lên tới `206s`.
* **Cách `policy_queue` giải quyết ([lab/s2/policy.py](../../lab/s2/policy.py)):**
  1. Ước lượng tốc độ đến tức thời theo bảo toàn dòng $\lambda_{\text{inst}} = \text{running} + \frac{\Delta \text{waiting}}{\Delta t}$ và làm mượt EMA ($\lambda_{\text{ema}}$) để phản ứng sớm từ lúc tải tăng.
  2. Tính số worker mục tiêu từ cả tải hiện tại (với ngưỡng sử dụng $\rho = 0.80$) lẫn lượng tồn đọng cần xả trong cửa sổ tỷ lệ theo `cold_s`, tự động cộng gộp cả `ready + starting` để không cấp phát trùng trong khi worker mới đang cold start.
  3. Giữ cửa sổ trễ khi scale-down (*hysteresis* tỷ lệ theo `cold_s`) khi hàng đợi chưa trống, tránh tắt nhầm worker rồi phải trả `T_cold` thêm lần nữa.
* **Kiểm chứng trên 6 bộ seed công khai (`grader/reference_costs.json`):** Tỷ lệ chi phí của `policy_queue` so với policy tham chiếu của đề đạt **`0.80×, 0.93×, 0.55×, 0.96×, 0.76×, 0.87×`** (toàn bộ vượt tốt hơn cả policy tham chiếu và thấp hơn xa ngưỡng `1.25×`).
