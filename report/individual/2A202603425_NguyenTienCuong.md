# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

* **Họ và tên:** Nguyễn Tiến Cường
* **MSSV:** `2A202603425`
* **Lớp:** *[Điền mã lớp K5 của bạn]*
* **Email:** `cuongdelldz@gmail.com`
* **Link repo bài nộp:** https://github.com/cuong-sadboi/K5-L3L4-Track2-DAY17-NguyenTienCuong-2A202603425-GPU-Platform
* **Ngày học Day17 theo lịch lớp:** *[Điền ngày học Day17 theo lịch lớp]*
* **Môi trường S1 và laptop S2:** Chạy đồng nhất cả 3 phần trên máy laptop cá nhân (`Windows 10`, `Python 3.11.9`, CPU 8 luồng logic, GPU `NVIDIA GeForce RTX 3050 Ti Laptop GPU` `4096 MiB`, Driver `551.76`, CUDA `12.4`, `PyTorch 2.6.0+cu124`).
* **Nguồn S1:** Số đo thực tế trên GPU local thật (`valid: true` trong [results/s1.json](../../results/s1.json)), **không** dùng fixture dự phòng.

---

## 2. Tóm tắt cách làm

Bài lab đi theo mạch nối số liệu xuyên suốt từ phần cứng 1 GPU đến cụm đa worker và thiết kế hệ thống quy mô 100×:
1. **CP1 (Chuẩn bị):** Khai báo MSSV trong [submission/student.txt](../../submission/student.txt), dựng môi trường ảo Python 3.11 + PyTorch CUDA 12.4 và xác nhận GPU/spawn/IO server qua [env.json](../../results/env.json) và [local.json](../../results/local.json).
2. **CP2 / S1 (1 GPU):** Profile baseline trước khi sửa code để xác định nút thắt chờ dữ liệu (`17.71 ms`) và kernel nhỏ (`44.24 ms`). Thực nghiệm 1 lượt phản tác dụng (`workers_spawn`) và 3 lượt tối ưu đơn biến (`gpu_preproc` $\rightarrow$ `batch_size` $\rightarrow$ `amp_cl`), đẩy inference từ `1,778.0 img/s` lên **`18,953.8 img/s` (`10.66×`)** với `T_cold_s = 0.370s` và training lên **`2,242.4 img/s` (`3.36×`)**.
3. **CP3–CP4 / S2 (Cụm trên laptop):** Lưu và commit dự đoán [predictions.yaml](../../submission/s2/predictions.yaml) ở `580bd45` trước khi đo `matrix` (`12/12` ô). Sửa `demo_spawn.py`, `executors.py`, sửa lỗi lệch kho và `PYTHONHASHSEED` trong `shard.py` (`imbalance = 1.03×`), đồng thời cài `policy_queue` dựa trên tốc độ đến + hàng đợi giúp hạ `p95_wait_s` từ `206.0s` (policy CPU) xuống **`1.0s`**.
4. **CP5 / S3 (Scale 100×):** Dùng các con số đo được từ S1 và S2 để sizing hệ thống **LogiX-VN 100×** ở mức `peak_rps = 12,000` (`slo_p95_ms = 200 ms`), gồm `18` pod `ingest-gateway` và `4` pod `parcel-classifier-gpu` (NVIDIA T4 dedicated), vượt qua `19/19` kiểm tra nhất quán của `s3 check`.

**Trạng thái hoàn thành:** Đã hoàn thành đầy đủ **CP1–CP5**, đạt `67/67` điểm tự kiểm phần script và toàn bộ `15/15` file khóa trong [FROZEN.sha256](../../FROZEN.sha256) nguyên vẹn.

---

## 3. Kết quả và bằng chứng

### S1 — GPU
* **Tài liệu phân tích:** [STACK.md](../../submission/s1/STACK.md) · [OPTIMISE.md](../../submission/s1/OPTIMISE.md) · Kết quả export: [results/s1.json](../../results/s1.json)
* **Bằng chứng môi trường & profiler:** [results/env.json](../../results/env.json), [profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json) (`data_wait_ms = 17.71 ms`, `compute_ms = 44.24 ms`).
* **Các lượt benchmark (lưu raw JSON và commit theo từng mốc):**
  * `baseline` (`442ce30` — [bench_baseline.json](../../results/s1/bench_baseline.json)): train `667.4 img/s` (`loss_tail_mean = 1.8886`), infer `1,778.0 img/s` (`p95 = 5.93 ms`, `cold = 0.165s`, `agreement = 1.0000`).
  * `workers_spawn` (`038a6cb` — [bench_workers_spawn.json](../../results/s1/bench_workers_spawn.json)): *thay đổi không giúp ích* — train tụt còn `225.1 img/s`, infer tụt còn `65.9 img/s`, `cold = 27.915s` do chi phí khởi tạo `spawn` trên Windows lặp lại cho từng `DataLoader`.
  * `gpu_preproc` (`22e4b1e` — [bench_gpu_preproc.json](../../results/s1/bench_gpu_preproc.json)): train `962.3 img/s` (`1.44×`), infer `2,766.1 img/s` (`1.56×`, `agreement = 0.9960`).
  * `batch_size` (`fc5e35c` — [bench_batch_size.json](../../results/s1/bench_batch_size.json)): train đạt đỉnh **`2,242.4 img/s` (`3.36×`)**, `loss_tail_mean = 2.0368` ($\le 2.1719$), infer `10,134.9 img/s` (`5.70×`, `p95 = 22.85 ms`).
  * `amp_cl` (*tag được export* `e42e70e` — [bench_amp_cl.json](../../results/s1/bench_amp_cl.json)): infer đạt đỉnh **`18,953.8 img/s` (`10.66×`)**, `p50 = 10.88 ms`, `p95 = 12.57 ms`, `T_cold_s = 0.370s`, `agreement = 0.9925`.

### S2 — Cụm worker
* **Tài liệu & dự đoán:** [predictions.yaml](../../submission/s2/predictions.yaml) (commit `580bd45` trước khi đo) · [FINDINGS.md](../../submission/s2/FINDINGS.md) · Export: [results/s2.json](../../results/s2.json)
* **Bằng chứng từng bước:**
  * `spawn` & `executors` (`e892fcd` — [matrix.json](../../results/s2/matrix.json)): `12/12` ô chạy thành công (`n_workers = 4`); `w2/threads` đạt `3.56×` (C `sha256` nhả GIL), `w3` IO đạt `4.27×` (threads) và `4.17×` (async), `w1/processes` đạt `1.42×` do overhead `spawn`.
  * Đường scaling W1 ([scale_w1_processes.json](../../results/s2/scale_w1_processes.json)): `S(1..8) = 1.00 / 1.47 / 1.73 / 1.54×` (hiệu suất `100% / 74% / 43% / 19%`, hệ số Amdahl $s \approx 0.359 \rightarrow 0.601$).
  * Sharding (`8b52240` — [shard.json](../../results/s2/shard.json)): `6,000/6,000` kiện xử lý đúng 1 lần (`0` trùng, `0` mất, `imbalance = 1.03×`).
  * Autoscaler (`50c50be` — [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json) vs [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json)): trên seed `1609`, `policy_queue` đạt `p95_wait_s = 1.0s` (`cost = 530.0`) so với `policy_cpu` là `206.0s` (`cost = 46,885.8`); vượt 6/6 bộ seed công khai (`0.55×–0.96×` chi phí reference).

### S3 — Thiết kế scale
* **Ứng dụng:** *LogiX-VN 100× Sorting-Station Parcel Classifier* (trả lời đủ 8 câu hỏi tại [DESIGN.md](../../submission/s3/DESIGN.md)).
* **Cấu hình & kiểm tra:** [design.yaml](../../submission/s3/design.yaml) (`19/19 checks pass` qua `run.py s3 check`).
* **Manifests Kubernetes:**
  * [01-ingest-deployment.yaml](../../submission/s3/manifests/01-ingest-deployment.yaml)
  * [02-gpu-classifier-deployment.yaml](../../submission/s3/manifests/02-gpu-classifier-deployment.yaml)
  * [03-queue-autoscaler.yaml](../../submission/s3/manifests/03-queue-autoscaler.yaml)

---

## 4. Quyết định kỹ thuật

* **Vector hóa `uint8` + tiền xử lý trên GPU (`22e4b1e`):** Thay vì tăng `NUM_WORKERS` (đã đo thực tế là làm sụt hiệu năng trên Windows `spawn`), việc giữ tensor `uint8` trong RAM và chuyển resize/normalize lên GPU giúp giảm 4× băng thông truyền PCIe và tăng tốc cả train lẫn infer mà không làm lệch dự đoán (`agreement = 0.9960`).
* **Export tag `amp_cl` dù train chậm hơn `batch_size` (`e42e70e`):** Ở lượt `amp_cl`, inference tăng gần gấp đôi so với `batch_size` (`10,134.9 → 18,953.8 img/s`) và `p95` giảm từ `22.85 ms` xuống `12.57 ms` — phục vụ trực tiếp cho bài toán serving S3.
* **Con số bảo vệ trong vấn đáp — `replicas_peak = 4` (GPU T4) tại S3:**
  * **Nguồn & đơn vị:** Tính theo công thức $\lceil \lambda / (X \cdot \rho) \rceil$ với $\lambda = 12{,}000\text{ req/s}$, công suất bảo thủ 1 replica $X = 4{,}500\text{ req/s}$ (chiết khấu an toàn từ số đo thực tế `18,953.81 img/s` ở [results/s1.json](../../results/s1.json) để trừ hao decode ảnh + network + dynamic batch latency), và $\rho = 0.7$ $\rightarrow \lceil 12{,}000 / 3{,}150 \rceil = \lceil 3.81 \rceil = \mathbf{4\text{ replica}}$ (tương ứng `4` GPU T4 `dedicated`).
  * **Độ nhạy khi đầu vào đổi:** Nếu giảm kích thước batch tối đa để hạ `p95` khiến $X$ giảm xuống còn `3,000 req/s`, số GPU cần thiết nhảy lên $\lceil 12{,}000 / (3{,}000 \times 0.7) \rceil = \mathbf{6\text{ GPU}}$; nếu giữ $\rho = 0.85$ thay vì `0.7` thì chỉ cần `3` GPU nhưng không còn biên an toàn chống burst khi có `T_cold = 15s`.

---

## 5. Khó khăn và cách xử lý

1. **Môi trường Python trên Windows:** Lệnh `python` mặc định trỏ vào stub `WindowsApps` và bản Python `3.15.2` chưa hỗ trợ wheel PyTorch CUDA. Đã xử lý bằng cách tạo môi trường ảo `.venv` từ `Python 3.11.9` có sẵn và cài PyTorch bản `cu124` khớp Driver `551.76` (xác nhận qua `run.py check env`).
2. **Tải dữ liệu CIFAR-10 từ `cs.toronto.edu` bị nghẽn:** Tác vụ `s1 data` dừng ở `10.5%` và bị reset kết nối; đã tải lại gói `cifar-10-python.tar.gz` từ mirror S3, sau đó chạy lại chính lệnh `run.py s1 data` để `torchvision` kiểm tra đúng mã MD5 gốc và đóng gói `data/cifar10k.npz` (`34.0 MB`).
3. **Lỗi `spawn` và `pickle` trên Windows ở S2:** `demo_spawn.py` đệ quy tạo pool khi import do thiếu `if __name__ == "__main__":`, còn `executors.py` dùng `lambda` không pickle được qua `spawn`; đã bọc `main()` và thay bằng hàm top-level `_apply` + `functools.partial`.
4. **Lỗi lệch tải & trùng/mất kiện ở S2 `shard.py`:** `hash()` của Python thay đổi ngẫu nhiên giữa các tiến trình con (`PYTHONHASHSEED`) và khóa `HCM` chiếm 45% tập kiện; đã thay bằng khóa `parcel_id` và `hashlib.blake2b` tất định, kiểm tra lại đạt `6000/6000` (`imbalance = 1.03×`).

---

## 6. Tự đánh giá

* **Đối chiếu Rubric & Checkpoints (CP1–CP5):**
  * `python run.py status`: **`14/14`** mục hoàn thành.
  * `python run.py s3 check`: **`19/19`** checks pass.
  * `python run.py grade`: **`67/67`** điểm ước tính phần script (**S1:** `25/25`, **S2:** `30/30`, **S3:** `12/12`), **0 cảnh báo `FROZEN`** (lưu ý mục tiêu speed-up GPU đang ở trạng thái chưa hiệu chuẩn chung theo `RUBRIC.md`).
  * **Phần TA chấm (`33` điểm + vấn đáp 2 phút):** Chưa có điểm chính thức cho tới khi TA đọc phân tích và chấm vấn đáp.
  * **Bonus local GPU (`+1` điểm):** Đã tự cấu hình PyTorch `2.6.0+cu124` chạy trên RTX 3050 Ti local với verification ladder đầy đủ (`nvidia-smi` $\rightarrow$ `run.py check env` $\rightarrow$ `s1 profile/bench` $\rightarrow$ `results/s1.json`).
* **Khai báo sử dụng công cụ AI (theo [RULES.md](../../RULES.md)):**
  * **Công cụ:** Trợ lý AI trong IDE (Antigravity).
  * **Mục đích sử dụng:** Hỗ trợ rà soát môi trường Windows/Python/CUDA, gợi ý cấu trúc code tối ưu `pipeline.py`, `executors.py`, `shard.py`, `policy_queue`, dựng khung YAML `design.yaml` / manifests Kubernetes và hệ thống hóa bảng biểu tổng hợp số liệu báo cáo.
  * **Phần tự kiểm chứng & tự thực hiện:** Tự xác lập dự đoán ban đầu trước khi chạy matrix (`580bd45`), tự chạy toàn bộ lệnh đo benchmark/profiler/simulation/grader trên máy thật để xác nhận mọi con số trong `results/` đều nguyên bản (không chỉnh tay JSON), kiểm tra chéo công thức sizing và toàn vẹn `FROZEN.sha256` để sẵn sàng bảo vệ trong phần vấn đáp.

---

## 7. Tài liệu tham khảo

* Tài liệu đề bài trong repo: [docs/s1-gpu.md](../../docs/s1-gpu.md), [docs/s2-cluster.md](../../docs/s2-cluster.md), [docs/s3-design.md](../../docs/s3-design.md).
* PyTorch Automatic Mixed Precision (`torch.amp`) & `channels_last` Memory Format documentation: https://pytorch.org/docs/stable/amp.html
* Python `multiprocessing` `spawn` & `concurrent.futures` / `asyncio.Semaphore` documentation: https://docs.python.org/3.11/library/multiprocessing.html
* Kubernetes Probes (`readinessProbe` / `startupProbe`) & KEDA ScaledObject documentation: https://keda.sh/docs/
