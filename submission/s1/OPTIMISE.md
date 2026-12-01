# S1 · Báo cáo Profile & Tối ưu Pipeline trên một GPU

> Toàn bộ phép đo chạy trên **NVIDIA GeForce RTX 3050 Ti Laptop GPU (4096 MiB)**, dữ liệu `data/cifar10k.npz` (10,000 ảnh train + 2,000 ảnh test), mã nguồn trong [lab/s1/pipeline.py](../../lab/s1/pipeline.py). Ngưỡng kiểm soát chất lượng: `agreement >= 0.98` và `loss_tail_mean <= 1.15 × 1.8886 = 2.1719`.

---

## 1. Chẩn đoán Baseline bằng Profiler (trước khi sửa code)

Chạy `python run.py s1 profile --tag baseline` ([profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json)) và `python run.py s1 bench --tag baseline` ([bench_baseline.json](../../results/s1/bench_baseline.json)):

* **Thời gian chờ dữ liệu (`data_wait_ms`):** **`17.71 ms / step`** (`28.6%` thời gian step — `enumerate(DataLoader)` chiếm `22.77%` CPU total, `655.4 ms` trên 35 step active).
* **Thời gian truyền & tính toán (`compute_ms`):** **`44.24 ms / step`** (`71.4%` thời gian step).
* **Nút thắt quan sát được ở baseline:**
  1. **Tiền xử lý CPU đơn luồng từng ảnh:** `NUM_WORKERS = 0`, mỗi `__getitem__` tạo đối tượng `PIL.Image`, resize `32×32 → 64×64`, `ToTensor()`, `Normalize()` trên CPU rồi truyền `float32` qua PCIe (nặng gấp 4× `uint8`).
  2. **Batch quá nhỏ (`BATCH_SIZE = 16`, `INFER_BATCH = 16`):** GPU RTX 3050 Ti 4 GB bị đói việc (*kernel launch overhead* lấn át tính toán); phải chạy tới `625` step train và `125` batch infer.
  3. **Đồng bộ CPU–GPU mỗi step (`loss.item()`):** Chặn pipeline bất đồng bộ CPU–GPU liên tục trong vòng lặp train.
  4. **Chạy hoàn toàn `fp32` (`NCHW`):** Chưa khai thác được Tensor Cores FP16 trên kiến trúc Ampere (`sm_86`).

---

## 2. Bảng tổng hợp các lượt đo (mỗi tag chỉ đổi một yếu tố)

| Tag | Commit | Thay đổi | Train (img/s) | Speed-up Train | `loss_tail_mean` | Infer (img/s) | Speed-up Infer | p50 / p95 (ms) | Cold Start (s) | Agreement |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | `442ce30` | Starter gốc | 667.4 | 1.00× | 1.8886 | 1778.0 | 1.00× | 3.78 / 5.93 | 0.165 | 1.0000 |
| `workers_spawn` | `038a6cb` | Chỉ đổi `NUM_WORKERS=4` *(không giúp ích)* | 225.1 | 0.34× | 1.8468 | 65.9 | 0.04× | 5.01 / 28.39 | 27.915 | 1.0000 |
| `gpu_preproc` | `22e4b1e` | Vector `uint8` RAM + resize/norm GPU + `pin_memory` + bỏ `.item()` | 962.3 | 1.44× | 1.8888 | 2766.1 | 1.56× | 4.44 / 7.45 | 0.211 | 0.9960 |
| `batch_size` | `fc5e35c` | `BATCH_SIZE=64` (`lr=0.10`), `INFER_BATCH=256` | **2242.4** | **3.36×** | 2.0368 | 10134.9 | 5.70× | 22.07 / 22.85 | 0.266 | 0.9960 |
| `amp_cl` *(export)* | `e42e70e` | `fp16` AMP + `channels_last` + `cudnn.benchmark` | 1074.9 | 1.61× | 2.1319 | **18953.8** | **10.66×** | 10.88 / 12.57 | 0.370 | 0.9925 |

---

## 3. Phân tích từng lượt thay đổi

### Lượt 1 (`workers_spawn` — thay đổi KHÔNG giúp ích, bắt buộc giữ để giải thích)
* **Giả thuyết trước khi sửa:** `data_wait_ms` là `17.71 ms`, thử tăng `NUM_WORKERS = 4` để giải phóng CPU chuẩn bị ảnh song song.
* **Số đo thực tế ([bench_workers_spawn.json](../../results/s1/bench_workers_spawn.json)):**
  * Train tụt từ `667.4` xuống **`225.1 img/s`** (`0.34×`, epoch tăng từ `14.98s` lên `44.43s`).
  * Infer tụt từ `1778.0` xuống **`65.9 img/s`** (`0.04×`), `cold_start_s` nhảy vọt từ `0.165s` lên **`27.915s`**, `p95` vọt lên `28.39 ms`.
* **Vì sao thất bại:** Trên Windows dùng cơ chế **`spawn`**, mỗi lần tạo `DataLoader` (1 lần ở train + 2 lần ở infer warmup/timed = 12 tiến trình worker mới), mỗi worker phải khởi chạy interpreter Python riêng, import lại `torch`/`torchvision` và load lại file `cifar10k.npz` (`34 MB`). Với tập dữ liệu nhỏ và `BATCH_SIZE = 16`, chi phí spawn tiến trình và IPC pickle tensor vượt xa `17.71 ms/step` tiền xử lý ảnh. **Kết luận:** giữ `NUM_WORKERS = 0` và bỏ PIL khỏi CPU là hướng đúng.

### Lượt 2 (`gpu_preproc` — xóa nút thắt data wait & CPU–GPU sync)
* **Nút thắt nhắm tới:** Chi phí đọc `.npz` lặp lại, PIL resize từng ảnh trên CPU, truyền `float32` qua PCIe và `loss.item()` chặn đồng bộ ở cả 625 step.
* **Thay đổi:** Cache `cifar10k.npz` dưới dạng tensor `uint8` `(N, 3, 32, 32)` trong RAM; dùng `__getitems__` lấy nguyên batch + `pin_memory=True` + `non_blocking=True`; thực hiện `TF.resize(..., BILINEAR, antialias=True)` và chuẩn hóa `MEAN/STD` trên GPU; gom `loss.detach()` trên GPU rồi chuyển sang CPU 1 lần cuối epoch.
* **Kết quả ([bench_gpu_preproc.json](../../results/s1/bench_gpu_preproc.json)):** Train tăng lên **`962.3 img/s` (`1.44×`)**, Infer tăng lên **`2766.1 img/s` (`1.56×`)**, `loss_tail_mean = 1.8888` gần như giữ nguyên tuyệt đối so với baseline, `agreement = 0.9960`.

### Lượt 3 (`batch_size` — tăng độ bão hòa GPU)
* **Nút thắt nhắm tới:** Batch `16` chỉ chiếm một phần rất nhỏ năng lực SM của RTX 3050 Ti; chi phí gọi kernel và truyền từng batch nhỏ chiếm tỷ trọng lớn.
* **Thay đổi:** Tăng `BATCH_SIZE = 64` (điều chỉnh `lr = 0.10` để bù số step giảm từ `625` xuống `157` trong 1 epoch), và tăng `INFER_BATCH = 256` (8 batch cho 2,000 ảnh test).
* **Kết quả ([bench_batch_size.json](../../results/s1/bench_batch_size.json)):**
  * Train đạt đỉnh **`2242.4 img/s` (`3.36×`, chỉ còn `4.46s/epoch`)**, `loss_tail_mean = 2.0368` (dưới ngưỡng `2.1719`).
  * Infer nhảy vọt lên **`10134.9 img/s` (`5.70×`)**, nhưng `p50/p95` tăng lên `22.07 / 22.85 ms` vì mỗi batch xử lý gấp 16 lần số ảnh.

### Lượt 4 (`amp_cl` — kích hoạt Tensor Cores FP16 + `channels_last`, bản export chính thức)
* **Nút thắt nhắm tới:** Pipeline đã hết nghẽn dữ liệu nhưng vẫn tính tích chập ResNet-18 bằng `fp32` chuẩn `NCHW`.
* **Thay đổi:** Bật `torch.backends.cudnn.benchmark = True`, chuyển mô hình và tensor 4D sang `torch.channels_last`, bật `torch.amp.autocast("cuda", dtype=torch.float16)` cùng `GradScaler` cho train và `autocast` FP16 cho infer.
* **Kết quả ([bench_amp_cl.json](../../results/s1/bench_amp_cl.json), export ra [results/s1.json](../../results/s1.json)):**
  * **Infer đạt `18953.8 img/s` (`10.66×` baseline)**, `p50` giảm từ `22.07 ms` xuống **`10.88 ms`**, `p95` giảm gần một nửa từ `22.85 ms` xuống **`12.57 ms`**, `agreement = 0.9925` ($\ge 0.98$), `T_cold_s = 0.370s`.
  * **Tại sao Train ở `amp_cl` (`1074.9 img/s`) chậm hơn `batch_size` (`2242.4 img/s`)?** Với ResNet-18 trên ảnh nhỏ `64×64` và `BATCH_SIZE = 64`, mỗi bước tính GPU rất ngắn, nên chi phí Python/CUDA của `GradScaler` (kiểm tra `inf/nan`, unscale gradient, cập nhật scale factor) cộng thêm chi phí chuyển định dạng `channels_last` và autotune `cudnn.benchmark` trong 1 epoch ngắn vượt quá lợi ích tính toán FP16 ở chiều backward. Ngược lại ở **inference**, không có `GradScaler` hay backward nên Tensor Cores + `channels_last` phát huy tối đa, đẩy tốc độ lên **gần 19,000 img/s**.

---

## 4. Trả lời câu hỏi tự kiểm

1. **Nếu chỉ được sửa một thứ duy nhất:** Tăng batch size kết hợp bỏ CPU PIL resize (hoặc tăng `INFER_BATCH` lên `256`) vì profiler baseline cho thấy ở `bs=16`, GPU chỉ chạy các kernel siêu nhỏ (`17.7 ms` đợi data + `44.2 ms` compute cho vỏn vẹn 16 ảnh); gom batch lớn lấp đầy SM ngay lập tức cho mức tăng `3.36×` train và `5.70×` infer.
2. **Throughput tăng thì p95 latency tăng hay giảm? Chọn batch nào cho SLO `200 ms`?**
   * Nếu tăng throughput bằng **tăng batch size** (`16 → 256` ở lượt `batch_size`), mỗi batch chứa nhiều ảnh hơn nên `p95` **tăng** (`5.93 ms → 22.85 ms`). Nếu tăng throughput bằng **tối ưu kernel/FP16** ở cùng batch size (`batch_size → amp_cl`, cùng `bs=256`), `p95` **giảm** (`22.85 ms → 12.57 ms`).
   * Với dịch vụ có SLO `200 ms` ở Phần ③, batch `256` (`p95 = 12.57 ms`, cộng thêm mạng/queue vẫn rất xa ngưỡng `200 ms`) hoặc dynamic batching giới hạn `max_batch = 128–256` với timeout chờ ghép batch `5–10 ms` là tối ưu nhất giữa thông lượng và độ trễ.
3. **Cold start thực tế là bao nhiêu và gồm gì?** `T_cold_s = 0.370s` trong [results/s1.json](../../results/s1.json), bao gồm thời gian dựng mô hình ResNet-18, load `state_dict` lên CPU/GPU, chuyển `channels_last`, đẩy và chạy pass warmup trên batch đầu tiên (cộng chi phí chọn thuật toán của `cudnn.benchmark` ở lần chạy đầu).
