# LogiX-VN 100× · Hệ thống phân loại ảnh kiện hàng thời gian thực

> Thiết kế mở rộng từ 1 trạm phân loại (1 GPU) lên **100 trung tâm phân loại toàn quốc**, đồng bộ hoàn toàn với [design.yaml](design.yaml) và 3 manifest trong [manifests/](manifests/). Các số đo nền trích trực tiếp từ [results/s1.json](../../results/s1.json) và [results/s2.json](../../results/s2.json).

---

## 1. Ứng dụng và tải

* **Ứng dụng & người dùng:** Hệ thống camera trên băng chuyền tại các trung tâm phân loại của **LogiX-VN**. Mỗi kiện hàng đi qua cổng chụp ảnh (ResNet-18 `64×64`, 10 nhóm tuyến/hàng hóa) cần trả về nhãn phân loại trước khi kiện chạm cánh tay gạt cơ khí.
* **Đường đi của 1 request:** `Camera băng chuyền` $\rightarrow$ `ingest-gateway` (kiểm tra kích thước, gán khóa định tuyến `parcel_id`, đẩy vào hàng đợi / gọi inference) $\rightarrow$ `parcel-classifier-gpu` (gom dynamic batch, tiền xử lý `uint8` + `fp16 channels_last` trên GPU, trả logits) $\rightarrow$ `Bộ điều khiển cánh tay gạt`.
* **Giả định tải & lý do:**
  * **Quy mô 100×:** 100 trung tâm $\times$ trung bình 12 làn băng chuyền hoạt động đồng thời $\times$ 10 kiện/giây vào giờ cao điểm Flash-Sale = **`peak_rps = 12,000` req/s**.
  * **Mức chênh cao điểm / trung bình:** **`peak_to_avg = 4.0`** (tải trung bình cả ngày là `3,000 req/s`, thấp điểm ban đêm ~`800–1,000 req/s`).
  * **SLO:** **`slo_p95_ms = 200 ms`** — khoảng cách vật lý từ camera tới cần gạt là ~`0.5 m` trên băng chuyền `1.5–2.0 m/s` (tổng cửa sổ ~`250–330 ms`), nên toàn bộ quá trình mạng + hàng đợi + suy luận phải xong trong `200 ms` ở phân vị 95.
  * **Kịch bản dự phòng nếu giả định sai (tải tăng gấp 3 trong 5 phút):** Ở mức `36,000 req/s`, tầng GPU cần `12` bản sao thay vì `4`. Nếu cluster không đủ GPU ngay lập tức, `ingest-gateway` kích hoạt giảm tải có kiểm soát (chuyển các kiện có mã vạch đọc được qua luồng barcode truyền thống không cần model thị giác và mở rộng `max_batch` tạm thời lên `256`).

---

## 2. Nút thắt nằm ở đâu, và bạn biết bằng cách nào

1. **Nút thắt 1 — Tiền xử lý ảnh CPU & cấp phát worker (`CPU/IPC-bound`, dẫn chứng S1 & S2):**
   * Ở S1, giữ PIL resize trên CPU khiến thời gian chờ data chiếm `17.71 ms/step` ([profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json)); mở thêm `NUM_WORKERS=4` trên Windows `spawn` (`workers_spawn`) còn làm infer sụt xuống **`65.9 img/s`** và `cold = 27.915s`. Do đó ở production, **không spawn worker đọc từng ảnh trên CPU** mà đẩy raw bytes / `uint8` vào GPU xử lý vector hóa.
   * Ở S2, scaling pure-Python (`w1`) chỉ đạt đỉnh **`1.73×` ở `4` process** rồi tụt xuống `1.54×` ở `8` process (`s` Amdahl tăng từ `0.359` lên `0.601`), chứng minh các tác vụ kiểm tra/định tuyến nên giữ nhẹ (IO/C extension hoặc Go/async) thay vì nặng logic Python.
2. **Nút thắt 2 — Định tuyến & lệch tải kho (`Skew-bound`, dẫn chứng S2 `shard.json`):**
   * Thực nghiệm S2 cho thấy chia theo mã kho (`HCM`, `HN`...) gây lệch tải tới `> 2.0×` vì kho HCM chiếm 45% lượng kiện. Phải dùng hàm băm tất định (`blake2b`) trên toàn bộ `parcel_id` để đưa `imbalance` xuống **`1.03×`** ([shard.json](../../results/s2/shard.json)).
3. **Nút thắt 3 — Tín hiệu autoscale & Compute GPU (`IO/Queue-bound` vs `GPU-bound`, dẫn chứng S1 & S2):**
   * Từ S1 (`amp_cl`), 1 GPU đạt **`X_gpu_img_s = 18,953.81 img/s`** tại `batch = 256` với `p95 = 12.57 ms` và `T_cold_s = 0.370s` ([results/s1.json](../../results/s1.json)).
   * Từ S2, worker IO-bound chỉ dùng tối đa `15%` CPU nên HPA theo CPU đứng yên và làm **`cpu_policy_p95_wait_s` vọt lên `206 s`**, trong khi `policy_queue` giữ **`queue_policy_p95_wait_s = 1.0 s`** ([results/s2.json](../../results/s2.json)).

---

## 3. Sizing (khớp chính xác với [design.yaml](design.yaml))

Công thức chuẩn:
$$\text{replicas\_peak} = \left\lceil \frac{\lambda \cdot \text{share}}{X \cdot \rho} \right\rceil, \qquad L = \lambda_{\text{tier}} \cdot W, \qquad \text{Headroom}_{\text{cold}} = \lambda \cdot T_{\text{cold}}$$

| Tầng | `share` | $X$ (`per_replica_rps`) | $\rho$ (`target_util`) | `replicas_peak` | `replicas_min` | $W$ (`latency_s`) | $L = \lambda W$ (`in_flight`) | $T_{\text{cold}}$ (`cold_start_s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ingest-gateway`** | `1.0` | `1,000` | `0.7` | $\lceil 12000 / 700 \rceil = \mathbf{18}$ | `4` | `0.015 s` | `180.0` req | `5.0 s` |
| **`parcel-classifier-gpu`** | `1.0` | `4,500` | `0.7` | $\lceil 12000 / 3150 \rceil = \mathbf{4}$ | `2` | `0.025 s` | `300.0` req | `15.0 s` |

* **Giải thích chọn $X = 4,500\text{ req/s}$ cho 1 GPU T4 (thay vì `18,953.81 img/s` đo ở S1):**
  * Số đo S1 (`18,953.81 img/s`) đo trên batch cố định `256` đã nằm sẵn trong RAM local. Trong thực tế serving có giải mã JPEG/network gRPC và giới hạn thời gian gom batch (`max_wait = 8–10 ms`, kích thước batch thực tế ~`64–128`), cộng hệ số an toàn trên T4 (Turing) so với RTX 3050 Ti (Ampere), ta lấy mức bảo thủ ~`24%` thông lượng đỉnh = **`4,500 req/s` / GPU**.
* **Tính Headroom cho Cold Start ($\lambda \cdot T_{\text{cold}}$):**
  * Với tầng GPU, thời gian khởi động pod Kubernetes thực tế gồm pull/mount image + khởi tạo CUDA/PyTorch + warmup model (`0.370s` đo ở S1) tổng cộng **`T_cold = 15.0 s`**.
  * Khi có burst lên tới `12,000 req/s` trong lúc scale từ `2` lên `4` GPU: tổng lượng request đến trong `15s` là $12,000 \times 15 = 180,000$ req; 2 GPU đang chạy sẵn (`replicas_min = 2`, ngưỡng max `2 × 4,500 = 9,000 req/s`) gánh được $135,000$ req; lượng tồn đọng tối đa cần queue hấp thụ là $(12,000 - 9,000) \times 15 = \mathbf{45,000}$ **request** (tương đương ~`45 MB` ảnh `64×64` hoặc ~`4.5 s` xả sạch sau khi 2 GPU mới Ready). Kết hợp buffer hàng đợi và quy tắc dự phòng `ρ = 0.7`, hệ thống không rớt request nào.

---

## 4. Kiến trúc hệ thống

```mermaid
flowchart LR
  CAM["100 Hubs Camera<br/>(peak λ = 12,000 rps)"] -->|"HTTP/gRPC + uint8/JPEG"| ING["Tier 1: ingest-gateway<br/>Deployment (4..18 pods)<br/>HPA: http_requests_in_flight<br/>(L=180, W=15ms)"]
  ING -->|"Shard theo blake2b(parcel_id)<br/>imbalance ≤ 1.03×"| Q["Partitioned Queue / Batch Buffer<br/>(Headroom ≥ 45k msgs)"]
  Q -->|"KEDA ScaledObject<br/>metric: parcel_queue_depth"| GPU["Tier 2: parcel-classifier-gpu<br/>Deployment (2..4 pods, max 6)<br/>1× NVIDIA T4 / pod (FP16 + channels_last)<br/>(L=300, W=25ms, T_cold=15s)"]
  GPU -->|"Label + confidence (< 200ms p95)"| ARM["PLC / Cánh tay gạt"]
```

* **Loại workload & tín hiệu scale:**
  * `ingest-gateway` là **K8s `Deployment`** chạy stateless, scale bằng **HPA v2 theo `http_requests_in_flight`** (trung bình 20 request đồng thời/pod).
  * `parcel-classifier-gpu` là **K8s `Deployment`** kết hợp **KEDA `ScaledObject` theo `parcel_queue_depth` (`threshold: 1500`)** với `cooldownPeriod: 60s`.
  * **Tại sao KHÔNG scale theo CPU?** Bằng chứng ở S2 cho thấy tác vụ chờ IO/GPU không đẩy CPU lên cao (worker IO-bound chỉ đạt `15%` CPU khi nghẽn 100%, khiến HPA theo CPU không kích hoạt và `p95_wait_s` vọt lên `206s`). Chỉ `queue_depth` mới phản ánh trực tiếp độ trễ sắp vi phạm SLO.

---

## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào

* **Loại & số lượng:** **`NVIDIA T4` (16 GB VRAM, Turing Tensor Cores FP16)**, cần tối thiểu **`2` GPU** (chạy thường trực/warm standby) và **`4` GPU ở peak** (giới hạn KEDA `maxReplicaCount: 6` để dự phòng spike bất thường).
* **Chiến lược chia sẻ — `dedicated` (1 GPU nguyên vẹn / pod):**
  * Ở cấu hình 4 replica đỉnh (`4` T4), mỗi GPU nhận tới `3,000–4,500 req/s` ở batch `128–256`, độ bão hòa compute đã cao (~`70%` target util). Dùng **dedicated** giúp cô lập hoàn toàn nhiễu tail latency (không bị tranh chấp băng thông bộ nhớ/SM như `time-slicing`, và T4 không hỗ trợ `MIG` phần cứng như A100).
* **Quản trị đa nhóm (Multi-team Quota với Kueue):**
  * Nếu cụm dùng chung với đội train model hoặc đội OCR hóa đơn, chia node pool T4 qua **Kueue**: cấp `ClusterQueue` `nominalQuota: 4 GPU` cho team `sorting-prod` (mức ưu tiên cao nhất, không bị thu hồi), cho phép team batch/training mượn phần GPU nhàn rỗi (`borrowing`) ở giờ thấp điểm và **preempt** ngay khi `sorting-prod` vào giờ Flash-Sale.

---

## 6. Manifest Kubernetes ([submission/s3/manifests/](manifests/))

Đã tách thành **3 file YAML** hợp lệ (kiểm qua `run.py s3 check` đạt `19/19`):
1. [01-ingest-deployment.yaml](manifests/01-ingest-deployment.yaml): `Deployment` + `Service` cho `ingest-gateway` (khai báo CPU/RAM requests-limits, bật cấu hình `SHARD_KEY_MODE=parcel_id_blake2b`, `readinessProbe` `/healthz`).
2. [02-gpu-classifier-deployment.yaml](manifests/02-gpu-classifier-deployment.yaml): `Deployment` + `Service` cho `parcel-classifier-gpu` (cấu hình `FP16`, `channels_last`, `MAX_BATCH_SIZE=256`, **`nvidia.com/gpu: 1` số nguyên** ở cả `requests` và `limits`, có `startupProbe` + **`readinessProbe` `/readyz`** chỉ pass sau khi load xong ResNet-18 và chạy xong warmup pass `WARMUP_BEFORE_READY=true`).
3. [03-queue-autoscaler.yaml](manifests/03-queue-autoscaler.yaml): KEDA `ScaledObject` scale tầng GPU theo `parcel_queue_depth` (`min=2`, `max=6`, `pollingInterval=5s`, `cooldownPeriod=60s`) và `HorizontalPodAutoscaler` cho tầng ingest (`min=4`, `max=18`).

---

## 7. Khi nó hỏng (3 tình huống đặc thù của LogiX-VN)

| Tình huống hỏng (`what`) | Phát hiện bằng gì (`detect`) | Phản ứng & giảm tác động (`respond`) |
|---|---|---|
| **1. Burst Flash-Sale vượt headroom $\lambda \cdot T_{\text{cold}}$** khi pod GPU mới đang `Running` nhưng chưa `Ready` (`15s` cold start). | Alert Prometheus `parcel_queue_depth > 3000` hoặc `p95_queue_wait_s > 1.5s` trong `10s` kèm `kube_pod_status_ready == 0`. | Duy trì sẵn `replicas_min = 2` pod GPU ấm (`9,000 req/s`), nâng dynamic batch tối đa lên `256` để tăng thông lượng gấp đôi tức thời và pre-scale theo hàng đợi. |
| **2. Camera tại trạm gửi ảnh lỗi / quá kích thước** (sai firmware độ phân giải `4K` thay vì `64×64`), gây timeout giải mã hoặc CUDA OOM chết pod GPU. | Tỷ lệ HTTP `415/422` ở `ingest-gateway` tăng vọt hoặc bộ đếm `OOMKilled` / `CUDA error` trên `parcel-classifier-gpu`. | `ingest-gateway` kiểm tra kích thước & dung lượng (`MAX_IMAGE_BYTES = 2MB`) trước khi đẩy vào queue; đẩy frame lỗi vào dead-letter queue và định tuyến kiện sang làn thủ công không làm sập GPU. |
| **3. Lệch tải theo kho vùng (Mega-hub HCM bùng đơn)** làm nghẽn cục bộ một phân vùng hàng đợi/worker. | Độ trễ hàng đợi (`consumer lag`) giữa các shard lệch `> 1.25×` trung vị và `p95_wait_s` tăng riêng một nhánh. | Cấm shard theo tiền tố kho (`HCM`/`HN`), dùng khóa băm toàn bộ `parcel_id` bằng `blake2b` (như kiểm chứng `imbalance 1.03×` ở S2) và cân bằng lại consumer pods. |

---

## 8. Chi phí và một phương án rẻ hơn

* **Đơn giá tham chiếu:** **`$0.526 / GPU-giờ`** (chuẩn AWS `g4dn.xlarge` 1× NVIDIA T4 on-demand).
* **Chi phí vận hành hàng ngày:**
  * **Mức tối thiểu (`2` GPU chạy 24h):** $2 \times 24 = \mathbf{48.0\text{ GPU-giờ/ngày}} \approx \$25.25/\text{ngày}$.
  * **Mức đỉnh quy đổi 24h (`4` GPU):** $4 \times 24 = \mathbf{96.0\text{ GPU-giờ/ngày}} \approx \$50.50/\text{ngày}$.
  * **Mức thực tế trung bình theo tải ngày** (2 GPU nền + thêm 2 GPU trong ~6 giờ cao điểm = **`60 GPU-giờ/ngày`** $\approx \$31.56/\text{ngày}$): với tổng lưu lượng trung bình $3,000\text{ req/s} \times 86,400\text{ s} = 259,200,000\text{ req/ngày}$, chi phí GPU là:
    $$\frac{60 \times 0.526}{259{,}200} \approx \mathbf{\$0.000122 / 1{,}000\text{ request}}$$
* **Phương án rẻ hơn & cái giá phải trả:**
  * **Phương án:** Giữ **`2` T4 On-Demand** cho baseline (`48 GPU-h/ngày`) + dùng **Spot GPU (`~$0.16/GPU-h`, rẻ hơn ~70%)** cho `2` replica mở rộng giờ cao điểm (hoặc chuyển đổi mô hình ResNet-18 sang **TensorRT FP16/INT8** trên GPU nhỏ hơn như `L4`/shared MPS). Tiết kiệm được khoảng `~14%–30%` chi phí mở rộng peak (`~$4.4/ngày` riêng phần peak Spot).
  * **Cái giá phải trả:** Node Spot có rủi ro bị cloud thu hồi với thông báo trước `2 phút` giữa giờ Flash-Sale $\rightarrow$ buộc phải chấp nhận độ trễ scale thay thế `T_cold = 15–30s` hoặc dự phòng thêm cơ chế fallback về node On-Demand / tăng `target_util` lên `0.85` trong thời gian chuyển tiếp.
