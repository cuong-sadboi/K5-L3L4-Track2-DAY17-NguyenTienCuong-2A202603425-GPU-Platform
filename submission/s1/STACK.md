# S1 · Stack phần cứng đến framework

> Dữ liệu xác minh trực tiếp từ [results/env.json](../../results/env.json) và [results/local.json](../../results/local.json) trên máy cá nhân chạy Windows 10.

## 1. Chuỗi Stack trên máy đo thực tế

```mermaid
flowchart TB
  APP["1. Ứng dụng & Pipeline<br/>lab/s1/pipeline.py (ResNet-18, 64×64, CIFAR-10k)"]
  FW["2. Deep Learning Framework<br/>Python 3.11.9 · PyTorch 2.6.0+cu124 · torchvision 0.21.0+cu124"]
  LIB["3. Thư viện CUDA & Tối ưu nhân<br/>CUDA Runtime 12.4 (torch_cuda) · cuDNN 90100"]
  DRV["4. GPU Driver (User/Kernel Mode)<br/>NVIDIA Driver 551.76 (WDDM)"]
  HW["5. Phần cứng GPU<br/>NVIDIA GeForce RTX 3050 Ti Laptop GPU · 4096 MiB VRAM · Compute Capability 8.6 (sm_86, Ampere)"]
  APP --> FW --> LIB --> DRV --> HW
```

| Tầng | Thành phần đo được từ `results/env.json` | Vai trò trong pipeline S1 |
|---|---|---|
| **Phần cứng** | `NVIDIA GeForce RTX 3050 Ti Laptop GPU` (`4096 MiB`), `capability: [8, 6]` (`sm_86`), CPU 8 luồng logic | Chạy các kernel tính toán song song và Tensor Cores FP16 (Ampere) |
| **Driver** | NVIDIA Driver `551.76` (hỗ trợ tối đa CUDA `12.4` qua `nvidia-smi`) | Giao tiếp giữa ứng dụng user-space (`nvcuda.dll`) và phần cứng GPU |
| **CUDA / cuDNN** | `torch_cuda: "12.4"`, `cudnn: 90100` | Cung cấp runtime quản lý stream/memory và kernel tối ưu cho `Conv2d` / `BatchNorm` |
| **Framework & Python** | `Python 3.11.9`, `torch 2.6.0+cu124`, `OS: Windows 10 (AMD64)` | Điều phối DataLoader, autograd, `torch.amp.autocast`, `channels_last` |

---

## 2. Trả lời hai câu hỏi về tương thích Stack

### Câu hỏi 1: Một wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?

* **Lỗi gặp phải:** PyTorch sẽ báo lỗi `cudaErrorInsufficientDriver` — thông báo điển hình từ PyTorch là:
  `RuntimeError: The NVIDIA driver on your system is too old (found version ...). Please update your GPU driver...` (hoặc `torch.cuda.is_available()` trả về `False` / lỗi khi khởi tạo context CUDA đầu tiên).
* **Tầng xảy ra lỗi:** Lỗi nằm ở **ranh giới giữa CUDA Runtime (tầng thư viện `libcudart` đi kèm bên trong wheel PyTorch) và NVIDIA GPU Driver (`libcuda` / `nvcuda.dll` trên máy host)**. CUDA Driver giữ tính tương thích ngược (*backward compatibility*), nhưng một CUDA Runtime mới hơn yêu cầu phiên bản Driver tối thiểu tương ứng mới hiểu được các lời gọi API/ABI mới.
* **Thực tế trên máy này:** Driver `551.76` hỗ trợ CUDA tối đa `12.4`, khớp với wheel `torch==2.6.0+cu124`, nên kiểm tra `run.py check env` đạt `cuda_available: true`.

### Câu hỏi 2: Một image chỉ build cho `sm_90` chạy trên GPU của bạn (`sm_86`) sẽ ra sao?

* **Hiện tượng & Lỗi:** Khi chạy các CUDA kernel được biên dịch riêng cho kiến trúc Hopper (`sm_90`), RTX 3050 Ti kiến trúc Ampere (`sm_86`) sẽ thất bại với lỗi:
  `RuntimeError: CUDA error: no kernel image is available for execution on the device` (`cudaErrorNoKernelImageForDevice`).
* **Nguyên nhân:** Mã máy GPU (**SASS** — *Streaming ASSembler*) gắn chặt với từng thế hệ kiến trúc vi xử lý (SM). Mã SASS của `sm_90` có tập lệnh và cấu trúc phần cứng mới mà nhân `sm_86` không giải mã được. Nếu image chỉ đóng gói cubin SASS của `sm_90` mà không kèm **PTX** (*Parallel Thread Execution*) tương thích ngược hoặc bản build fatbin cho `sm_86`, trình điều khiển CUDA không thể JIT-compile kernel phù hợp để thực thi trên GPU `sm_86`.
