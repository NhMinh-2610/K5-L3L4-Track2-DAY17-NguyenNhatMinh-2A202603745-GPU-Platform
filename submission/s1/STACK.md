# S1 · Stack phần cứng → phần mềm

> Bằng chứng môi trường: [`results/env.json`](../../results/env.json) (đo trên Kaggle GPU trước khi benchmark S1).

## 1. Chuỗi stack của máy đo S1

```text
┌──────────────────────────────────────────────────────────────────────┐
│ Framework        PyTorch 2.11.0+cu130 · torchvision · Python 3.13.16│
├──────────────────────────────────────────────────────────────────────┤
│ DL Libraries     cuDNN 92700 (9.2.7) · cuBLAS / Tensor Core kernels │
├──────────────────────────────────────────────────────────────────────┤
│ CUDA Runtime     CUDA 13.0 (libcudart đóng gói trong wheel +cu130)  │
├──────────────────────────────────────────────────────────────────────┤
│ CUDA Driver      NVIDIA Driver 580.178.04 (libcuda.so + kernel mod) │
├──────────────────────────────────────────────────────────────────────┤
│ OS / Host        Linux 6.18.55+ (x86_64) · 4 vCPU                   │
├──────────────────────────────────────────────────────────────────────┤
│ Hardware GPU     NVIDIA Tesla T4 · 15360 MiB GDDR6 · Turing (sm_75) │
└──────────────────────────────────────────────────────────────────────┘
```

| Tầng | Giá trị đo được (`results/env.json`) | Ghi chú |
|---|---|---|
| Hardware GPU | `Tesla T4`, `15360 MiB` | Kiến trúc Turing, hỗ trợ FP16 Tensor Core, không có BF16 native |
| Compute Capability | `[7, 5]` (`sm_75`) | Xác định tập lệnh SASS mà GPU thực thi trực tiếp |
| Host / OS | `Linux 6.18.55+`, `x86_64`, `cpu_count: 4` | Số vCPU ít (4) là giới hạn quan trọng khi chọn `num_workers` |
| NVIDIA Driver | `580.178.04` | Cung cấp CUDA Driver API (`libcuda.so`) hỗ trợ CUDA ≤ 13.0 |
| CUDA Runtime (PyTorch) | `13.0` (`torch: 2.11.0+cu130`) | `cuda_available: true`, `torch_hip: null` |
| cuDNN | `92700` | Thư viện tối ưu phép tích chập cho ResNet-18 |
| Python | `3.13.16` | Môi trường chạy notebook Kaggle |

## 2. Trả lời hai câu hỏi về tương thích stack

### Câu 1: Wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi nằm ở tầng nào?

- **Biểu hiện / lỗi:** Khi khởi tạo CUDA (`torch.cuda.is_available()` hoặc gọi `.to("cuda")`), PyTorch phát cảnh báo và trả `cuda_available = False`, hoặc ném `RuntimeError: The NVIDIA driver on your system is too old (found version ...)` / mã lỗi CUDA **`cudaErrorInsufficientDriver` (error 35: "CUDA driver version is insufficient for CUDA runtime version")**.
- **Tầng xảy ra lỗi:** Tại **ranh giới giữa tầng CUDA Runtime (`libcudart` đóng gói trong wheel PyTorch, user-space) và tầng NVIDIA CUDA Driver (`libcuda.so` + kernel driver của host)**. CUDA Driver chỉ tương thích ngược với các bản CUDA Runtime cũ hơn hoặc bằng phiên bản driver hỗ trợ (trừ khi cài thêm gói CUDA Forward Compatibility trên datacenter GPU). Do đó, driver cũ không có các entrypoint/ABI mà CUDA Runtime mới yêu cầu.

### Câu 2: Một image chỉ build cho `sm_90` chạy trên GPU của bạn sẽ ra sao?

- GPU của máy đo là **Tesla T4** với compute capability **`sm_75`** (Turing), thấp hơn `sm_90` (Hopper, ví dụ H100).
- **Biểu hiện / lỗi:** Khi gọi kernel CUDA đầu tiên, PyTorch sẽ dừng với lỗi **`RuntimeError: CUDA error: no kernel image is available for execution on the device`** (`cudaErrorNoKernelImageForDevice`), thường kèm cảnh báo `Tesla T4 with CUDA capability sm_75 is not compatible with the current PyTorch installation` (chỉ liệt kê `sm_90`).
- **Lý do ở tầng kiến trúc:** Mã máy GPU (SASS) gắn chặt với từng đời kiến trúc `sm_XX`. Ngay cả khi binary có kèm mã trung gian PTX cho `compute_90`, cơ chế JIT của driver chỉ biên dịch **tiến lên** đời GPU mới hơn (ví dụ `compute_75` → `sm_90`), **không thể dịch ngược** từ `compute_90` xuống `sm_75` vì `sm_75` thiếu phần cứng và tập lệnh của Hopper (như TMA, FP8 Tensor Core, Warp Group MMA).
