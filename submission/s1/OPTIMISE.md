# S1 · Nhật ký tối ưu pipeline trên một GPU (Tesla T4)

> Bằng chứng: [`results/s1/profile_baseline_summary.json`](../../results/s1/profile_baseline_summary.json), các file [`results/s1/bench_*.json`](../../results/s1/) và file tổng hợp [`results/s1.json`](../../results/s1.json).
> Môi trường: NVIDIA Tesla T4 (15360 MiB, `sm_75`), 4 vCPU, PyTorch `2.11.0+cu130` ([`results/env.json`](../../results/env.json)).

## 1. Bảng tổng hợp các lượt đo

Mọi lượt tối ưu đều thay đổi **đúng một yếu tố** trên [`lab/s1/pipeline.py`](../../lab/s1/pipeline.py), giữ `agreement ≥ 0.98` so với tham chiếu FP32, và có commit riêng theo mốc.

| Tag | Commit | Thay đổi chính | Train (img/s) | Speed-up Train | Epoch (s) | Loss tail (100 bước cuối) | Infer (img/s) | Speed-up Infer | Infer batch | p50 (ms) | p95 (ms) | Cold start (s) | Agreement |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | `0b215fa` | Code gốc (`NUM_WORKERS=0`, `INFER_BATCH=16`, FP32) | 692.84 | 1.00× | 14.43 | 1.8812 | 1685.47 | 1.00× | 16 | 4.09 | 4.21 | 0.183 | 1.0000 |
| `workers2` | `07269bc` | `NUM_WORKERS: 0 → 2` | 959.88 | 1.39× | 10.42 | 1.9004 | 2047.52 | 1.21× | 16 | 4.86 | 5.78 | 0.235 | 1.0000 |
| `infer64` *(export)* | `87c3246` | `INFER_BATCH: 16 → 64` | 964.98 | 1.39× | 10.36 | 1.9168 | **3590.51** | **2.13×** | 64 | 6.57 | **6.72** | **0.301** | 1.0000 |
| `pinmem` | `c7e06a0` | Thêm `pin_memory=True` vào cả 2 DataLoader | **1010.19** | **1.46×** | **9.90** | **1.8699** | 3567.26 | 2.12× | 64 | 6.58 | 9.83 | 0.322 | 1.0000 |
| `amp` | `fe98388` | Thêm `torch.autocast("cuda", fp16)` + `GradScaler` | 890.09 | 1.28× | 11.23 | 1.9533 | 3449.70 | 2.05× | 64 | 6.42 | 9.33 | 0.374 | 0.9995 |

Lượt chốt cuối (`38ad31c`, `S1: select infer64 and export`) quay về cấu hình `infer64` và export sang [`results/s1.json`](../../results/s1.json) vì đạt **throughput inference cao nhất (3590.51 img/s)** với **p95 thấp nhất trong nhóm batch 64 (6.72 ms)** và **cold start 0.301 s**.

## 2. Phân tích từng bước: nút thắt → thay đổi → số trước/sau → vì sao

### Bước 0 · `baseline` (`0b215fa`) — Profile trước khi sửa

- **Bằng chứng profile:** [`results/s1/profile_baseline_summary.json`](../../results/s1/profile_baseline_summary.json) cho thấy:
  - `data_wait_ms = 6.56 ms` (~28.2% tổng thời gian mỗi bước)
  - `compute_ms = 16.70 ms` (~71.8% tổng thời gian mỗi bước)
- **Nút thắt quan sát được:**
  1. **Data loading tuần tự trên main thread (`NUM_WORKERS=0`):** Mỗi ảnh 32×32 được `PIL.Image.fromarray(...).resize((64, 64))` và `ToTensor`/`Normalize` ngay trên luồng chính trước khi đưa sang GPU, làm GPU bị chờ 6.56 ms/bước.
  2. **Batch inference quá nhỏ (`INFER_BATCH=16`):** Với ảnh 64×64 trên Tesla T4 15 GB, batch 16 không đủ lấp đầy SM của GPU; chi phí kernel launch và đồng bộ trên mỗi batch chiếm tỷ trọng lớn, khiến throughput inference chỉ đạt `1685.47 img/s`.

### Bước 1 · `workers2` (`07269bc`) — Giảm thời gian chờ dữ liệu trên CPU

- **Nút thắt thấy trước khi sửa:** `data_wait_ms = 6.56 ms` (~28% thời gian bước) vì `NUM_WORKERS=0` chặn vòng lặp GPU chờ CPU resize ảnh.
- **Thay đổi:** Đổi `NUM_WORKERS = 0` → `NUM_WORKERS = 2` (phù hợp máy Kaggle 4 vCPU, tránh contention nếu tăng quá cao).
- **Số trước / sau:**
  - Train: `692.84 → 959.88 img/s` (**+38.5%**, `1.39×`), thời gian epoch `14.43 s → 10.42 s`, `loss_tail_mean` `1.8812 → 1.9004`.
  - Infer: `1685.47 → 2047.52 img/s` (**+21.5%**, `1.21×`), `p95` `4.21 → 5.78 ms`, `cold_start_s` `0.183 → 0.235 s`.
- **Vì sao:** Hai worker process chuẩn bị và prefetch batch song song với lúc GPU tính toán, che được phần lớn `data_wait_ms`. Cold start tăng nhẹ (+52 ms) do chi phí khởi tạo worker DataLoader.

### Bước 2 · `infer64` (`87c3246`) — Tăng độ bão hòa GPU ở pha inference

- **Nút thắt thấy trước khi sửa:** Ở `workers2`, `INFER_BATCH=16` chỉ đạt `2047.52 img/s` (mỗi batch mất ~4.86 ms p50, phần lớn là overhead gọi kernel CUDA và chuyển batch nhỏ thay vì bão hòa 40 SM của Tesla T4).
- **Thay đổi:** Đổi `INFER_BATCH = 16` → `INFER_BATCH = 64` (giữ nguyên `BATCH_SIZE = 16` cho train để giữ độ ổn định hội tụ).
- **Số trước / sau:**
  - Infer: `2047.52 → 3590.51 img/s` (**+75.4%**, `2.13×` so với baseline), `agreement = 1.0000`.
  - Latency: `p50` `4.86 → 6.57 ms`, `p95` `5.78 → 6.72 ms` (+16.3% latency nhưng số ảnh/batch tăng 4×).
  - Train: gần như không đổi (`959.88 → 964.98 img/s`, +0.5% nhiễu đo) vì `BATCH_SIZE` giữ nguyên.
  - Cold start: `0.235 → 0.301 s` (cấp phát buffer lớn hơn cho batch 64 và warmup kernel lần đầu).
- **Vì sao:** Batch 64 khấu hao chi phí launch kernel cố định trên số ảnh gấp 4 lần, giúp GPU tính hiệu quả hơn hẳn mà p95 vẫn chỉ `6.72 ms` (rất xa ngưỡng SLO 200 ms).

### Bước 3 · `pinmem` (`c7e06a0`) — Thay đổi giúp nhẹ train nhưng **không giúp** inference

- **Nút thắt giả định trước khi sửa:** Sau khi có 2 worker và batch 64, thử tối ưu truyền H2D (Host-to-Device) bằng bộ nhớ page-locked (`pin_memory=True`).
- **Thay đổi:** Thêm `pin_memory=True` vào `train_loader()` và `infer_loader()` (chưa đổi `.to(device)` sang `non_blocking=True`).
- **Số trước / sau:**
  - Train: `964.98 → 1010.19 img/s` (**+4.7%**, đạt đỉnh `1.46×` baseline), `epoch_s` `10.36 → 9.90 s`, `loss_tail_mean` `1.9168 → 1.8699`.
  - Infer: `3590.51 → 3567.26 img/s` (**-0.6%**, không cải thiện), **`p95` tăng vọt từ `6.72 ms` lên `9.83 ms` (+46.3%)**, `cold_start_s` tăng `0.301 → 0.322 s`.
- **Vì sao:** DMA từ pinned memory giúp chuyển tensor nhanh hơn một chút ở train (nhiều bước nhỏ 625 bước/epoch), nhưng vì vòng lặp vẫn gọi `x.to(device)` **đồng bộ** (không có `non_blocking=True`) và mỗi ảnh 64×64 rất nhỏ (`64×64×3×4 B ≈ 48 KB`, cả batch 64 chỉ ~3 MB), chi phí cấp phát/pin trang nhớ ở DataLoader worker làm tăng biến thiên đuôi (`p95`) ở pha inference mà không tăng throughput.

### Bước 4 · `amp` (`fe98388`) — Thay đổi **không giúp ích (làm chậm cả train lẫn infer)**

- **Nút thắt giả định trước khi sửa:** Tesla T4 (`sm_75`) có Tensor Core cho FP16; kỳ vọng bật `torch.autocast("cuda", dtype=torch.float16)` + `GradScaler` sẽ tăng tốc phần tính toán GPU.
- **Thay đổi:** Bọc forward trong `torch.autocast(device_type="cuda", dtype=torch.float16)` cho cả train và infer, dùng `torch.amp.GradScaler("cuda")` khi train (xây trên `pinmem`).
- **Số trước / sau (so với `pinmem`):**
  - Train: **`1010.19 → 890.09 img/s` (-11.9%)**, `epoch_s` tăng `9.90 → 11.23 s`, `loss_tail_mean` tệ hơn nhẹ `1.8699 → 1.9533`.
  - Infer: **`3567.26 → 3449.70 img/s` (-3.3%)** (thấp hơn `infer64` 3.9%), `p95` `9.33 ms`, `cold_start_s` tăng `0.322 → 0.374 s`, `agreement` giảm nhẹ `1.0000 → 0.9995`.
- **Vì sao thay đổi này không giúp gì:**
  1. **Bài toán lúc này không bị nghẽn ở GPU FLOPs:** Với ảnh nhỏ `64×64`, `ResNet-18` và `BATCH_SIZE=16`, thời gian chạy kernel trên T4 đã rất ngắn; phần chi phối là overhead CPU (Python loop, `PIL.resize` trong `__getitem__`, và lệnh `loss.item()` ép CPU–GPU synchronize ở **mọi step** — 625 lần/epoch).
  2. **Overhead của `autocast` + `GradScaler` lớn hơn lợi ích Tensor Core:** Mỗi step phải thêm kiểm tra kiểu dữ liệu ở mức Python dispatcher, chèn các kernel ép kiểu FP32↔FP16 cho các phép không dùng FP16 (BatchNorm, softmax/cross-entropy), và `GradScaler` phải kiểm tra inf/nan + đồng bộ trên GPU.
  3. **Bài học rút ra:** Tối ưu tính toán (AMP/FP16) chỉ phát huy tác dụng sau khi đã gỡ nghẽn CPU/sync (như tăng `BATCH_SIZE` train, bỏ `.item()` mỗi step, chuyển resize/normalize lên GPU hoặc dùng `uint8` transfer) để GPU thực sự bị compute-bound. Do đó ở commit `38ad31c`, bài chọn quay lại `infer64` để export [`results/s1.json`](../../results/s1.json).

## 3. Trả lời các câu hỏi tự kiểm

1. **Nếu chỉ được sửa một thứ duy nhất:** Chọn tăng `INFER_BATCH` (hoặc `NUM_WORKERS=2` cho train). Profile baseline (`data_wait_ms = 6.56 ms` trên `NUM_WORKERS=0`) chỉ ra nút thắt CPU data loading ở train, còn đo thực tế cho thấy tăng `INFER_BATCH: 16 → 64` mang lại bước nhảy throughput inference lớn nhất (`+75.4%` so với `workers2`, `2.13×` so với baseline).
2. **Quan hệ giữa throughput và p95 latency (chọn batch cho SLO 200 ms):** Khi tăng batch từ 16 lên 64, throughput tăng mạnh (`2047.5 → 3590.5 img/s`) trong khi `p95` tăng từ `5.78 ms` lên `6.72 ms`. Vì `6.72 ms` chỉ bằng **3.4% ngân sách SLO 200 ms**, chọn `batch = 64` (hoặc dynamic batching tối đa 64 với max-wait ~10–15 ms ở S3) tận dụng được throughput cao mà vẫn rất an toàn về p95.
3. **Cold start (`T_cold_s = 0.301 s` trong `results/s1.json`):** Gồm thời gian khởi tạo CUDA context, nạp trọng số model lên GPU (`prepare_for_inference`), khởi động worker DataLoader và chạy batch đầu tiên (khởi tạo cuDNN algorithm selection + cấp phát bộ nhớ CUDA caching allocator). Trong môi trường production (S3), cold start thực tế của container/pod còn cộng thêm pull image và load weights từ object storage (vài chục giây).
