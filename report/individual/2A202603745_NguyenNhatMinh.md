# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- **Họ và tên:** Nguyễn Nhật Minh
- **MSSV:** `2A202603745` (khai báo nhất quán trong [`submission/student.txt`](../../submission/student.txt))
- **Lớp:** K5 · Track 2 (dùng chung L3/L4)
- **Email:** `nnhatminh2610@gmail.com`
- **Link repo bài nộp:** https://github.com/NhMinh-2610/K5-L3L4-Track2-DAY17-NguyenNhatMinh-2A202603745-GPU-Platform
- **Ngày học Day17 theo lịch lớp:** Day17 · Track 2
- **Môi trường S1 (GPU):** Kaggle GPU — NVIDIA Tesla T4 (`15360 MiB`, `sm_75`), Driver `580.178.04`, Linux `6.18.55+`, 4 vCPU, Python `3.13.16`, PyTorch `2.11.0+cu130`, cuDNN `92700` ([`results/env.json`](../../results/env.json))
- **Môi trường S2 (laptop):** Windows 11, AMD64, 12 vCPU, Python `3.13.7`, start method `spawn` ([`results/local.json`](../../results/local.json))
- **Nguồn S1:** Số đo GPU thật trên Kaggle Tesla T4, không dùng fixture dự phòng.

---

## 2. Tóm tắt cách làm

Bài thực hành đi tuần tự qua 3 phần và 5 checkpoint (CP1–CP5), lấy số đo phần trước làm đầu vào phần sau:

1. **CP1 (Chuẩn bị):** Xác nhận môi trường GPU trên Kaggle (`results/env.json`), môi trường laptop (`results/local.json`), và đặt MSSV `2A202603745` nhất quán trên cả hai máy.
2. **CP2 / S1 (Một GPU):** Đo `baseline` và profile (`data_wait_ms = 6.56 ms` vs `compute_ms = 16.70 ms`), sau đó sửa từng yếu tố một (`workers2` → `infer64` → `pinmem` → `amp`), giữ `agreement ≥ 0.98`, cuối cùng chọn `infer64` để export sang [`results/s1.json`](../../results/s1.json) (`X_gpu = 3590.51 img/s`, `p95 = 6.72 ms`, `T_cold = 0.301 s`).
3. **CP3–CP4 / S2 (Một cụm trên laptop):** Lưu và commit dự đoán (`ae4cb31`) trước khi chạy `matrix`, lưu lại các lỗi khởi đầu (`9fad40a`), sửa `demo_spawn.py`, `executors.py`, `shard.py` và viết `policy_queue` trong `lab/s2/policy.py`, sau đó đo đủ `matrix` (12/12 ô), `scale` (fit Amdahl `s = 0.362`), `shard` (imbalance `1.031×`), mô phỏng hai policy (`policy_queue` rẻ hơn `policy_cpu` **45.8×** trên seed cá nhân và đạt `0.73×–0.91×` chi phí tham chiếu trên 6/6 public seed), và export [`results/s2.json`](../../results/s2.json).
4. **CP5 / S3 (Thiết kế scale 100×):** Thiết kế hệ thống **LogiX-VN Parcel Vision** ở quy mô 100× (`10,000 req/s` peak, SLO `200 ms`) gồm 3 tầng (`api-gateway-preprocess`, `gpu-resnet18-infer`, `routing-plc-sink`), dẫn số trực tiếp từ `results/s1.json` và `results/s2.json`, kèm 3 manifest Kubernetes/KEDA/Kueue vượt qua `22/22` kiểm tra của `s3 check`.

**Giới hạn bằng chứng:** Ở S1, tốc độ inference đạt `2.13×` (`3590.51 img/s`) so với ngưỡng thực hành tạm thời chưa hiệu chuẩn `3.0×` trên T4 (`GPU_THRESHOLDS_CALIBRATED = False` trong `grader/thresholds.py`) vì pipeline vẫn giữ `PIL.resize` trên CPU và `BATCH_SIZE = 16` ở train; toàn bộ số đo là dữ liệu thật từ Kaggle không chỉnh sửa.

---

## 3. Kết quả và bằng chứng

### S1 — Một GPU

- Phân tích stack: [`submission/s1/STACK.md`](../../submission/s1/STACK.md)
- Nhật ký tối ưu: [`submission/s1/OPTIMISE.md`](../../submission/s1/OPTIMISE.md)
- Kết quả xuất chuẩn: [`results/s1.json`](../../results/s1.json)
- Raw benchmark & profile:
  - [`results/s1/profile_baseline_summary.json`](../../results/s1/profile_baseline_summary.json) (`data_wait_ms = 6.56 ms`, `compute_ms = 16.70 ms`)
  - [`results/s1/bench_baseline.json`](../../results/s1/bench_baseline.json) (commit `0b215fa`: train `692.84 img/s`, infer `1685.47 img/s`, `p95 = 4.21 ms`)
  - [`results/s1/bench_workers2.json`](../../results/s1/bench_workers2.json) (commit `07269bc`: train `959.88 img/s`, infer `2047.52 img/s`)
  - [`results/s1/bench_infer64.json`](../../results/s1/bench_infer64.json) (commit `87c3246` & export `38ad31c`: train `964.98 img/s`, infer **`3590.51 img/s`** `2.13×`, `p95 = 6.72 ms`, `T_cold = 0.301 s`)
  - [`results/s1/bench_pinmem.json`](../../results/s1/bench_pinmem.json) (commit `c7e06a0`: train **`1010.19 img/s`** `1.46×`, infer `3567.26 img/s`, `p95` tăng lên `9.83 ms`)
  - [`results/s1/bench_amp.json`](../../results/s1/bench_amp.json) (commit `fe98388`: train giảm còn `890.09 img/s`, infer giảm còn `3449.70 img/s`, `agreement = 0.9995`)
- **Thay đổi không giúp ích:** `amp` (`torch.autocast` + `GradScaler`) làm chậm cả train (`-11.9%` so với `pinmem`) lẫn infer (`-3.3%`) vì với ảnh `64×64` và `BATCH_SIZE=16`, vòng lặp đang nghẽn ở CPU resize và `loss.item()` sync chứ không nghẽn GPU FLOPs; overhead dispatch và ép kiểu của AMP lớn hơn lợi ích Tensor Core.

### S2 — Cụm worker trên laptop

- Dự đoán ban đầu (lưu trước matrix tại commit `ae4cb31`, giữ nguyên): [`submission/s2/predictions.yaml`](../../submission/s2/predictions.yaml)
- Phân tích chi tiết: [`submission/s2/FINDINGS.md`](../../submission/s2/FINDINGS.md)
- Kết quả tổng hợp: [`results/s2.json`](../../results/s2.json)
- Bằng chứng thành phần:
  - Matrix 12/12 ô (`n = 8`): [`results/s2/matrix.json`](../../results/s2/matrix.json) (`W1 processes 1.94×`, `W2 threads 5.34×`, `W2 processes 0.57×`, `W3 threads 8.90×`, `W3 async 8.84×`)
  - Spawn fix: [`lab/s2/demo_spawn.py`](../../lab/s2/demo_spawn.py), [`results/s2/spawn_fixed.log`](../../results/s2/spawn_fixed.log)
  - Scaling curve W1 (`n = 1, 2, 4, 8`): [`results/s2/scale_w1_processes.json`](../../results/s2/scale_w1_processes.json) (Amdahl `s = 0.362`, tụt tốc từ `n=4` sang `n=8` do chi phí `spawn`)
  - Sharding (`blake2b` + full `parcel_id`): [`lab/s2/shard.py`](../../lab/s2/shard.py), [`results/s2/shard.json`](../../results/s2/shard.json) (`6000/6000` đúng 1 lần, `0` trùng/mất, imbalance `1.031×`)
  - Autoscaler: [`lab/s2/policy.py`](../../lab/s2/policy.py), [`results/s2/autoscale_cpu_sim.json`](../../results/s2/autoscale_cpu_sim.json) (`cost = 20,370.8`, `p95_wait = 124 s`, `scale_changes = 0`) vs [`results/s2/autoscale_queue_sim.json`](../../results/s2/autoscale_queue_sim.json) (`cost = 445.0`, `p95_wait = 1 s`, `slo_violation = 0%`), và kiểm chứng đa kịch bản [`results/s2/policy_validation.json`](../../results/s2/policy_validation.json) (`0.73×–0.91×` chi phí tham chiếu trên 6/6 public seed).

### S3 — Thiết kế scale ứng dụng AI

- Ứng dụng chọn: **LogiX-VN Parcel Vision Sorting Platform (100× Scale)** (`10,000 req/s` peak, `SLO p95 = 200 ms`)
- Đặc tả số liệu (22/22 `s3 check` pass): [`submission/s3/design.yaml`](../../submission/s3/design.yaml)
- Tài liệu thiết kế trả lời đủ 8 câu hỏi: [`submission/s3/DESIGN.md`](../../submission/s3/DESIGN.md)
- Ba manifest triển khai:
  - [`submission/s3/manifests/gpu-infer-deployment.yaml`](../../submission/s3/manifests/gpu-infer-deployment.yaml) (`Deployment`, `Service`, `PodDisruptionBudget`, `nvidia.com/gpu: 1`, `/readyz` readinessProbe)
  - [`submission/s3/manifests/keda-scaledobject.yaml`](../../submission/s3/manifests/keda-scaledobject.yaml) (`ScaledObject` theo `queue_depth` + cron pre-warming)
  - [`submission/s3/manifests/kueue-quota.yaml`](../../submission/s3/manifests/kueue-quota.yaml) (`ResourceFlavor`, `ClusterQueue`, `LocalQueue` cho mượn T4 off-peak)

---

## 4. Quyết định kỹ thuật

1. **Chọn `infer64` thay vì `pinmem` hoặc `amp` để export S1 (`38ad31c`):** Mặc dù `pinmem` đạt tốc độ train cao nhất (`1010.19 img/s`), pha inference lại giảm nhẹ throughput (`3567.26` vs `3590.51 img/s`) và tăng `p95` từ `6.72 ms` lên `9.83 ms`. Vì S3 ưu tiên throughput & p95 inference, chọn `infer64` là hợp lý nhất.
2. **Thiết kế `policy_queue` dùng bảo toàn hàng đợi + chống scale-down sớm (`lab/s2/policy.py`):** Ước lượng tốc độ đến từ `ready * capacity + Δwaiting / Δt`, luôn tính `current = ready + starting` và giữ cửa sổ `max(30, cold_s + 5)` khi không còn `starting`/`waiting`. Nhờ vậy policy hoạt động ổn định cả ở `T_cold = 0.301 s` lẫn `T_cold = 40 s` mà không hard-code seed.
3. **Con số sẵn sàng bảo vệ khi vấn đáp 2 phút — `replicas_peak = 5` GPU Tesla T4 ở S3:**
   - **Nguồn & công thức:** Từ S1 `results/s1.json`, một T4 đạt `3,590.51 img/s` ở `batch=64` (`p95 = 6.72 ms`). Trừ ~16% overhead phục vụ gRPC/Triton còn `X = 3,000 img/s`; chạy ở mức mục tiêu `ρ = 0.70` cho `2,100 img/s/GPU`. Với tải peak `λ = 10,000 img/s`: $\lceil 10{,}000 / (3{,}000 \times 0.70) \rceil = \lceil 4.76 \rceil = 5$ GPU.
   - **Đơn vị:** `img/s` (throughput), không thứ nguyên (`ρ`), `GPU` nguyên (`nvidia.com/gpu: 1`).
   - **Thay đổi khi đầu vào đổi:** Nếu tải peak tăng 1.5× lên `15,000 img/s` → cần $\lceil 15{,}000 / 2{,}100 \rceil = 8$ T4; ngược lại nếu chuyển sang TensorRT tăng `X` lên `5,500 img/s` → giảm xuống $\lceil 10{,}000 / (5{,}500 \times 0.70) \rceil = 3$ T4.

---

## 5. Khó khăn và cách xử lý

- **Lỗi `spawn` đệ quy và `pickle` lambda trên Windows (S2):** Khi chạy `s2 spawn` và `s2 matrix` lần đầu (`9fad40a`), `demo_spawn.py` lỗi do thiếu `if __name__ == "__main__":` và `run_processes` lỗi vì `lambda` không pickle được. Xử lý bằng guard `main()` + `mp.freeze_support()` và hàm top-level `_call_task` kết hợp `functools.partial`; kiểm tra lại đạt 12/12 ô matrix và `spawn_fixed.log` sạch lỗi.
- **Lệch tải và mất/trùng kiện hàng ở `shard` (S2):** Starter code dùng `hash()` tích hợp (khác nhau giữa các process do `PYTHONHASHSEED`) và chia theo mã kho. Xử lý bằng `hashlib.blake2b` trên toàn bộ `parcel_id`; kiểm tra lại đạt `6000/6000` đúng 1 lần, `0` trùng/mất, `imbalance = 1.031×`.
- **Tối ưu AMP không tăng tốc trên T4 (S1):** Ban đầu kỳ vọng FP16 tăng tốc mạnh nhưng thực đo chậm đi (`-11.9%` train). Phân tích lại pipeline chỉ ra nguyên nhân là CPU/sync overhead trên ảnh nhỏ `64×64`, từ đó ghi nhận trung thực làm bài học tối ưu theo dữ liệu.

---

## 6. Tự đánh giá

- **Tiến độ checkpoint:** Hoàn thành đầy đủ **CP1, CP2, CP3, CP4, CP5** (`14/14` mục trên `python run.py status`, `22/22` mục trên `python run.py s3 check`, `0` vi phạm `FROZEN.sha256`).
- **Điểm script ước tính (`python run.py grade`):** **63/67** điểm phần script (chỉ trừ tạm 2 điểm `s1.infer` và 2 điểm `s1.train` theo ngưỡng GPU chưa hiệu chuẩn `GPU_THRESHOLDS_CALIBRATED = False`; đạt tối đa `30/30` S2 và `12/12` S3). Điểm chính thức còn gồm **33 điểm TA** (chấm nội dung + vấn đáp 2 phút) và phần seed ẩn của S2.
- **Khai báo sử dụng công cụ AI:** Có sử dụng trợ lý AI (Codex / Antigravity) để gợi ý cấu trúc code S2, viết test kiểm chứng (`tests/test_s2_solutions.py`), rà soát công thức sizing/manifest S3 và hỗ trợ biên tập trình bày tài liệu. Mọi số đo S1/S2 đều được chạy thật trên Kaggle Tesla T4 và laptop Windows cá nhân, không sửa tay số liệu, không sửa `predictions.yaml` sau khi đo, và đã tự kiểm chứng bằng `run.py status`, `run.py s3 check`, `run.py grade` và `unittest`.

---

## 7. Tài liệu tham khảo

- Tài liệu hướng dẫn chính thức trong repo đề bài: `docs/s1-gpu.md`, `docs/s2-cluster.md`, `docs/s3-design.md`, `guide/index.html`.
- Tài liệu chính thức PyTorch (`torch.amp`, `DataLoader`), Python Standard Library (`multiprocessing`, `asyncio`, `hashlib.blake2b`), Kubernetes Probes, KEDA `ScaledObject`, và Kueue `ClusterQueue`.
