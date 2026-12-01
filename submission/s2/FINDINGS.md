# S2 · Phân tích kết quả cụm worker trên laptop

> Bằng chứng: [`submission/s2/predictions.yaml`](predictions.yaml) (commit `ae4cb31` trước khi đo), [`results/local.json`](../../results/local.json), [`results/s2/matrix.json`](../../results/s2/matrix.json), [`results/s2/scale_w1_processes.json`](../../results/s2/scale_w1_processes.json), [`results/s2/shard.json`](../../results/s2/shard.json), [`results/s2/autoscale_cpu_sim.json`](../../results/s2/autoscale_cpu_sim.json), [`results/s2/autoscale_queue_sim.json`](../../results/s2/autoscale_queue_sim.json), [`results/s2/policy_validation.json`](../../results/s2/policy_validation.json) và [`results/s2.json`](../../results/s2.json).
> Môi trường laptop: Windows 11, AMD64, 12 vCPU, Python `3.13.7`, start method ép buộc `spawn`, `n_workers = 8`.

---

## 1. Dự đoán so với số đo thực tế (`matrix`, `n_workers = 8`)

Dự đoán được lưu và commit ở `ae4cb31` (`S2: predictions before matrix`, SHA `30d1ba647d78c042`) **trước** khi chạy `s2 matrix` và giữ nguyên không sửa sau khi đo.

| Workload | Bản chất | Tuần tự (s) | Chế độ | Thời gian đo (s) | Speed-up dự đoán | Speed-up đo được | Độ lệch |
|---|---|---:|---|---:|---:|---:|---|
| **W1** (`route_cost`) | Python thuần (giữ GIL, CPU-bound) | 2.537 | `threads` | 2.909 | 0.90× | **0.87×** | Khớp sát |
| **W1** (`route_cost`) | Python thuần (giữ GIL, CPU-bound) | 2.537 | `processes` | 1.305 | 3.00× | **1.94×** | Dự đoán cao hơn thực tế |
| **W1** (`route_cost`) | Python thuần (giữ GIL, CPU-bound) | 2.537 | `async` | 3.046 | 1.00× | **0.83×** | Dự đoán cao hơn nhẹ |
| **W2** (`sha256` 160 MB) | Thư viện C (nhả GIL, CPU-bound) | 1.941 | `threads` | 0.364 | 3.00× | **5.34×** | Dự đoán thấp hơn thực tế |
| **W2** (`sha256` 160 MB) | Thư viện C (nhả GIL, CPU-bound) | 1.941 | `processes` | 3.413 | 2.50× | **0.57×** | **Đoán sai chiều (chậm hơn tuần tự)** |
| **W2** (`sha256` 160 MB) | Thư viện C (nhả GIL, CPU-bound) | 1.941 | `async` | 3.475 | 1.00× | **0.56×** | **Đoán sai (chậm hơn tuần tự)** |
| **W3** (`remote_call` 60 ms) | IO cục bộ (chờ socket, IO-bound) | 8.382 | `threads` | 0.942 | 6.00× | **8.90×** | Dự đoán thấp hơn thực tế |
| **W3** (`remote_call` 60 ms) | IO cục bộ (chờ socket, IO-bound) | 8.382 | `processes` | 2.337 | 2.50× | **3.59×** | Dự đoán thấp hơn thực tế |
| **W3** (`remote_call` 60 ms) | IO cục bộ (chờ socket, IO-bound) | 8.382 | `async` | 0.948 | 6.50× | **8.84×** | Dự đoán thấp hơn thực tế |

### Giải thích các ô dự đoán sai

1. **W2 + `processes` (dự đoán `2.5×`, thực tế `0.57×` — chậm hơn tuần tự 1.76×):**
   - Lệch lớn nhất nằm ở chi phí **serialize (pickle) và copy 160 MB dữ liệu qua IPC pipe** giữa process cha và 8 process con dưới chế độ `spawn` trên Windows, cộng thêm thời gian khởi động 8 tiến trình Python mới. Phần tính `sha256` thực tế chỉ tốn ~0.36 s (như thấy ở `threads`), nên chi phí truyền dữ liệu + spawn (~3 s) áp đảo hoàn toàn lợi ích chạy đa nhân.
   - Ngược lại, **W2 + `threads` đạt `5.34×`** (cao hơn dự đoán `3.0×`) vì `hashlib.sha256` nhả GIL trong hàm C và 8 thread dùng chung trực tiếp vùng nhớ 160 MB (zero-copy, không tốn spawn) trên CPU 12 luồng.
2. **W2 + `async` (dự đoán `1.0×`, thực tế `0.56×`):**
   - `async` chạy đơn luồng trên event loop nên hàm C đồng bộ `sha256` vẫn chặn tuần tự; đồng thời chi phí coroutine/wrapper và áp lực bộ nhớ khi lập lịch các task lớn làm tổng thời gian tăng từ `1.941 s` lên `3.475 s`.
3. **W1 + `processes` (dự đoán `3.0×`, thực tế `1.94×`):**
   - `processes` đúng là cách duy nhất tăng tốc code Python giữ GIL, nhưng với bài toán ngắn (`2.537 s`, chỉ 16 task), chi phí `spawn` 8 interpreter mới trên Windows chiếm tỷ trọng rất lớn so với thời gian tính toán thực.
4. **W3 + `threads` (`8.90×` vs `6.0×`) và W3 + `async` (`8.84×` vs `6.5×`):**
   - Với độ trễ IO 60 ms/request, cả `threads` và `async` (dùng `asyncio.Semaphore(8)` + `asyncio.gather`) gần như chồng lấp hoàn toàn thời gian chờ socket với overhead rất nhỏ (`0.942 s` và `0.948 s`), đạt hiệu quả vượt dự đoán bảo thủ. Trong khi đó `processes` chỉ đạt `3.59×` (`2.337 s`) vì tốn ~1.4 s khởi động 8 process con.

---

## 2. Đường cong scaling W1 (`processes`) và định luật Amdahl

Số đo từ [`results/s2/scale_w1_processes.json`](../../results/s2/scale_w1_processes.json):

| Số process `n` | Thời gian `T(n)` (s) | Speed-up `S(n) = T(1)/T(n)` | Hiệu suất `S(n)/n` | `s` ước lượng tại điểm `n` |
|---:|---:|---:|---:|---:|
| 1 | 2.724 | 1.000× | 100.0% | — |
| 2 | 1.793 | 1.519× | 76.0% | 0.317 |
| 4 | 1.234 | **2.207×** | 55.2% | 0.271 |
| 8 | 1.400 | 1.945× | 24.3% | 0.445 |

Áp dụng định luật Amdahl:

$$S(n) = \frac{1}{s + \frac{1 - s}{n}} \iff \frac{1}{S(n)} - \frac{1}{n} = s\left(1 - \frac{1}{n}\right)$$

- **Fit bình phương tối thiểu (OLS) trên `n ∈ {2, 4, 8}`:** **`s = 0.362`** (~36.2% phần không song song hóa được / overhead), trần speed-up lý thuyết `1 / s ≈ 2.76×`.
- **Fit trên vùng trước bão hòa `n ∈ {2, 4}`:** **`s = 0.285`** (~28.5%), trần lý thuyết `1 / s ≈ 3.51×`.
- **Ý nghĩa thực tế:** Giá trị `s` cao (28.5%–36.2%) và hiện tượng **tụt tốc khi tăng từ `n=4` (`1.234 s`) lên `n=8` (`1.400 s`)** cho thấy với workload ngắn dưới `spawn`, phần không song song hóa không chỉ là logic tuần tự mà còn gồm **chi phí khởi tạo process (`spawn` + import module + pickle/IPC)** tăng theo `n`. Bài học chuyển sang S3: với các bước tiền xử lý CPU bằng Python thuần, phải dùng **pool worker sống lâu (warm process pool)** thay vì spawn theo từng request, và giới hạn số worker hợp lý (quanh 4 worker/pod thay vì tăng tràn lan).

---

## 3. Sửa lỗi `spawn`, `pickle` và chia dữ liệu (`shard`)

- **`demo_spawn.py`:** Bọc phần tạo `ProcessPoolExecutor` trong `if __name__ == "__main__":` (kèm `mp.freeze_support()` và `mp.get_context("spawn")`) để tránh vòng lặp đệ quy khi process con import lại module.
- **`executors.py`:** Thay `lambda` không pickle được trong `run_processes` bằng hàm top-level `_call_task` + `functools.partial`; triển khai `run_async` dùng `asyncio.Semaphore(n)` và `asyncio.gather` để giới hạn concurrency và giữ đúng thứ tự kết quả.
- **`shard.py`:** Khắc phục **2 lỗi độc lập**:
  1. Hàm `hash()` mặc định của Python dùng salt ngẫu nhiên (`PYTHONHASHSEED`) theo từng process → các process độc lập gán cùng một kiện hàng cho nhiều worker hoặc bỏ sót. Đổi sang băm tất định `hashlib.blake2b(key.encode("utf-8"), digest_size=8)`.
  2. Khóa chia theo mã kho gây lệch tải nặng về các kho lớn (như HCM). Đổi `shard_key(parcel_id)` sang dùng toàn bộ `parcel_id` để phân tán đều.
- **Kết quả đo (`results/s2/shard.json`):** `6000/6000` kiện xử lý đúng 1 lần, `0` trùng, `0` mất; phân bổ trên 4 worker là `{0: 1525, 1: 1447, 2: 1481, 3: 1547}`, **imbalance = `1.031×`** (đạt yêu cầu `≤ 1.25×`).

---

## 4. So sánh Autoscaler Policy A (`policy_cpu`) và Policy B (`policy_queue`)

### 4.1. Kết quả trên seed cá nhân (`seed = 1055`, `T_cold = 0.301 s` từ `results/s1.json`)

| Chỉ số | Policy A (`policy_cpu`) | Policy B (`policy_queue`) | Nhận xét |
|---|---:|---:|---|
| Số tác vụ phục vụ (`served`) | 1,648 | 1,648 | Cùng tải đầu vào |
| Số lần đổi quy mô (`scale_changes`) | **0** | **6** | Policy A không phản ứng |
| `p95_wait_s` | **124 s** | **1 s** | Giảm 124× độ trễ chờ |
| Tỷ lệ vi phạm SLO 2 s (`slo_violation_rate`) | **92.11%** | **0.00%** | Policy B đạt 100% SLO |
| `worker_seconds` | 208.0 | 445.0 | Policy B dùng thêm ~2.1× tài nguyên |
| `late_task_seconds` | 100,814.0 | **0.0** | Loại bỏ hoàn toàn phạt trễ |
| **Tổng chi phí (`worker_s + 0.2 × late_s`)** | **20,370.8** | **445.0** | **Rẻ hơn 45.8× (-97.8%)** |

### 4.2. Vì sao Policy A (`policy_cpu`) thất bại, và Policy B (`policy_queue`) hoạt động thế nào?

- **Nguyên nhân thất bại của `policy_cpu`:** Các worker thực thi workload **IO-bound**. Khi hàng đợi dài ra hàng trăm tác vụ, mỗi worker vẫn dành phần lớn thời gian chờ IO nên mức sử dụng CPU trung bình luôn nằm dưới ngưỡng mục tiêu 60% của HPA. Kết quả là `policy_cpu` giữ nguyên 1 worker suốt chu kỳ (`scale_changes = 0`), đẩy `p95_wait_s` lên `124 s` và tổng chi phí phạt lên `20,370.8`.
- **Cơ chế của `policy_queue` (`lab/s2/policy.py`):**
  1. Ước lượng tốc độ đến bằng bảo toàn hàng đợi: `observed_rate = ready * capacity + (waiting - prev_waiting) / elapsed` khi có backlog (và làm mượt giảm dần `0.7 * prev_rate`).
  2. Cộng thêm công suất xả hàng đợi `waiting / drain_seconds` (với `drain_seconds = max(5, min(10, cold_s))`) và chia cho `capacity * 0.85` để có biên an toàn.
  3. Tính tổng fleet hiện tại gồm cả `ready + starting` để **không đếm thiếu cũng không scale trùng** trong lúc worker đang khởi động.
  4. Cửa sổ giữ scale-down `window = max(30, cold_s + 5)` và **không scale-down khi còn `starting > 0` hoặc `waiting > 0`** để tránh hủy worker vừa khởi động xong rồi phải trả cold start lần nữa.

### 4.3. Kiểm chứng độ tổng quát với `T_cold` lớn (`10 s` và `40 s`)

Từ [`results/s2/policy_validation.json`](../../results/s2/policy_validation.json) (6 tổ hợp public seed của grader + 60 kịch bản ngẫu nhiên bổ sung):

| Seed / `T_cold` | `policy_cpu` cost | Reference cost | `policy_queue` cost | Tỷ lệ vs Reference (`≤ 1.25×` đạt tối đa) | `policy_queue` `p95_wait_s` |
|---|---:|---:|---:|---:|---:|
| `11 / 10 s` | 33,202.2 | 886.6 | **731.6** | **0.83×** | 3 s |
| `11 / 40 s` | 33,202.2 | 9,108.2 | **8,076.2** | **0.89×** | 26 s |
| `12 / 10 s` | 36,410.8 | 1,223.6 | **1,019.8** | **0.83×** | 5 s |
| `12 / 40 s` | 36,410.8 | 9,578.2 | **8,747.4** | **0.91×** | 29 s |
| `13 / 10 s` | 19,536.8 | 776.8 | **565.4** | **0.73×** | 2 s |
| `13 / 40 s` | 19,536.8 | 6,558.6 | **5,777.6** | **0.88×** | 26 s |

- Trên cả **6/6** tổ hợp public, `policy_queue` đều rẻ hơn policy tham chiếu của giảng viên (`0.73×`–`0.91×`).
- Trên **60/60** kịch bản kiểm chứng bổ sung (`seed 101–120`, `T_cold ∈ {0.301s, 10s, 40s}`), `policy_queue` phục vụ 100% tác vụ và rẻ hơn `policy_cpu` trung bình **~10.5×** (tỷ lệ chi phí trung bình `0.095×`).
- Khi `T_cold` tăng từ `0.3 s` lên `40 s`, `p95_wait_s` tăng từ `1 s` lên `26–29 s` dù policy đã phản ứng ngay lập tức — chứng minh rằng trong S3, **headroom `λ · T_cold` và warm standby replica** là yếu tố bắt buộc để bảo vệ SLO trước các đợt spike đột ngột.
