# S3 · Thiết kế hệ thống LogiX-VN Parcel Vision ở quy mô 100×

> File số liệu kiểm tự động: [`submission/s3/design.yaml`](design.yaml).
> Manifest triển khai: [`gpu-infer-deployment.yaml`](manifests/gpu-infer-deployment.yaml), [`keda-scaledobject.yaml`](manifests/keda-scaledobject.yaml), [`kueue-quota.yaml`](manifests/kueue-quota.yaml).
> Bằng chứng dẫn nguồn: [`results/s1.json`](../../results/s1.json), [`results/s2.json`](../../results/s2.json).

---

## 1. Ứng dụng và tải (Giả định & lý do)

- **Ứng dụng:** Hệ thống phân loại ảnh kiện hàng thời gian thực (**LogiX-VN Parcel Vision**) dùng model ResNet-18 đã đo ở S1 để gán nhãn kiện hàng (10 nhóm tuyến/loại hàng) và điều khiển tay gạt khí nén (PLC diverter) trên băng chuyền.
- **Đường đi của 1 request:** Camera công nghiệp chụp ảnh crop kiện hàng → `api-gateway-preprocess` giải mã JPEG, resize 64×64, chuẩn hóa và gom micro-batch → `gpu-resnet18-infer` chạy ResNet-18 trên Tesla T4 → `routing-plc-sink` áp luật tuyến đường, gửi lệnh tới PLC và ghi log kiểm toán bất đồng bộ.
- **Giả định tải (quy mô 100×):**
  - 1 làn băng chuyền (quy mô 1×) chạy tối đa `100 ảnh/s`.
  - Ở quy mô **100×** (100 làn băng chuyền tại 5 trung tâm phân loại vùng):
    - **`λ_peak = 10,000 req/s`** (khung giờ cao điểm flash-sale 18:00–22:00).
    - **`peak_to_avg = 4.0`** → tải trung bình ngày `λ_avg = 2,500 req/s` (~`216 triệu` ảnh/ngày); tải thấp điểm ban đêm ~`1,000 req/s`.
    - **`SLO p95 = 200 ms`**: băng chuyền chạy `2 m/s`, khoảng cách từ camera tới tay gạt là `0.4 m` → tổng ngân sách vật lý tối đa `0.4 / 2 = 0.20 s = 200 ms`.
- **Kịch bản khi giả định sai:** Nếu flash-sale vượt 1.5× dự kiến (`15,000 req/s`), `gpu-resnet18-infer` chỉ cần tăng `maxReplicaCount` từ 5 lên 8 T4 (vì mỗi T4 phục vụ `2,100 req/s` ở `ρ = 0.7`), còn nếu vượt ngưỡng hàng đợi > 120 ms sẽ chuyển về chế độ đọc mã vạch dự phòng để không kẹt băng chuyền.

---

## 2. Nút thắt nằm ở đâu, và biết bằng cách nào?

| Tầng | Loại nghẽn | Bằng chứng từ S1 / S2 | Hệ quả thiết kế |
|---|---|---|---|
| `api-gateway-preprocess` | **CPU-bound** (decode/resize ảnh) + IO ingest | **S1** (`profile_baseline_summary.json`): resize PIL trên CPU chiếm `6.56 ms/step` (~28% thời gian). **S2** (`scale_w1_processes`): Amdahl `s = 0.362`, spawn quá nhiều process bị tụt tốc (`n=4` nhanh hơn `n=8`); **S2 W2** (`threads = 5.34×`) cho thấy thư viện C nhả GIL scale tốt bằng thread. | Dùng thư viện C (`libjpeg-turbo`/OpenCV) + **warm worker pool cố định** trong mỗi pod, không spawn theo request; gom batch tối đa 64 ảnh trước khi gọi GPU. |
| `gpu-resnet18-infer` | **GPU-bound** (tích chập ResNet-18) | **S1** (`results/s1.json`): Tesla T4 đạt **`X_gpu = 3,590.51 img/s`** ở `batch = 64` với **`p95 = 6.72 ms`** (tăng `2.13×` so với batch 16) và **`T_cold_s = 0.301 s`** (chỉ tính model warmup). | Chọn `batch = 64` (dynamic batching `max_wait = 10 ms`) để tận dụng 2.13× throughput mà p95 vẫn chỉ chiếm 3.4% ngân sách 200 ms. Trừ ~16% overhead gRPC/Triton → lấy năng lực bền vững `X = 3,000 img/s` / GPU. |
| `routing-plc-sink` | **IO-bound** (gọi PLC + Kafka/DB) | **S2 W3**: `async` đạt **`8.84×`** (`0.948 s` vs `8.382 s`), ngang `threads` (`8.90×`). **S2 Autoscale**: với IO-bound, `policy_cpu` không scale (`scale_changes = 0`, **`p95_wait = 124 s`**), còn `policy_queue` giảm xuống **`p95_wait = 1 s`** và rẻ hơn **45.8×**. | Viết hoàn toàn bằng `asyncio` + `Semaphore`, và **tuyệt đối không scale theo CPU** — phải scale theo `queue_depth`. |

---

## 3. Sizing (Công thức nhất quán với `design.yaml`)

Công thức áp dụng cho mọi tầng:
- Số replica tại peak: $\text{replicas}_{\text{peak}} = \lceil \lambda \cdot \text{share} / (X \cdot \rho) \rceil$
- Số request đang xử lý đồng thời (định luật Little): $L = \lambda_{\text{tier}} \cdot W$
- Headroom cold start: $H_{\text{cold}} = \Delta\lambda \cdot T_{\text{cold}}$

| Tầng | $\lambda_{\text{tier}}$ (req/s) | $X$ / replica (req/s) | $\rho$ | $\text{replicas}_{\text{peak}}$ | $\text{replicas}_{\text{min}}$ | $W$ (s) | $L = \lambda W$ | $T_{\text{cold}}$ (s) | Tín hiệu scale |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `api-gateway-preprocess` | 10,000 | 1,200 | 0.70 | **12** | 3 | 0.015 | **150.0** | 8.0 | `concurrency` |
| `gpu-resnet18-infer` | 10,000 | 3,000 | 0.70 | **5** | 2 | 0.012 | **120.0** | 25.0 | `queue_depth` |
| `routing-plc-sink` | 10,000 | 2,500 | 0.70 | **6** | 2 | 0.020 | **200.0** | 5.0 | `queue_depth` |

- **Kiểm tra tổng độ trễ p95:** `15 ms (Tier 1) + 12 ms (Tier 2) + 20 ms (Tier 3) + ~30 ms mạng/hàng đợi = ~77 ms << 200 ms SLO`.
- **Phân tích headroom cold start (`λ · T_cold`):**
  - Model warmup đo ở S1 chỉ `0.301 s`, nhưng cold start thực tế của một pod GPU (kéo image đã cache cục bộ + khởi tạo CUDA runtime + nạp trọng số ResNet-18 + warmup batch 64) là **`T_cold = 25 s`**.
  - Nếu lưu lượng nhảy đột ngột thêm `Δλ = 2,100 req/s` (tương đương công suất 1 GPU ở `ρ = 0.7`), trong `25 s` chờ pod mới Ready sẽ tích tụ tới **`2,100 × 25 = 52,500` ảnh**. Vì vậy:
    1. Giữ biên vận hành `ρ = 0.7` (`30%` headroom trên 2 GPU sẵn sàng = `1,800 img/s` dự phòng ngay lập tức) để hấp thụ spike nhỏ.
    2. Kết hợp **KEDA cron pre-warming** 5 phút trước khung giờ flash-sale 18:00 để không phải trả cold start 25 s ngay đỉnh tải.

---

## 4. Kiến trúc tổng thể

```mermaid
flowchart LR
  CAM["100 Conveyor Cameras<br/>(peak 10,000 img/s)"] --> LB["L7 Ingress / Load Balancer<br/>blake2b(parcel_id) routing"]
  LB --> T1["Tier 1: api-gateway-preprocess<br/>Deployment (CPU, 3..12 pods)<br/>Decode + 64x64 resize + batch 64"]
  T1 --> Q1[("Redis / NATS Batch Queue<br/>metric: queue_depth")]
  Q1 --> T2["Tier 2: gpu-resnet18-infer<br/>Deployment (5x Tesla T4 peak, 2 min)<br/>ResNet-18 batch 64 · p95 6.72 ms"]
  T2 --> Q2[("Routing Queue<br/>metric: queue_depth")]
  Q2 --> T3["Tier 3: routing-plc-sink<br/>Deployment (IO async, 2..6 pods)<br/>PLC diverter + async Kafka audit"]
  T3 --> PLC["Pneumatic Diverter PLC<br/>(SLO p95 <= 200 ms)"]
  T3 -. async .-> DB["Audit DB / Monitoring"]

  KEDA["KEDA Autoscaler<br/>(queue_depth + cron pre-warm)"] -. scales .-> T2
  KEDA -. scales .-> T3
  KUEUE["Kueue ClusterQueue<br/>5 T4 prod + borrowable off-peak"] -. quota .-> T2
```

- **Vì sao dùng `Deployment` + KEDA thay vì Serverless / CPU HPA:**
  - Serverless (scale-to-zero) có cold start 25–45 s, sẽ phá vỡ ngay SLO 200 ms của băng chuyền vật lý.
  - CPU HPA (như chứng minh ở S2) mù trước hàng đợi của worker IO-bound (`p95_wait = 124 s`) và cũng không phản ánh độ sâu hàng đợi batch của GPU. Do đó dùng **KEDA `ScaledObject` theo `queue_depth`** kèm cửa sổ ổn định `stabilizationWindowSeconds: 60` (> `T_cold = 25 s`) để tránh thrashing.

---

## 5. GPU: Loại, số lượng, chia sẻ và Quota

- **Loại & số lượng:** **NVIDIA Tesla T4 (16 GB GDDR6, `sm_75`)**, `2 GPU` tối thiểu (HA 2 AZ) và **`5 GPU` tại peak** (`1 GPU / replica`, số nguyên `nvidia.com/gpu: 1`).
- **Chế độ chia sẻ: `dedicated` (1 GPU trọn vẹn cho 1 replica).**
  - **Vì sao không dùng MIG:** Tesla T4 (Turing `sm_75`) **không hỗ trợ phần cứng MIG** (MIG chỉ có từ Ampere A100/A30 trở lên).
  - **Vì sao không dùng Time-Slicing / MPS cho serving prod:** Tải peak đã dùng tới 70% công suất của cả 5 GPU (`10,000 / (5 × 3,000) = 66.7%`). Time-slicing gây context-switch latency làm tăng đột biến `p95`, đe dọa SLO 200 ms; MPS không có cách ly lỗi bộ nhớ (một tiến trình OOM có thể kéo sập tiến trình kia). Dedicated GPU đảm bảo `p95` ổn định ~6.72 ms như đo ở S1.
- **Chia sẻ đa team bằng Kueue (`manifests/kueue-quota.yaml`):**
  - Cluster có tổng cộng 5 GPU T4. Team **`serving-prod`** được cấp `nominalQuota: 5` ở mức ưu tiên cao (luôn đảm bảo đủ 5 T4 vào giờ peak 18:00–22:00).
  - Ngoài giờ cao điểm (20 giờ/ngày, khi serving chỉ dùng 2 T4), team **`ml-training`** (retrain ResNet-18 định kỳ) được phép **mượn tối đa 3 T4 nhàn rỗi** thông qua `ClusterQueue` với chính sách **`reclaimWithinCohort: Any`** (preemptible khi serving cần scale lên lúc 18:00).

---

## 6. Manifest triển khai

Ba file manifest nằm trong `submission/s3/manifests/` (đều parse YAML hợp lệ, `nvidia.com/gpu: 1` nguyên, có `readinessProbe` chỉ xanh sau khi model load + warmup xong):

1. [`gpu-infer-deployment.yaml`](manifests/gpu-infer-deployment.yaml): `Deployment` + `Service` + `PodDisruptionBudget` cho `gpu-resnet18-infer` (`nvidia.com/gpu: 1`, `startupProbe` + `readinessProbe` gọi `/readyz`).
2. [`keda-scaledobject.yaml`](manifests/keda-scaledobject.yaml): KEDA `ScaledObject` scale theo `queue_depth` (`minReplicaCount: 2`, `maxReplicaCount: 5`, `stabilizationWindowSeconds: 60`) + trigger cron pre-warm trước giờ flash-sale.
3. [`kueue-quota.yaml`](manifests/kueue-quota.yaml): `ResourceFlavor`, `ClusterQueue` (`prod-serving-cq`, `ml-training-cq`) và `LocalQueue` phân bổ và cho mượn T4 ngoài giờ cao điểm.

---

## 7. Khi hệ thống hỏng (4 tình huống đặc thù)

| # | Tình huống hỏng đặc thù của LogiX-VN | Phát hiện bằng metric nào | Phản ứng tự động & giảm tác động |
|---|---|---|---|
| 1 | **Đột biến tải flash-sale 18:00 trùng lúc pod GPU đang cold start 25 s** → hàng đợi vượt 200 ms | `queue_wait_p95_ms > 50 ms` hoặc `pending_batches_per_ready_gpu > 4` | KEDA cron pre-scale lên 5 replica trước 17:55; nếu vẫn quá tải (`queue_wait > 120 ms`), kích hoạt fallback chỉ đọc mã vạch và bỏ lưu ảnh kiểm toán để bảo vệ tay gạt. |
| 2 | **Lệch tải theo kho lớn (ví dụ kho HCM chiếm >40% kiện hàng)** làm quá tải 1 partition gateway | Tỷ lệ `imbalance > 1.25×` giữa các partition hoặc `p95` một pod gấp >2× trung vị cụm | Băm theo toàn bộ `parcel_id` bằng `blake2b` (S2 đã chứng minh `imbalance = 1.031×`), kết hợp cân bằng tải least-outstanding-requests. |
| 3 | **Một node T4 bị thermal throttling hoặc lỗi CUDA OOM âm thầm** | DCGM `gpu_temp > 82°C`, `infer_p95_ms > 25 ms` (gấp 3.7× mức 6.72 ms S1), hoặc `/readyz` fail | `readinessProbe` (period 3 s, failureThreshold 2) gỡ pod lỗi khỏi Service sau 6 s; 30% biên `ρ = 0.7` trên các GPU còn lại gánh tải trong khi Kubernetes khởi động pod thay thế. |
| 4 | **PLC hoặc Kafka sink bị nghẽn IO (>100 ms)** làm dội ngược hàng đợi lên GPU | `routing_plc_p95_io_ms > 50 ms` và `routing_queue_depth > 200` (CPU vẫn thấp!) | KEDA scale `routing-plc-sink` theo `queue_depth`; circuit breaker tách ghi Audit DB sang dead-letter queue bất đồng bộ để lệnh điều khiển tay gạt không bị chặn. |

---

## 8. Chi phí và phương án rẻ hơn (kèm điểm đánh đổi)

### 8.1. Chi phí phương án chọn (Dedicated Tesla T4 on-demand)

- Đơn giá tham chiếu cloud on-demand Tesla T4 (`g4dn.xlarge` / `n1-standard-4 + 1× T4`): **`$0.55 / GPU-giờ`**.
- **GPU-giờ/ngày:**
  - Mức tối thiểu (`2 T4 × 24 h`): **`48 GPU-giờ/ngày`** (`$26.40/ngày`).
  - Mức đỉnh giữ cả ngày (`5 T4 × 24 h`): **`120 GPU-giờ/ngày`** (`$66.00/ngày`).
  - Mức thực tế có autoscale theo biểu đồ ngày (`4 h peak × 5 T4 + 20 h thường × 2 T4`): **`60 GPU-giờ/ngày`** (`$33.00/ngày` cho GPU).
- **Chi phí trên mỗi 1,000 request:**
  - Lưu lượng ngày ở `λ_avg = 2,500 req/s`: `2,500 × 86,400 = 216,000,000 req/ngày` (`216,000` nghìn request/ngày).
  - Tổng chi phí vận hành/ngày (GPU `$33.00` + CPU tiers & mạng ~`$16.68` ≈ **`$49.68/ngày`**):
    $$\text{Cost / 1,000 req} = \frac{\$49.68}{216,000} \approx \mathbf{\$0.00023\ /\ 1{,}000\text{ requests}}$$
  - (Tính riêng GPU: `$33.00 / 216,000 = $0.000153 / 1,000 req`.)

### 8.2. Phương án rẻ hơn và cái giá phải trả

- **Phương án rẻ hơn: Chuyển sang ONNX Runtime / TensorRT INT8 trên GPU T4 + dùng Spot/Preemptible T4 cho 3 replica peak** (giữ 2 replica tối thiểu là On-Demand để bảo vệ HA).
  - **Lợi ích chi phí:** TensorRT FP16/INT8 trên ResNet-18 thường tăng throughput `1.8×–2.2×` (từ `3,000` lên ~`5,500 img/s/GPU`), giảm `replicas_peak` từ **5 xuống 3 T4** (`ceil(10000 / (5500 × 0.7)) = 3`), kết hợp Spot (~65% rẻ hơn cho 1 replica peak) giảm GPU-giờ/ngày từ `60` xuống `52 GPU-giờ/ngày` và chi phí GPU xuống ~**`$27.1/ngày`** (tiết kiệm ~18% GPU ngay ở quy mô hiện tại, và tiết kiệm >40% nếu tải tăng lên 200×).
  - **Cái giá phải trả (đánh đổi):**
    1. **Cold start & vận hành phức tạp hơn:** Engine TensorRT phụ thuộc chặt vào kiến trúc GPU (`sm_75`) và phiên bản TensorRT; cần pipeline build/cache engine riêng và kiểm định `agreement ≥ 98%` sau lượng tử hóa INT8.
    2. **Rủi ro thu hồi Spot:** Replica Spot có thể bị cloud thu hồi với cảnh báo 30–120 s (dài hơn `T_cold = 25 s` nên vẫn kịp thay thế nếu dùng `PodDisruptionBudget`, nhưng tăng rủi ro spike `p95` đúng giờ flash-sale).
    3. **Điểm hòa vốn:** Nếu phải tốn thêm ~20 giờ kỹ sư để dựng và duy trì pipeline TensorRT INT8 + Spot fallback, phương án này hòa vốn nhanh khi quy mô vượt **~200×–300×** (khi chi phí GPU vượt `$2,000/tháng`), còn ở quy mô 100× (`~$1,000/tháng` tiền GPU) thì phương án PyTorch batch-64 dedicated + Kueue cho mượn GPU off-peak đã rất hiệu quả và ít rủi ro vận hành.
