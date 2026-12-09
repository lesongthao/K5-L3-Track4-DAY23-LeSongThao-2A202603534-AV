# Day 23 · Báo cáo · nhánh AV

- Họ tên: Lê Sông Thao
- MSSV: `2A202603534`
- Nhánh chính: **AV** (hoàn thiện thêm nhánh phụ **Robot** ở cuối báo cáo)
- Nền tảng thực thi: `Python 3.12.10 · NumPy 2.5.5 · Windows AMD64`
- Bộ seed AV: `tuning = [819882, 431954, 608535, 629532]`, `eval = [330067, 425522, 410458, 885859]`
- Dùng AI thế nào: Dùng trợ lý AI để rà soát công thức toán học (dạng Joseph của bộ lọc Kalman, vector hóa khoảng cách Mahalanobis bằng `einsum`/`np.linalg.solve`, quy tắc trộn ngoại hình BoT-SORT), viết script kiểm toán phụ ngoài kho để đo phân bố `gap` khi ORU kích hoạt, số ứng viên sau gate và kiểm tra chéo sự kiện `lookalike`; toàn bộ kết quả thí nghiệm được sinh bởi `run_lab.py` và kiểm chứng tái lập bằng `verify.py --rerun`.

---

## 1. TODO

- Kết quả `python -m pytest -q tests` tại `src/av/`:
  `24 passed in 0.55s` (vượt qua toàn bộ 7 TODO bắt buộc và 2 test Bonus `oru_reupdate`).
- TODO khó nhất và lỗi dễ mắc: **`TODO 4 (associate)`** và **`TODO 3 (mahalanobis_cost)`**. Ở `TODO 4`, nếu lọc các cặp vượt `max_cost` *sau* khi gọi `linear_sum_assignment` thay vì thay bằng `INF_COST` *trước* khi giải, thuật toán Hungarian sẽ hy sinh số cặp ghép hợp lệ tối đa ở các ma trận sát biên (như `[[0.49, 0.51], [0.0, 0.49]]` với `max_cost = 0.5`). Ở `TODO 3`, cần giải trực tiếp `np.linalg.solve(S, y)` theo từng cặp `(P_i, R_j)` và xử lý trường hợp đầu vào rỗng `(0, D)` hoặc `(T, 0)` để không phát sinh lỗi broadcast.

---

## 2. Bộ lọc · thí nghiệm A

**Dự đoán ban đầu** (nguyên văn `predictions.A.text` trong `src/av/results.json`):
> Dự đoán HOTA (tuning/eval, normal, trung bình 4 seed) sẽ đạt cao nhất ở vùng sigma_a = 2-4 m/s^2 và r_scale = 2, vì ở mặc định (sigma_a=1, r_scale=1) mưa (0.6), che khuất và xe máy lượn ngang làm nhiễu thực lớn hơn nhiễu danh định, khiến bộ lọc quá tự tin (NIS_mean >> 2) và cổng Mahalanobis chi2=9.21 loại nhầm phép đo đúng gây đứt track; ngược lại sigma_a=8 hay r_scale=3 làm cổng quá rộng, dễ ghép nhầm cặp xe máy song song và tăng RMSE_pos.

### Kết quả mặc định vs cấu hình chọn (normal, trung bình 4 seed)

| Cấu hình | Tham số | HOTA tuning | HOTA eval | AssA eval | IDF1 eval | IDSW eval | RMSE_pos eval (m) | NIS_mean eval | NIS_verdict (4 seed eval) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Mặc định | `σa 1 · σR×1` | 0.4379 | 0.4756 | 0.4624 | 0.4975 | 50.00 | 0.2232 | 2.5892 | 4/4 `overconfident` |
| Chọn (theo HOTA tuning) | `σa 8 · σR×3` | 0.6237 | 0.6402 | 0.6924 | 0.7275 | 5.00 | 0.2545 | 0.4458 | 4/4 `underconfident` |

- **Đánh giá tính nhất quán bộ lọc qua NIS (số chiều phép đo = 2):**
  - Ở cấu hình mặc định `σa 1 · σR×1`, `NIS_mean = 2.5892` (`eval, normal, trung bình 4 seed`, dao động `2.496–2.760` trên 4 seed), vượt ngưỡng `1.2 × 2 = 2.4` nên bộ lọc **quá tự tin (`overconfident`)**: hiệp phương sai dự đoán nhỏ hơn nhiễu thực (mưa `0.6`, che khuất một phần và xe máy lượn ngang).
  - Ở cấu hình chọn `σa 8 · σR×3`, `NIS_mean = 0.4458` (`eval, normal`, `NIS_in95 = 0.8668`; `tuning, normal`: `0.4663`), thấp hơn rất nhiều so với `0.8 × 2 = 1.6` nên bộ lọc **quá thận trọng (`underconfident`)**.
  - **Tác động của cổng gate và việc ghép cặp lên NIS:** Giá trị NIS trong tracker chỉ được thu thập trên các cặp *đã lọt qua cổng Mahalanobis `d² ≤ 9.21` và được ghép thành công*. Do đó cổng gate cắt cụt đuôi trên của phân phối $\chi^2_2$ (kéo NIS trung bình hơi thấp xuống ~1.9 ngay cả khi mô hình đúng chuẩn), ngược lại các ca ghép nhầm vật khác đẩy NIS lên cao. Vì thực tế kịch bản `RushHour` có sai lệch phi-Gauss đuôi nặng (xe máy chuyển làn đột ngột, tái xuất sau che khuất), một bộ lọc có `NIS_mean ≈ 2` (như `σa 8 · σR×1` với `NIS_mean = 2.2840`, `HOTA tuning = 0.5481`, `IDSW = 57.50`) vẫn cắt mất rất nhiều phép đo hợp lệ ở phần đuôi; nới rộng $S$ đến mức `underconfident` giúp giữ mạch theo dõi liên tục, giảm `IDSW eval` từ `50.00` xuống `5.00` và nâng `HOTA eval` thêm `+0.1646`, chỉ đánh đổi tăng nhẹ `RMSE_pos` từ `0.2232 m` lên `0.2545 m`.

- **So sánh các ô có cùng tỉ lệ $\sigma_a / \sigma_R$ trên lưới A (`tuning, normal, trung bình 4 seed`):**

| Tỉ lệ $\sigma_a / \sigma_R$ | Cấu hình 1 | HOTA (1) | IDSW (1) | NIS_mean (1) | Cấu hình 2 | HOTA (2) | IDSW (2) | NIS_mean (2) |
|---:|---|---:|---:|---:|---|---:|---:|---:|
| 1.0 | `σa 1 · σR×1` | 0.4379 | 58.25 | 2.6585 | `σa 2 · σR×2` | 0.5730 | 11.00 | 1.1107 |
| 2.0 | `σa 2 · σR×1` | 0.4778 | 37.50 | 2.5970 | `σa 4 · σR×2` | 0.6102 | 7.25 | 0.9393 |
| 4.0 | `σa 4 · σR×1` | 0.5196 | 57.25 | 2.4530 | `σa 8 · σR×2` | 0.6056 | 10.75 | 0.8498 |

- **Giải thích:** Trong bộ lọc Kalman thuần không có gate ở trạng thái dừng, nhân cả $\sigma_a$ và $\sigma_R$ lên $k = 2$ lần (tức nhân $Q$ và $R$ lên $k^2 = 4$ lần) giữ nguyên hệ số khuếch đại $K = P H^T (H P H^T + R)^{-1}$ nên quỹ đạo ước lượng không đổi, còn hiệp phương sai sai lệch $S$ tăng 4 lần khiến $\text{NIS} = y^T S^{-1} y$ giảm đi khoảng $k^2$ lần. Tuy nhiên trong tracker AV, **cổng Mahalanobis dùng ngưỡng cố định $d^2 = y^T S^{-1} y \le 9.21$** (đồng thời phương sai vận tốc khởi tạo $P_{vv} = 100 I$ không nhân theo $k^2$). Khi $S$ tăng ~4 lần, bán kính cổng trong không gian mét nở ra ~2 lần; nhờ đó bộ lọc giữ được các phép đo khi xe máy lượn mạnh, cắt giảm mạnh `IDSW` (`58.25 → 11.00`, `37.50 → 7.25`) và kéo **cả HOTA tăng mạnh lẫn NIS giảm sâu** dù tỉ lệ $\sigma_a / \sigma_R$ giữ nguyên.

- **Đối chiếu dự đoán ban đầu:**
  - **Đúng** ở cơ chế nền: cấu hình mặc định thực sự `overconfident` (`NIS_mean = 2.5892`), gây rớt gate hàng loạt (`IDSW eval = 50.00`).
  - **Sai** ở vị trí cực đại: dự đoán ban đầu cho rằng `σa 2–4 · σR×2` đạt HOTA cao nhất còn `σa 8 · σR×3` sẽ tụt do cổng quá rộng. Thực tế trên mật độ `normal`, `σa 8 · σR×3` đạt HOTA cao nhất (`0.6237` tuning, `0.6402` eval) vì mật độ xe `normal` đủ thưa để lợi ích "không làm đứt track khi xe cơ động" áp đảo hoàn toàn rủi ro ghép nhầm. (Nhược điểm của cổng quá rộng chỉ lộ rõ khi tăng mật độ lên `dense` ở thí nghiệm B.)

---

## 3. Liên kết · thí nghiệm B

**Dự đoán ban đầu** (nguyên văn `predictions.B.text` trong `src/av/results.json`):
> Dự đoán trong thang B (eval, normal và dense, trung bình 4 seed), bước '+ ByteTrack 2 tầng' sẽ tăng HOTA và IDF1 mạnh nhất đồng thời giảm mạnh IDSW, vì xe máy ở xa hoặc bị xe buýt/xe tải che một phần có điểm LiDAR tụt xuống khoảng [0.1, 0.5) bị tầng 1 bỏ qua; tầng 2 với gate 5.99 cứu lại các track đã confirmed mà không tạo track rác. Bước Mahalanobis hơn Euclid 2 m nhờ gate giãn theo P sau khi trôi (coasting), còn Hungarian chỉ hơn greedy rất ít do sau gate phần lớn hàng chỉ có 1 ứng viên, chênh lệch rõ hơn ở mật độ dense.

### Bảng kết quả toàn bộ 5 bậc (`eval`, trung bình 4 seed, nền `σa 8 · σR×3`)

| Bậc cấu hình | HOTA eval normal | AssA eval normal | IDF1 eval normal | MOTA eval normal | IDSW eval normal | HOTA eval dense | IDF1 eval dense | IDSW eval dense |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Euclid 2 m · greedy · 1 tầng | 0.6119 | 0.6835 | 0.6774 | 0.5647 | 5.25 | 0.5505 | 0.6516 | 9.25 |
| Mahalanobis · greedy · 1 tầng | 0.6208 | 0.6987 | 0.6948 | 0.5708 | 5.75 | 0.5455 | 0.6483 | 14.50 |
| Mahalanobis · Hungarian · 1 tầng | 0.6215 | 0.6987 | 0.6948 | 0.5709 | 5.50 | 0.5496 | 0.6488 | 9.25 |
| `+ ByteTrack 2 tầng` *(chọn)* | **0.6402** | 0.6924 | **0.7275** | **0.6135** | 5.00 | 0.5613 | 0.6485 | 7.75 |
| Euclid 2 m · Hungarian · 2 tầng | 0.6325 | 0.6912 | 0.7055 | 0.5990 | **4.75** | **0.5739** | **0.6625** | **7.50** |

- **Bậc tăng HOTA nhiều nhất và cơ chế:** Trên `eval, normal`, **`+ ByteTrack 2 tầng`** tăng HOTA nhiều nhất: từ `0.6215` lên `0.6402` (`+0.0187`), đồng thời đẩy `IDF1` tăng `+0.0327` (`0.6948 → 0.7275`) và `MOTA` tăng `+0.0426` (`0.5709 → 0.6135`), khớp dự đoán. Cơ chế: công thức điểm LiDAR giảm theo khoảng cách và độ che khuất, đặc biệt xe máy bị trừ thêm `0.12`, khiến nhiều detection thật rơi vào dải `[0.1, 0.5)` bị tầng 1 (`high = 0.5`) loại; tầng 2 dùng cổng chặt hơn (`gate_2 = 5.99`, phân vị 95% của $\chi^2_2$) cứu lại các track đã `confirmed` mà không cho phép detection điểm thấp mở track mới.
- **Hungarian so với greedy:**
  - Trên `eval, normal` (1 tầng Mahalanobis), Hungarian chỉ nhỉnh hơn greedy `+0.0007` HOTA (`0.6215` vs `0.6208`, `IDSW` `5.50` vs `5.75`, `IDF1` bằng nhau `0.6948`).
  - Trên `eval, dense`, Hungarian tăng `+0.0041` HOTA (`0.5496` vs `0.5455`) và giảm mạnh `IDSW` từ `14.50` xuống `9.25` (`-5.25`).
  - **Lý do định lượng (đo trực tiếp số ứng viên qua gate mỗi hàng trên 4 seed tuning):** Ở `normal`, trung bình chỉ có **`0.83` ứng viên/hàng** với **`91.7%`** số hàng có `≤ 1` ứng viên (chỉ `8.3%` có `≥ 2` ứng viên cạnh tranh) — khi mỗi hàng chỉ có 0 hoặc 1 lựa chọn, greedy và Hungarian cho cùng nghiệm. Sang `dense`, tỷ lệ hàng có `≥ 2` ứng viên tăng lên **`12.5%`** (trung bình `0.89`), lúc đó tối ưu tổng chi phí toàn cục của Hungarian giải quyết xung đột giữa các xe máy gần nhau tốt hơn greedy.
- **Mật độ `dense` có đổi kết luận không (và đối chiếu dự đoán)?** **Có.** Dự đoán ban đầu đúng ở hai điểm chính (`+ ByteTrack 2 tầng` nhảy mạnh nhất trên `normal`, và Hungarian chỉ nhỉnh hơn greedy rõ hơn ở `dense`), nhưng **sai** ở nhận định Mahalanobis giữ lợi thế trước `Euclid 2 m`: trên `eval, normal`, Mahalanobis + ByteTrack thắng `Euclid 2 m + ByteTrack` (`0.6402` vs `0.6325`), còn trên `eval, dense`, **`Euclid 2 m · Hungarian · 2 tầng` đạt HOTA `0.5739` và IDF1 `0.6625`, vượt ngược Mahalanobis + ByteTrack (`0.5613` và `0.6485`)**, đồng thời giảm một nửa `FP` (`10.75` vs `20.25`) và giữ `AssA` cao hơn rõ rệt (`0.6364` vs `0.5832`). Nguyên nhân là bộ nhiễu `σa 8 · σR×3` làm cổng Mahalanobis quá rộng khi có 16 xe máy sát nhau và nhiều bụi nước: tầng 2 dễ hút nhầm nhiễu hoặc xe máy kế cận, trong khi cổng cứng 2 m của Euclid chặn triệt để các ghép nối quá xa.

---

## 4. Vòng đời · thí nghiệm C

**Dự đoán ban đầu** (nguyên văn `predictions.C.text` trong `src/av/results.json`):
> Dự đoán trong thí nghiệm C (tuning/eval, normal, trung bình 4 seed), giảm n_init xuống 1 sẽ tăng HOTA nhờ bỏ độ trễ xác nhận 2 khung (giảm FN khi xe mới vào vùng chấm hoặc tái xuất), trong khi FP chỉ tăng nhẹ vì new_thresh=0.6 đã chặn phần lớn bóng ma mưa (score 0.1-0.45), chỉ còn biển báo thỉnh thoảng vượt 0.6. Về max_age, max_age=3 (0.3 s) sẽ làm IDSW tăng mạnh và HOTA tụt do track chết ngay khi bị che ngắn sau xe buýt/xe tải; tăng max_age lên 40 (4 s) giúp sống qua quãng che dài hơn (giảm IDSW), nhưng với sigma_a=8 lớn thì P phình to sau vài giây trôi có thể gây ghép nhầm vật khác hoặc tăng FP.

- **Cấu hình chọn so với mặc định (`eval, normal, trung bình 4 seed`):**
  - Mặc định (`n_init 3 · max_age 10`): `HOTA = 0.6402`, `AssA = 0.6924`, `IDF1 = 0.7275`, `MOTA = 0.6135`, `FP = 12.25`, `IDSW = 5.00`.
  - Cấu hình chọn (`n_init 1 · max_age 10`): **`HOTA = 0.6576` (`+0.0174`)**, `AssA = 0.7017`, `IDF1 = 0.7425`, `MOTA = 0.6380`, `FN` giảm mạnh (`1097.00 → 1008.00`), đánh đổi **`FP` tăng từ `12.25` lên `32.00`** và **`IDSW` tăng nhẹ từ `5.00` lên `6.75`**.
- **Đánh đổi quan sát trên lưới C (`tuning, normal, trung bình 4 seed`):**
  - **`n_init` nhỏ (`1` vs `3` vs `5` ở `max_age = 10`):** Giảm `n_init` xuống `1` loại bỏ độ trễ khởi tạo 2 khung và tránh xóa oan track `tentative` khi rớt 1 khung đầu, giúp `HOTA` tăng `0.6237 → 0.6540` và `DetA` tăng `0.6118 → 0.6576`, nhưng kéo `FP` tăng `2.00 → 28.50` (do biển báo bên đường đôi lúc vượt `new_thresh = 0.6` được xác nhận ngay). Ngược lại `n_init = 5` hạ `FP` xuống `1.50` nhưng làm mất recall quá nhiều (`HOTA` tụt xuống `0.5899`).
  - **`max_age` ngắn (`3`) và quá dài (`40`) ở `n_init = 1`:** Với `max_age = 3` (0.3 s), track bị xóa ngay sau các quãng che ngắn, làm `IDSW` nhảy lên `21.25` và `HOTA` tụt xuống `0.5706`. Với `max_age = 40` (4.0 s), đúng như cơ chế dự đoán ở cuối giả thuyết, việc giữ track trôi tới 4 giây với `σa = 8 m/s²` làm hiệp phương sai $P$ phình cực lớn; các "track xác sống" quét trúng phép đo của xe khác hoặc bóng ma bụi nước, làm **`IDSW` tăng vọt từ `11.25` lên `36.00`** và **`FP` tăng từ `28.50` lên `78.00`**, kéo `HOTA` giảm còn `0.6316`. Như vậy `max_age = 10` (1.0 s) là điểm cân bằng tối ưu trên lưới.

---

## 5. Lỗi còn lại · diagnose và trình xem

### Bảng `diagnose` trên 4 seed tuning (`normal`, cấu hình chọn ở C: `σa 8 · σR×3 · n_init 1 · max_age 10`)

| Seed | id_changes | swap_0gap | gap_2_10 | gap_11plus | bike | car_bus | pair_bikes | after_occlusion | lost_tracks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `819882` | 24 | 12 | 9 | 3 | 20 | 4 | 8 | 1 | 515 |
| `431954` | 3 | 1 | 1 | 1 | 3 | 0 | 3 | 0 | 442 |
| `608535` | 14 | 2 | 7 | 5 | 13 | 1 | 2 | 1 | 485 |
| `629532` | 4 | 1 | 3 | 0 | 4 | 0 | 0 | 0 | 330 |
| **Tổng (4 seed)** | **45** | **16** | **20** | **9** | **40** | **5** | **13** | **2** | **1772** |

- **Nhóm lỗi đổi ID nhiều nhất và nguyên nhân:**
  - Theo khoảng mất dấu, nhiều nhất là **`gap_2_10` (`20/45 = 44.4%`)** và sát sau là **`swap_0gap` (`16/45 = 35.6%`)**; nhóm `gap_11plus` (vượt `max_age = 10`) chiếm `9/45 = 20.0%`.
  - Theo đối tượng và ngữ cảnh, **`bike` chiếm áp đảo `40/45` (`88.9%`)**, trong đó riêng cờ **`pair_bikes` (cặp xe máy chạy song song rồi đổi chỗ) chiếm `13/45` (`28.9%`)**, còn `after_occlusion` chỉ chiếm `2/45` (`4.4%`). Cơ chế là xe máy có thân nhỏ (điểm LiDAR thấp hơn `0.12`, dễ rớt 2–5 khung rồi tái xuất lệch vị trí) và thường chen sát nhau ở vạch làn, trong khi cổng Mahalanobis dưới `σa 8 · σR×3` đủ rộng để hai track kề nhau giành nhầm detection của nhau.
- **Ví dụ cụ thể xem qua trình xem 3D (`results/view_tuning0_normal.html`, seed `819882`):**
  - Sự kiện từ `results/diagnose_tuning_events.csv`: **`seed 819882`, `t = 11.8 s`, `actor 18` (`bike`, `pair_bike = True`): `old_id #5 → new_id #4`, `gap_steps = 1`**, sau đó tiếp tục đảo ngược qua lại giữa `#4` và `#5` ở các mốc `12.2 s, 12.3 s, 12.4 s, 15.6 s, 15.7 s` (6 lần đổi ID liên tiếp). Kiểm tra tọa độ thực trong cảnh tại `t = 11.8 s`: hai xe máy song song `actor 17` (`93.3, -1.6 m`) và `actor 18` (`93.0, -2.7 m`) chỉ cách nhau **`1.17 m`** ngay trước thời điểm xe buýt bắt đầu dừng đón khách (`t = 11.96 s`). Vì bán kính cổng Mahalanobis lớn hơn `1.17 m` và cả hai chỉ có cùng kiểu phép đo tâm điểm 2D `[px, py]`, chỉ cần nhiễu LiDAR dao động vài chục cm là phép gán tối ưu đảo nhãn giữa hai track `#4` và `#5`.
  - Ngoài ra ở cùng seed `819882`, sự kiện `t = 5.2 s`, `actor 4` (`car`, `after_occlusion = True`) đổi `old_id #10 → new_id #14` với `gap_steps = 39` (`3.9 s`), cho thấy các lần che khuất hoàn toàn thực tế kéo dài vượt xa `max_age = 10`.
- **Thông tin tracker cần thêm để sửa lỗi này:**
  1. **Kích thước hộp 3D (`length, width, height`) và góc hướng (`yaw`)** của LiDAR hoặc **vận tốc xuyên tâm Doppler từ Radar** để phân biệt pha bứt tốc/nghiêng lái của hai xe máy đi song song cách `1.17 m`.
  2. **Đặc trưng ngoại hình từ camera (camera-LiDAR fusion)** để nhận dạng lại đúng phương tiện sau các quãng che khuất dài `3–20 s` vượt quá `max_age`.

---

## 6. Thí nghiệm D (mở)

- **Giả thuyết** (nguyên văn `predictions.D.text` trong `src/av/results.json`):
  > Giả thuyết (eval/tuning, normal và dense, trung bình 4 seed): Bật oru=True (OC-SORT Observation-centric Re-Update) sẽ chỉ cải thiện rất ít hoặc gần như không đổi HOTA/IDSW so với C-chosen (max_age=10, sigma_a=8, r_scale=3), thậm chí có thể giảm nhẹ trên dense. Cơ chế: theo diagnose_tuning_events.csv, các lần bị che thực sự kéo dài 32-205 bước (3.2-20.5 s), vượt xa max_age=10 nên track đã bị xoá trước khi vật tái xuất và ORU không được kích hoạt; còn với các khoảng trống ngắn 2-10 bước mà track sống sót, mô hình sigma_a=8 vốn đã cập nhật vận tốc rất nhanh, trong khi nội suy đường thẳng của ORU làm co nhỏ hiệp phương sai P giả tạo và có thể hơi lệch quỹ đạo xe máy đang lượn ngang.
- **Lần thử trên tuning và lựa chọn chốt `--final`:**
  - Thử nghiệm đúng **một thay đổi chính**: bật Bonus ORU (`oru: true`) với nhãn `oru-on` từ tệp `src/av/configs/D-oru.json`:
    ```json
    {
      "oru": true
    }
    ```
  - Trên tuning, `oru-on` cho `HOTA = 0.6492` (`normal`, so với `0.6540` của `C-chosen`) và `0.5986` (`dense`, so với `0.6020` của `C-chosen`), đúng với giả thuyết không kỳ vọng bước nhảy lớn. Chạy `D --final --label oru-on` đúng một lần trên eval để kiểm định giả thuyết trên tập độc lập và hoàn thiện phép đo cho mục Bonus ORU.

### Bảng so sánh `C-chosen` vs `oru-on` (trung bình 4 seed)

| Cấu hình | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense | IDF1 eval normal | IDF1 eval dense | IDSW eval normal | IDSW eval dense | NIS_mean eval normal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C-chosen` (`oru=False`) | 0.6540 | 0.6020 | 0.6576 | 0.5890 | 0.7425 | 0.6905 | 6.75 | 9.75 | 0.4308 |
| `oru-on` (`oru=True`) | 0.6492 | 0.5986 | 0.6564 | 0.5930 | 0.7433 | 0.6975 | 6.50 | 8.75 | 0.4517 |
| Chênh lệch (`oru-on − C`) | `-0.0048` | `-0.0034` | `-0.0012` | `+0.0040` | `+0.0008` | `+0.0070` | `-0.25` | `-1.00` | `+0.0209` |

- **Kết luận trung thực và cơ chế:** Bật `oru=True` **không mang lại cải thiện nhất quán** trong kịch bản AV `RushHour` — tác động chỉ nằm trong biên độ nhiễu rất nhỏ (`-0.0012` HOTA trên `eval normal`, `+0.0040` HOTA trên `eval dense`, và âm nhẹ `-0.0048` / `-0.0034` trên `tuning`). Kết quả này xác nhận giả thuyết ban đầu với hai cơ chế định lượng:
  1. Đo trực tiếp số lần gọi `oru_reupdate` trên 4 seed tuning `normal` cho thấy ORU kích hoạt `1.961` lần, nhưng **`1.376` lần (70.2%) chỉ có `gap = 2 bước` (`0.2 s`)** và **`369` lần (18.8%) có `gap = 3 bước`** — tổng cộng **`89.0%` số lần kích hoạt có `gap ≤ 3 bước`** (trung vị `2.0 bước`, trung bình `2.5 bước`), chỉ có `22/1.961` lần (`1.1%`) có `gap ≥ 7 bước`. Trong khi đó, theo `diagnose_tuning_events.csv`, các quãng bị che khuất thực sự sau xe buýt/xe tải dài `30–205 bước` (ví dụ `39 bước` ở seed `819882`, `32 bước` ở seed `608535`), vượt xa `max_age = 10` nên track đã bị xóa trước khi vật tái xuất và ORU không bao giờ chạy trên chúng.
  2. Trên các quãng ngắn `2–3 bước`, việc chạy lại `gap` bước `kf_update` bằng phép đo ảo nội suy thẳng vừa ít tạo khác biệt về vận tốc (do `σa = 8 m/s²` vốn đã hội tụ nhanh sau 1 lần update thật), vừa **làm co nhỏ hiệp phương sai $P$ một cách nhân tạo** — thể hiện trực tiếp qua `NIS_mean` tăng đều ở cả 4 điều kiện (`tuning normal: 0.4307 → 0.4565`, `eval normal: 0.4308 → 0.4517`, `eval dense: 0.4848 → 0.5012`). Ở `eval dense`, hiệu ứng siết nhẹ $P$ vô tình thu gọn bớt cổng Mahalanobis quá rộng, giảm được `1.00 IDSW` (`9.75 → 8.75`) và `1.00 FP` (`30.50 → 29.50`), đẩy HOTA nhích lên `+0.0040`, nhưng không phải lợi ích sửa quỹ đạo sau che khuất dài như thiết kế gốc của OC-SORT.

---

## 7. Metric

Hai ví dụ rõ nét trong số liệu AV nơi **MOTA** và **IDF1 / HOTA** kể hai câu chuyện trái ngược:

1. **Thí nghiệm B (`eval, dense`, trung bình 4 seed):** So sánh `+ ByteTrack 2 tầng` (Mahalanobis) và `Euclid 2 m · Hungarian · 2 tầng`:
   - **MOTA chọn Mahalanobis** với cách biệt rõ: `0.5659` so với `0.5397` (`+0.0262`), vì Mahalanobis có cổng rộng nên gom thêm `+104.25 TP` (`2148.00` vs `2043.75`), làm giảm trực tiếp tỷ lệ `FN / GT`.
   - **HOTA và IDF1 lại chọn Euclid 2 m**: `HOTA = 0.5739` vs `0.5613` (`+0.0126`), `IDF1 = 0.6625` vs `0.6485` (`+0.0140`), `AssA = 0.6364` vs `0.5832` (`+0.0532`). Lý do là MOTA gần như chỉ đo độ phủ phát hiện (từng khung độc lập), bỏ qua việc cổng Mahalanobis rộng làm pha trộn nhận dạng giữa các xe máy dày đặc (`IDFP = 250.75` vs `139.75`), trong khi HOTA ($\sqrt{\text{DetA}\cdot\text{AssA}}$) và IDF1 (ghép toàn cục 1-1 trên cả chuỗi) phạt nặng sự đứt gãy và lẫn ID.
2. **Thí nghiệm C (`tuning, normal`, trung bình 4 seed):** `n_init 1 · max_age 3` đạt **MOTA cao hơn (`0.6549` vs `0.6490`)** so với mặc định `n_init 3 · max_age 10`, nhưng lại có **HOTA thấp hơn hẳn (`0.5706` vs `0.6237`, `-0.0531`) và IDF1 tụt `-0.1037` (`0.6311` vs `0.7348`)**. Nguyên nhân: MOTA chỉ trừ `IDSW / GT = 21.25 / 2670.75 ≈ 0.008` cho 21 lần đổi ID nên bị lấn át bởi mức giảm `FN` khi `n_init = 1`, còn IDF1 và AssA đánh giá tính liên tục danh tính xuyên suốt 40 giây nên phơi bày ngay sự vỡ vụn track (`n_tracks = 28.25` vs `14.00`).

---

## 8. Bonus · ORU (`oru_reupdate`)

- Cài đặt `oru_reupdate` tại `src/av/av_lab/solution.py` vượt qua cả 2 unit test (`test_bonus_oru_follows_virtual_trajectory` và `test_bonus_oru_fixed_values`, tổng `24 passed` toàn bộ nhánh AV).
- Toàn bộ kết quả đo trên cả `tuning` và `eval` (`normal` và `dense`) khi bật `oru=True` cùng phân tích phân bố `gap` thực tế (`89.0%` có `gap ≤ 3 bước` trong 1.961 lần kích hoạt, đối lập với quãng che thực `30–205 bước` vượt `max_age = 10`) đã được trình bày đầy đủ tại **Mục 6 (Thí nghiệm D)**.

---

# Nhánh phụ

Hoàn thiện toàn bộ nhánh **Robot** trong cùng kho với cùng MSSV `2A202603534` (`tuning = [681094, 489843, 407583, 279745]`, `eval = [997905, 839507, 956154, 943399]`):
- Unit test tại `src/robot/`: `27 passed in 0.59s` (8 TODO bắt buộc + Bonus `reid_lookup`).
- Kiểm chứng tái lập `python verify.py --mssv 2A202603534 --rerun` trong `src/robot/`: **0 FAIL**.

## 2. Bộ lọc · thí nghiệm A (Robot)

**Dự đoán ban đầu** (nguyên văn `predictions.A.text` trong `src/robot/results.json`):
> Dự đoán trong thí nghiệm A (eval/tuning, normal, trung bình 4 seed) khi chưa bật CMC, HOTA sẽ đạt cao nhất ở vùng q lớn (1.2-2.4) và r nhỏ hơn mặc định (0.015-0.03), vì khi robot quay ±0.5 rad/s toàn ảnh trượt ~30 px/khung nên mô hình vận tốc đều cần q lớn và r nhỏ (tăng Kalman gain K) để box dự đoán bám kịp phép đo thay vì trễ làm rớt gate IoU 0.2. Tuy nhiên do chưa bù quay camera, NIS_mean ở ô chọn có thể vẫn lớn hơn 4 (overconfident) tại các khung robot bắt đầu hoặc dừng quay.

| Cấu hình | Tham số | HOTA tuning | HOTA eval | DetA eval | AssA eval | IDF1 eval | IDSW eval | NIS_mean eval |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Mặc định | `q 0.6 · r 0.06` | 0.2815 | 0.2968 | 0.4560 | 0.1942 | 0.3503 | 219.00 | 2.5480 |
| Chọn | `q 2.4 · r 0.03` | 0.3172 | 0.3212 | 0.4827 | 0.2145 | 0.3692 | 154.25 | 3.4247 |

- Cấu hình chọn `q 2.4 · r 0.03` khớp vùng dự đoán và đưa `NIS_mean eval` lên `3.4247` (`NIS_in95 = 0.8478`), sát mức nhất quán của phép đo 4 chiều (`[3.2, 4.8]`), dù chưa vượt quá `4` vì `q = 2.4` đã đủ lớn để gánh phần lớn độ trượt khi quay.
- **Tác động của cùng tỉ lệ `q / r` trên nhánh Robot (`tuning, normal`):** Khác hẳn AV, khi giữ nguyên `q / r = 80`, cặp `q 1.2 · r 0.015` và `q 2.4 · r 0.03` cho **HOTA gần như bất biến** (`0.3170` vs `0.3172`, `IDF1 = 0.3739` ở cả hai), trong khi **`NIS_mean` giảm gần đúng 4 lần (`12.9440 → 3.4365`)**; tương tự ở `q / r = 40`: `q 0.6 · r 0.015` (`HOTA 0.3105, NIS 19.6380`) vs `q 1.2 · r 0.03` (`HOTA 0.3100, NIS 5.1245`) vs `q 2.4 · r 0.06` (`HOTA 0.3074, NIS 1.3560`). Lý do: Robot dùng **cổng IoU độc lập với hiệp phương sai $P$**, nên nhân $(q, r)$ lên 2 lần không đổi cổng ghép và giữ nguyên $K$ ở trạng thái dừng, chỉ làm $S$ tăng $2^2 = 4$ lần và chia NIS cho ~4.

## 3. Liên kết · thí nghiệm B (Robot)

**Dự đoán ban đầu** (nguyên văn `predictions.B.text` trong `src/robot/results.json`):
> Dự đoán trong thang B của nhánh Robot (eval, normal và dense, trung bình 4 seed), bước '+ bù chuyển động camera (CMC)' sẽ tăng HOTA, AssA và IDF1 mạnh nhất đồng thời giảm mạnh IDSW, vì khi robot quay ±0.5-0.6 rad/s cả ảnh trượt ngang ~30-36 px/khung vượt quá chiều rộng box người ở xa khiến IoU rơi về 0 và toàn bộ track đứt cùng lúc. Bước '+ ReID' khi đứng riêng tăng ít hơn do luật proximity=0.5 không dùng ngoại hình khi box lệch xa; kết hợp '+ ReID + CMC' sẽ cao nhất (đặc biệt ở mật độ dense nhiều cặp cắt nhau) vì CMC giữ box chồng lấp để ReID phân biệt khi hai người đi cắt mặt nhau. Hungarian chỉ nhỉnh hơn greedy nhẹ ở các tình huống cắt nhau.

| Bậc cấu hình (Robot, nền `q 2.4 · r 0.03`) | HOTA eval normal | IDF1 eval normal | IDSW eval normal | HOTA eval dense | IDF1 eval dense | IDSW eval dense |
|---|---:|---:|---:|---:|---:|---:|
| IoU · greedy · 1 tầng | 0.3174 | 0.3721 | 158.50 | 0.2820 | 0.3389 | 259.50 |
| IoU · Hungarian · 1 tầng | 0.3099 | 0.3633 | 158.50 | 0.2825 | 0.3392 | 258.25 |
| + ByteTrack 2 tầng | 0.3212 | 0.3692 | 154.25 | 0.2955 | 0.3512 | 259.75 |
| + ngoại hình (ReID) | 0.3341 | 0.3881 | 147.50 | 0.2971 | 0.3537 | 253.50 |
| + bù chuyển động camera (CMC) | 0.3886 | 0.4218 | 92.75 | 0.3476 | 0.3854 | 146.50 |
| `+ ReID + CMC` *(chọn)* | **0.4029** | **0.4435** | **82.25** | **0.3517** | **0.3921** | **134.25** |

- Đúng như dự đoán, **`+ bù chuyển động camera (CMC)`** là bước đột phá lớn nhất ở cả `normal` (`0.3212 → 0.3886`, `+0.0674` HOTA; `IDSW: 154.25 → 92.75`) lẫn `dense` (`0.2955 → 0.3476`, `+0.0521` HOTA; `IDSW: 259.75 → 146.50`), và khi khử trượt quay camera thì `NIS_mean eval normal` giảm từ `3.4247` xuống `2.4165` (vì `q = 2.4` không còn phải gánh gia tốc quay). Kết hợp `+ ReID + CMC` đạt đỉnh ở cả hai mật độ (`0.4029` normal, `0.3517` dense).
- Hungarian hầu như không khác greedy (`0.3099` vs `0.3174` trên `normal`; `0.2825` vs `0.2820` trên `dense`) vì sau gate `min_iou = 0.2`, tới **`99.2%`** số hàng trên `normal` (`99.0%` trên `dense`) chỉ còn `≤ 1` ứng viên.

## 4. Vòng đời · thí nghiệm C (Robot)

**Dự đoán ban đầu** (nguyên văn `predictions.C.text` trong `src/robot/results.json`):
> Dự đoán trong thí nghiệm C của nhánh Robot (tuning/eval, normal, trung bình 4 seed), n_init=1 sẽ tăng HOTA và DetA nhờ loại bỏ độ trễ 2 khung khi người mới vào khung hình hoặc quay lại sau cú quét camera, trong khi FP chỉ tăng nhẹ vì new_thresh=0.7 đã chặn phần lớn box rác (0.1-0.5) và ma-nơ-canh (trung bình 0.48). Về max_age, max_age=5 (0.5 s) quá ngắn cho quãng khuất sau cột (1-2 s) nên IDSW sẽ tăng và IDF1/HOTA giảm; còn tăng max_age lên 30-60 giữ được track qua khuất cột ngắn, nhưng tới 60 khung (6 s) box dự đoán theo vận tốc đều dễ trôi sai vị trí nên lợi ích bão hòa so với max_age=30.

- Cấu hình chọn **`n_init 1 · max_age 30`** so với mặc định `n_init 3 · max_age 30` (`eval, normal, trung bình 4 seed`): `HOTA` tăng `0.4029 → 0.4160` (`+0.0131`), `DetA` tăng `0.5840 → 0.6206`, `MOTA` tăng `0.6558 → 0.6972`, `FP` gần như không đổi (`15.25 → 15.50`), đánh đổi `IDSW` tăng nhẹ `82.25 → 93.75`. Trên tuning, `max_age = 5` kéo HOTA tụt xuống `0.3651` (`IDSW = 121.00`), còn `max_age = 60` bão hòa (`0.4025` vs `0.4049` ở `max_age = 30`).

## 5. Lỗi còn lại, thí nghiệm D & Bonus Re-ID dài hạn (Robot)

- **Bảng `diagnose` trên 4 seed tuning (`normal`, cấu hình C):** Tổng `id_changes = 414`, gồm `swap_0gap = 35` (8.5%), `gap_2_29 = 191` (46.1%), **`reentry_30plus = 188` (45.4%)**, cờ `while_turning = 263` (63.5%), `lookalike = 39` (9.4%).
- **Ví dụ cụ thể (`results/view_tuning0_normal.html`, `seed 681094`):** Khi robot quay sang trái rồi quét trở lại, hàng loạt người ra khỏi trường nhìn 11–15.5 giây và bị xóa quá `max_age = 30`, chẳng hạn **`t = 21.3 s`, `person 13`: `old_id #18 → new_id #25` (`gap = 120 khung = 12.0 s`, `turning = True`)** và **`t = 22.1 s`, `person 0` (`lookalike = True`): `old_id #16 → new_id #29` (`gap = 122 khung`)**.
- **Thí nghiệm D & Bonus `reid_lookup` (`reid_memory`):**
  - Dự đoán ban đầu (nguyên văn `predictions.D.text` trong `src/robot/results.json`):
    > Giả thuyết (tuning/eval, normal và dense, trung bình 4 seed): Bật reid_memory (150-600 khung) sẽ tăng mạnh IDF1, AssA và HOTA đồng thời giảm rõ rệt IDSW so với C-chosen (reid_memory=0), vì theo diagnose_tuning_events.csv có tới 188/414 (45.4%) lần đổi ID thuộc nhóm reentry_30plus (khoảng trống 110-155 khung khi robot quét sang rồi quay lại, vượt quá max_age=30). Lưu đặc trưng EMA vào gallery giúp khôi phục đúng ID cũ khi người tái xuất; tuy nhiên với các cặp mặc giống nhau (khoảng cách cosine ~0.088 < reid_dist=0.15), bộ nhớ quá dài có thể gây nhận nhầm ID giữa hai người trong cặp lookalike.
  - Thử 3 cấu hình `reid_memory` trên tuning (`D-reid150.json`, `D-reid300.json`, `D-reid600.json`): `HOTA tuning normal` tăng đơn điệu `0.4049 → 0.4607 → 0.4800 → 0.4830` (tương ứng `dense`: `0.3543 → 0.4075 → 0.4315 → 0.4353`). Chốt `D --final --label reid-600` (`{"reid_memory": 600}`) một lần trên eval:

| Cấu hình (Robot D) | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense | IDF1 eval normal | IDF1 eval dense | IDSW eval normal | IDSW eval dense | MOTA eval normal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C-chosen` (`reid_memory=0`) | 0.4049 | 0.3543 | 0.4160 | 0.3712 | 0.4442 | 0.4024 | 93.75 | 150.75 | 0.6972 |
| `reid-600` (`reid_memory=600`) | **0.4830** | **0.4353** | **0.5143** | **0.4519** | **0.6146** | **0.5477** | **61.25** | **111.25** | **0.7036** |
| Chênh lệch | `+0.0781` | `+0.0810` | **`+0.0983`** | **`+0.0807`** | **`+0.1704`** | **`+0.1453`** | **`-32.50`** | **`-39.50`** | `+0.0064` |

- **Soi trường hợp hai người mặc giống nhau (*lookalike*):** Kiểm toán chi tiết 4 seed tuning (`normal`) với `reid_memory = 600` cho thấy `reid_lookup` khớp từ gallery tổng cộng **`225` lần**, trong đó **`195/225` (`86.7%`) khôi phục đúng cùng một người** (kéo tổng `reentry_30plus` từ `188` xuống còn `76`, giảm `59.6%`). Tuy nhiên, đúng như cảnh báo giả thuyết, xảy ra **`4` ca ghép nhầm giữa cặp mặc giống nhau** `(person 0, person 1)` ở seed `681094` tại `t = 37.8 s` (`#16` của người 0 gán sang người 1), `t = 40.0 s` (`#31` của người 1 gán sang người 0), `t = 52.0 s` (`#31`: `1→0`) và `t = 54.9 s` (`#16`: `0→1`), cùng `26` ca nhiễu khác. Nguyên nhân là hai vector mẫu của cặp `twins` chỉ cách nhau $1 - 1/\sqrt{1 + 0.45^2} \approx 0.088$, nhỏ hơn ngưỡng `reid_dist = 0.15`. Dù vậy, tỷ lệ cứu đúng `86.7%` áp đảo hoàn toàn `4` ca nhầm `lookalike`, tạo bước nhảy lớn `+0.0983` HOTA và `+0.1704` IDF1 trên `eval normal` (trong khi MOTA gần như đứng yên `+0.0064` — thêm một bằng chứng sắc nét cho sự khác biệt giữa MOTA và HOTA/IDF1).

## So sánh hai nhánh (AV vs Robot)

Thang liên kết **B** của hai nhánh tăng mạnh ở **hai bước hoàn toàn khác nhau** vì cơ chế phá vỡ liên kết chủ đạo trong hai môi trường khác nhau:

- Ở **nhánh AV**, phép đo LiDAR đã được đổi sang **hệ tọa độ world** trước khi vào tracker (chuyển động tự thân của xe ego đã được bù chính xác), nên không tồn tại hiện tượng trôi ảnh do quay cảm biến. Thủ phạm chính làm đứt liên kết là các xe máy nhỏ/ở xa hoặc bị xe buýt/xe tải che một phần có điểm tin cậy rơi xuống dải thấp `[0.1, 0.5)`. Vì vậy, bước tăng HOTA mạnh nhất ở AV là **`+ ByteTrack 2 tầng`**, đẩy `HOTA (eval, normal, trung bình 4 seed)` từ **`0.6215` lên `0.6402` (`+0.0187`)** và `IDF1` từ `0.6948` lên `0.7275` (`+0.0327`), trong khi đổi từ Euclid sang Mahalanobis chỉ tăng `+0.0089` (`0.6119 → 0.6208`).
- Ngược lại, ở **nhánh Robot**, tracker hoạt động trực tiếp trên **tọa độ box ảnh 2D** gắn trên robot quay với vận tốc góc `±0.5–0.6 rad/s` (làm toàn bộ ảnh trượt ngang `~30–36 px` mỗi khung `0.1 s`, lớn bằng hoặc vượt chiều rộng box người ở xa `8–12 m`, đánh sập IoU xuống 0). Do đó `+ ByteTrack 2 tầng` chỉ nâng `HOTA (eval, normal, trung bình 4 seed)` nhẹ từ `0.3099` lên `0.3212` (`+0.0113`), còn bước nhảy áp đảo là **`+ bù chuyển động camera (CMC)`**, đẩy HOTA vọt từ **`0.3212` lên `0.3886` (`+0.0674`)** và cắt `IDSW` từ `154.25` xuống `92.75` (`-61.50`), trước khi `+ ReID + CMC` đưa tiếp lên `0.4029`.
- Tương ứng, hai nhánh cũng cho thấy bài học thiết kế hệ thống đối lập ở hai khâu còn lại: cùng tỉ lệ nhiễu $q/r$ làm thay đổi HOTA mạnh ở AV (do cổng Mahalanobis phụ thuộc $S$) nhưng gần như bất biến ở Robot (do cổng IoU độc lập $P$); và ở thí nghiệm D, **ORU** trên AV chỉ tác động biên độ nhỏ (`eval normal: 0.6576 → 0.6564`) vì đa số khoảng trống sống sót chỉ `2–3 bước`, trong khi **Re-ID dài hạn** trên Robot tạo cú nhảy cực lớn (`eval normal: 0.4160 → 0.5143`, `+0.0983`) vì đánh trúng đúng `45.4%` lỗi `reentry_30plus` do góc nhìn camera hẹp bị robot quét qua lại.
