# Báo cáo Day 25 · Lập kế hoạch và điều khiển · Nhánh AV

- Họ tên: Tống Thiên Bảo (`TongThienBao`)
- MSSV: `2A202603461`
- Repo: https://github.com/bato-bato/K5-L3-Track4-DAY25-TongThienBao-2A202603461-AV
- Môi trường chạy: Python `3.12.10`, NumPy `2.5.5`, pytest `9.2.0` (`src/av/.venv`, chạy offline trên CPU Windows); mã băm `src/av/av_lab/solution.py`: `d52832a15362`.

Lấy số đo trực tiếp từ `src/av/results.json` và `src/av/results/*.csv` (`parking.csv`, `delay_sweep.csv`, `tune.csv`, `eval.csv`, `runs.csv`). Mọi kết quả trong báo cáo là kết quả **mô phỏng** trong AI20K-AV-SIM (tác giả: anh Nguyễn Mậu Dũng), với trễ actuator được bọc bên ngoài simulator bởi `av_lab/delay.py`, không suy ra cho xe thật. Mọi so sánh và xếp hạng đều ghi rõ **metric** và **điều kiện** (tốc độ `m/s`, độ trễ `s`, có/không có xe khác).

---

## 0. Dự đoán so với kết quả

Toàn bộ 3 dự đoán C, A, B đều được ghi bằng `run_lab.py predict` **trước** lần chạy đầu tiên của từng thí nghiệm (kiểm chứng bằng dấu thời gian và `prediction_sha` trong `results.json` và `results/runs.csv`).

| TN | Dự đoán (chép nguyên văn từ `results.json`, kèm thời điểm ghi) | Kết quả đo | Đúng / sai | Vì sao |
|---|---|---|---|---|
| **C** | *(23:31:23)* "Minh doan 3/3 bai do se hop le, toi dich va khong va cham (ok=3/3) o toc do bam duong 1.5 m/s, do cong lon nhat khoang 0.25-0.40 1/m, vi ban kinh quay nho nhat cua xe la L/tan(0.55)=4.57 m lon hon ban kinh fillet 3.0 m (kappa=0.333 1/m) nhung lam phong vat can 2 o ket hop bien ngang margin=0.3 m du bu sai so bam duong cua pure pursuit." | Ở tốc độ bám đường 1,5 m/s trên 3 seed parking cá nhân: `3/3` bãi hợp lệ, tới đích và không va chạm (`ok = 3/3`, `max_cte = 0,343–0,350 m`); độ cong lớn nhất đo được lần lượt là `0,477`, `0,392` và `0,416 1/m` (`1/3` bãi đạt `curvature_ok ≤ 0,40 1/m`). | **Đúng một phần** (đúng `ok = 3/3` và cơ chế bù sai số bám đường, sai một phần ở khoảng `max_curvature`). | Dự đoán đúng việc làm phồng vật cản và biên ngang `margin = 0,3 m` đủ để pure pursuit (tốc độ 1,5 m/s) hấp thụ độ lệch bám đường `~0,34–0,35 m` mà không va chạm. Tuy nhiên, 2/3 bãi có `max_curvature` hơi vượt `0,40 1/m` (`0,416` và `0,477 1/m`) vì ở khúc cua vào ô đỗ có đoạn nối giữa ngắn nên `fillet` phải giới hạn bán kính theo `cap = 0,5 * l` xuống nhỏ hơn `3,0 m`. |
| **A** | *(23:31:37)* "Mình đoán Stanley sẽ hỏng trước (off_road, completed=False, CTE rms tăng mạnh) ở tốc độ cao 23-30 m/s từ trễ 0,2 s trở lên, còn pure pursuit vẫn hoàn thành ở hầu hết mức tốc độ và trễ đến 0,3 s với CTE rms tăng dần; vì Stanley đo sai số tại trục trước (L/2=1,4 m, không có look-ahead) và có hệ số vòng hướng v/L làm độ trễ pha (v/L)*tau vượt pi/2 ở 23-30 m/s, tau=0,2 s (quãng v*tau = 4,6-6,0 m >> 1,4 m), trong khi pure pursuit nhìn trước l_d = max(4, 0,5*v) > v*tau tạo dự báo pha ổn định. Với bonus MPC, bản không bù trễ sẽ suy giảm mạnh ở trễ 0,2-0,3 s và tốc độ cao, còn bản có bù trễ (comp_delay=tau) sẽ giữ hoàn thành và CTE rms thấp." | Trên đường trống (`seed = 12687545332345470442`): giữa 2 luật bắt buộc, **Stanley hỏng trước** ở `23 m/s` và `30 m/s` ngay từ `τ = 0,2 s` (`off_road`, CTE rms `0,387 m` và `0,361 m`), trong khi pure pursuit hoàn thành cả 3 tốc độ (`15 / 23 / 30 m/s`) ở `τ = 0,2 s` (CTE rms `0,015 / 0,023 / 0,027 m`), nhưng **cả pure pursuit và Stanley đều hỏng (`off_road`) ở `τ = 0,3 s`** trên cả 3 tốc độ. Với bonus MPC: bản không bù trễ hỏng từ `τ = 0,2 s` ở cả 3 tốc độ (`15 / 23 / 30 m/s`), còn `mpc + bù trễ` hoàn thành `9/9` ở mọi tốc độ và trễ `0,1–0,3 s` (CTE rms `0,016–0,032 m`). | **Đúng phần lớn** (đúng luật hỏng trước ở 23–30 m/s tại `τ = 0,2 s`, đúng cả 2 nhánh MPC; **sai ở mức trễ `0,3 s` của pure pursuit**). | Ngưỡng ổn định vòng hướng $(v/L)\tau > \pi/2$ giải thích chính xác việc Stanley hỏng ở 23–30 m/s tại `τ = 0,2 s` và 15 m/s tại `τ = 0,3 s`. Chỗ dự đoán lạc quan cho pure pursuit ở `τ = 0,3 s` là do mới xét gần đúng bậc 1 (`l_d = 0,5 v > v·τ`), chưa tính đủ hiệu ứng trễ 6 bước rời rạc (20 Hz) trên hệ bậc 2 ghép `(e_y, e_psi)` kết hợp giới hạn tốc độ đánh lái `1,2 rad/s` làm biên độ pha của pure pursuit cũng mất hẳn ở `τ = 0,3 s`. |
| **B** | *(23:32:36)* "Mình đoán tham số (k_lat, k_soft) chọn trên 4 seed tuning ở trễ 0,1 s (xu hướng k_lat nhỏ hoặc trung bình và k_soft trung bình-lớn để giảm dao động) sẽ hoàn thành 4/4 seed eval ở trễ 0 s (CTE rms <= 0,30 m, jerk_max_settled <= 8 m/s^3, lat_acc_max <= 3,0 m/s^2) và hoàn thành 4/4 ở trễ 0,1 s, nhưng sẽ hỏng mạnh (completed giảm còn 0/4 hoặc rất thấp, off_road/collision, CTE rms và jerk tăng vọt) ở trễ 0,2 s và 0,3 s; vì Controller dùng luật Stanley đo tại trục trước nên ở tốc độ 23 m/s, độ trễ pha vòng hướng (v/L)*tau vượt ngưỡng ổn định pi/2 từ tau=0,2 s (v*tau = 4,6-6,9 m >> L/2 = 1,4 m), và chỉnh (k_lat, k_soft) không khắc phục được bất ổn pha vòng hướng cũng như phanh/lái trễ khi đổi làn tránh xe khác." | `tune` ở `τ = 0,1 s` chọn `k_lat = 2,5, k_soft = 1,0`. Trên 4 seed eval (`v_set = 23 m/s`, có xe khác, không filter): `τ = 0,0 s` hoàn thành `4/4` (CTE rms trung vị `0,243 m`, `jerk_max_settled` `6,233 m/s³`, `lat_acc_max` `1,143 m/s²` — đạt `3/3` ngưỡng); `τ = 0,1 s` hoàn thành `4/4` (CTE rms `0,242 m`); `τ = 0,2 s` hoàn thành `0/4` (`off_road`, CTE rms `0,629 m`); `τ = 0,3 s` hoàn thành `0/4` (`off_road`, CTE rms `0,612 m`). | **Đúng phần lớn** (đúng toàn bộ hành vi hoàn thành `4/4 → 4/4 → 0/4 → 0/4` và chất lượng trễ 0; **sai ở xu hướng tham số mà `tune` chọn**). | Ở `τ = 0,1 s`, hệ Stanley vẫn còn nằm trong vùng ổn định (`(v/L)τ ≈ 0,82 < 1,57`) nên cả `9/9` tổ hợp trên lưới tuning đều hoàn thành `4/4`. Do đó tiêu chí chọn theo CTE rms trung vị nhỏ nhất ưu tiên độ lợi phản ứng mạnh nhất (`k_lat = 2,5, k_soft = 1,0`, CTE rms `0,2425 m` so với `0,2654 m` ở `k_lat = 0,8, k_soft = 4,0`). Khi mang sang `τ = 0,2–0,3 s`, vừa bất ổn pha vòng hướng vừa độ lợi ngang lớn làm xe văng khỏi đường ngay ở `progress_frac ≈ 0,19–0,23`. |

---

## 1. Động học và đỗ xe (TN C)

- **Bán kính quay tính tay** tại góc lái lớn nhất $\delta_{\max} = 0,55\text{ rad}$, trục cơ sở $L = 2,8\text{ m}$:
  $$R_{\text{trục sau}} = \frac{L}{\tan(\delta_{\max})} = \frac{2,8}{\tan(0,55)} \approx \frac{2,8}{0,613105} \approx 4,567\text{ m}$$
  tức độ cong lớn nhất của quỹ đạo trục sau là $\kappa_{\text{trục sau}} = \frac{1}{R_{\text{trục sau}}} \approx 0,219\text{ m}^{-1}$. (Tại trọng tâm xe với $l_r = L/2 = 1,4\text{ m}$, góc trượt $\beta_{\max} = \arctan(0,5 \tan 0,55) \approx 0,2975\text{ rad}$ cho $R_{\text{tâm}} = \sqrt{R_{\text{trục sau}}^2 + l_r^2} \approx 4,777\text{ m}$, tương ứng $\kappa_{\text{tâm}} \approx 0,209\text{ m}^{-1}$.)
- **So với bán kính fillet `3,0 m` của `plan_parking` và giới hạn độ cong `0,40 1/m` của `check_path`:** cung tròn bán kính `3,0 m` có độ cong $1/3,0 = 0,333\text{ m}^{-1} \le 0,40\text{ m}^{-1}$, tức đạt giới hạn hình học của `check_path`, nhưng vẫn **gắt hơn khả năng quay vật lý tối đa của mô hình xe đạp** ($R_{\min} \approx 4,567\text{ m} > 3,0\text{ m}$, hay $\kappa_{\text{xe}} \approx 0,219\text{ m}^{-1} < 0,333\text{ m}^{-1}$). Do đó, khi `env.follow` lái xe bám đường bằng pure pursuit ở tốc độ `1,5 m/s` (`lookahead = 1,0 m`), xe không thể ôm khít cung bán kính `3,0 m` mà sẽ bị lệch ngang ở các khúc cua; việc đường có chạy lọt hay không phụ thuộc vào khoảng hở an toàn (`inflate` và `margin = 0,3 m`) có đủ chứa sai số bám đường đó hay không.

Kết quả đo trên 3 seed parking cá nhân từ `src/av/results/parking.csv` (bám đường bằng pure pursuit có sẵn ở `1,5 m/s`):

| Seed | Hợp lệ (`valid`) | Độ cong lớn nhất (1/m) | `curvature_ok` (≤ 0,40) | Độ dài (m) | Tới đích (`reached`) | Va chạm (`collision`) | `max_cte` (m) | Thời gian (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `2300869700446833823` | Có (`1`) | 0,477 | Không (`0`) | 36,36 | Có (`1`) | Không (`0`) | 0,343 | 24,25 |
| `13345589401738212767` | Có (`1`) | 0,392 | Có (`1`) | 39,53 | Có (`1`) | Không (`0`) | 0,350 | 26,40 |
| `12954590751930595809` | Có (`1`) | 0,416 | Không (`0`) | 38,90 | Có (`1`) | Không (`0`) | 0,343 | 26,05 |

**Nhận xét:** Ở tốc độ bám đường `1,5 m/s`, cả `3/3` bãi đỗ đều đạt điều kiện thành công (`valid = True`, `reached = True`, `collision = False`, `n_ok = 3`), với độ dài đường `36,36–39,53 m` và thời gian hoàn thành `24,25–26,40 s`. Đúng như phép tính bán kính quay ($4,567\text{ m} > 3,0\text{ m}$), ở cả 3 seed xe đều có sai số bám đường lớn nhất `max_cte` rất ổn định quanh `0,343–0,350 m` khi vào cua gắt, nhưng nhờ làm phồng lưới vật cản (ưu tiên bán kính 2 ô, có phạt mềm giữ tâm hành lang khi gặp nút cổ chai) kết hợp kiểm tra biên ngang `margin = 0,3 m`, xe vẫn vào ô đỗ an toàn với 0 va chạm. Ở seed `2300869700446833823` (`max_curvature = 0,477 1/m`) và `12954590751930595809` (`0,416 1/m`), độ cong dây cung 1 m hơi vượt `0,40 1/m` do đoạn thẳng vào ô bị giới hạn chiều dài nên `fillet` tự thu nhỏ bán kính cung bo, nhưng xe vẫn bám được mà không chạm xe đỗ bên cạnh.

---

## 2. Trễ actuator (TN A)

Bảng kết quả từ `src/av/results/delay_sweep.csv` cho hai luật lái bắt buộc (`pure_pursuit` và `stanley`), dạng `trạng thái / CTE rms (m) / jerk_max_settled (m/s³)`, đường trống không có xe khác, `seed = 12687545332345470442` (seed tuning đầu tiên). Lưu ý: trễ actuator được tạo bởi hàng đợi FIFO `n = round(τ / 0,05)` bước trong `av_lab/delay.py` bọc ngoài AV-SIM.

| Luật | Tốc độ (m/s) | τ = 0,0 s | τ = 0,1 s | τ = 0,2 s | τ = 0,3 s |
|---|---:|---|---|---|---|
| pure pursuit | 15 | `ok` / 0,015 m / 0,94 m/s³ | `ok` / 0,015 m / 1,09 m/s³ | `ok` / 0,015 m / 1,30 m/s³ | `off_road` / 0,371 m / 161,4 m/s³ |
| pure pursuit | 23 | `ok` / 0,023 m / 1,14 m/s³ | `ok` / 0,023 m / 1,18 m/s³ | `ok` / 0,023 m / 1,26 m/s³ | `off_road` / 0,443 m / 302,7 m/s³ |
| pure pursuit | 30 | `ok` / 0,028 m / 7,53 m/s³ | `ok` / 0,027 m / 8,10 m/s³ | `ok` / 0,027 m / 8,58 m/s³ | `off_road` / 0,491 m / 412,1 m/s³ |
| Stanley | 15 | `ok` / 0,056 m / 0,94 m/s³ | `ok` / 0,056 m / 1,09 m/s³ | `ok` / 0,056 m / 6,40 m/s³ | `off_road` / 0,307 m / 167,4 m/s³ |
| Stanley | 23 | `ok` / 0,080 m / 1,21 m/s³ | `ok` / 0,080 m / 1,30 m/s³ | `off_road` / 0,387 m / 532,1 m/s³ | `off_road` / 0,321 m / 412,9 m/s³ |
| Stanley | 30 | `ok` / 0,094 m / 7,53 m/s³ | `ok` / 0,094 m / 8,10 m/s³ | `off_road` / 0,361 m / 507,8 m/s³ | `off_road` / 0,378 m / 667,7 m/s³ |

![Biểu đồ TN A: CTE rms và jerk_max_settled theo độ trễ actuator ở 15, 23, 30 m/s](../../src/av/figures/tn_a_delay_sweep.png)

- **Luật hỏng trước (so sánh giữa hai luật bắt buộc trên đường trống):** **Stanley** hỏng trước theo metric `completed` ở tốc độ `23 m/s` và `30 m/s` ngay từ mức trễ `τ = 0,2 s` (`completed = False`, lý do `off_road`, `progress_frac = 0,470` ở 23 m/s và `0,442` ở 30 m/s; `CTE rms = 0,387 m` và `0,361 m`; `jerk_max_settled = 532,1 m/s³` và `507,8 m/s³`). Ở cùng điều kiện đường trống, tốc độ `23 m/s` và `30 m/s`, trễ `τ = 0,2 s`, **pure pursuit** vẫn hoàn thành trọn tuyến (`completed = True`, `progress_frac = 1,0`) với `CTE rms = 0,023 m` (tại 23 m/s) và `0,027 m` (tại 30 m/s), `jerk_max_settled = 1,26 m/s³` (tại 23 m/s) và `8,58 m/s³` (tại 30 m/s). Ngay cả ở các điều kiện cả hai luật cùng hoàn thành (`τ = 0,0 s` và `0,1 s` tại 15 / 23 / 30 m/s), pure pursuit cũng có `CTE rms` thấp hơn Stanley trên đoạn đường trống này (`0,015 / 0,023 / 0,028 m` so với `0,056 / 0,080 / 0,094 m` ở `τ = 0,0 s`). Tới `τ = 0,3 s`, cả Stanley và pure pursuit đều hỏng (`off_road`) ở mọi tốc độ `15 / 23 / 30 m/s`. *(Ghi chú: nếu tính cả bonus MPC ở Mục 5, `mpc` không bù trễ hỏng ở `τ = 0,2 s` ngay cả ở tốc độ `15 m/s`, sớm hơn Stanley ở 15 m/s.)*
- **Cơ chế định lượng:**
  - Quãng đường xe đi được trong thời gian trễ $v \cdot \tau$:
    - Ở `15 m/s`: $15 \times 0,1 = 1,5\text{ m}$; $15 \times 0,2 = 3,0\text{ m}$; $15 \times 0,3 = 4,5\text{ m}$.
    - Ở `23 m/s`: $23 \times 0,1 = 2,3\text{ m}$; $23 \times 0,2 = 4,6\text{ m}$; $23 \times 0,3 = 6,9\text{ m}$.
    - Ở `30 m/s`: $30 \times 0,1 = 3,0\text{ m}$; $30 \times 0,2 = 6,0\text{ m}$; $30 \times 0,3 = 9,0\text{ m}$.
  - Khoảng nhìn trước của pure pursuit: $l_d = \max(4;\ 0,5 v)$ cho $l_d = 7,5\text{ m}$ (ở `15 m/s`), $11,5\text{ m}$ (ở `23 m/s`), và $15,0\text{ m}$ (ở `30 m/s`). Khoảng nhìn trước $l_d$ luôn lớn hơn quãng trễ $v\tau$ ở mọi mức $\tau \le 0,3\text{ s}$ (tỉ số $v\tau / l_d = \tau / 0,5$: bằng `0,4` tại `τ = 0,2 s` và `0,6` tại `τ = 0,3 s`).
  - Ngược lại, **Stanley** đo sai số ngang $e$ và sai số góc hướng $e_\psi$ ngay tại **trục trước** (cách tâm xe chỉ $L/2 = 1,4\text{ m}$, không có khoảng nhìn trước tỉ lệ theo tốc độ) với độ lợi góc hướng bằng `1`: $\delta = e_\psi + \arctan(-k e / (v + k_{\text{soft}}))$. Ở `23 m/s`, `τ = 0,2 s`, quãng trễ $v\tau = 4,6\text{ m}$ lớn gấp **3,29 lần** khoảng cách tâm–trục trước ($1,4\text{ m}$); ở `30 m/s`, `τ = 0,2 s`, $v\tau = 6,0\text{ m}$ lớn gấp **4,29 lần**.
  - Quan trọng hơn, xét vòng phản hồi góc hướng tuyến tính hóa của mô hình xe đạp $\dot{e}_\psi \approx -(v/L)\,\delta(t - \tau)$:
    - Với **Stanley** ($\delta \approx e_\psi$), độ lợi vòng hở là $K_\psi = v/L$, tích trễ pha $K_\psi \tau = (v/L)\tau$ mất ổn định (trễ pha vượt $90^\circ$ của khâu tích phân, tổng pha tới $-180^\circ$) khi $(v/L)\tau > \pi/2 \approx 1,57$. Tính cụ thể:
      - Ở `15 m/s`, `τ = 0,2 s`: $(15 / 2,8) \times 0,2 = 1,07 < 1,57$ → vẫn ổn định (`ok`, CTE rms `0,056 m`, nhưng giảm chấn đã yếu nên `jerk_max_settled` tăng từ `1,09` lên `6,40 m/s³`).
      - Ở `23 m/s`, `τ = 0,2 s`: $(23 / 2,8) \times 0,2 = 1,64 > 1,57$ → vượt ngưỡng ổn định pha, lệnh lái sửa sai của `0,2 s` trước đến ngược pha với hướng xe hiện tại, dao động khuếch đại đến `off_road` (`progress_frac = 0,470`, ngay trong khúc cua `s ≈ 470 m`).
      - Ở `30 m/s`, `τ = 0,2 s`: $(30 / 2,8) \times 0,2 = 2,14 > 1,57$ → mất ổn định mạnh hơn, `off_road` sớm hơn ở `progress_frac = 0,442`.
      - Ở `15 m/s`, `τ = 0,3 s`: $(15 / 2,8) \times 0,3 = 1,61 > 1,57$ → mất ổn định và `off_road` ở `progress_frac = 0,450`.
    - Với **pure pursuit** ($l_d = 0,5 v$), hệ số góc hướng hiệu dụng tỉ lệ $2L / l_d$, nên độ lợi vòng hướng $(v/L)(2L/l_d) = 2v / (0,5 v) = 4,0\text{ s}^{-1}$ **không tăng theo tốc độ $v$**. Tại `τ = 0,2 s`, $4,0 \times 0,2 = 0,80 < 1,57$ nên pure pursuit giữ ổn định ở cả 3 tốc độ (`15 / 23 / 30 m/s`). Tuy nhiên khi lên `τ = 0,3 s` (6 bước rời rạc 20 Hz), hiệu ứng trễ trên hệ bậc hai ghép `(e_y, e_psi)` cộng với bão hòa tốc độ đánh lái `1,2 rad/s` làm biên độ pha âm và pure pursuit cũng dao động lớn dần tới `off_road` ở cả 3 tốc độ (`progress_frac = 0,527 / 0,608 / 0,613`).
- **Độ êm (`jerk_max_settled` thay cho `jerk_max`):** Khi `τ > 0`, trong `n = round(τ / 0,05)` bước đầu tiên hàng đợi `DelayLine` đang rỗng nên chỉ phát lệnh mặc định `(0, 0)` (xe trôi thẳng ở 20 m/s), sau đó lệnh gia tốc đầu tiên từ PID tốc độ ập đến như một bước nhảy trong `dt = 0,05 s`. Trong `results.json`, chính bước nhảy khởi động này làm `jerk_max` cả lượt nhảy cố định lên **`60,0 m/s³`** (ở `15 m/s` và `30 m/s`, tương ứng $|\Delta a|/dt = 3,0 / 0,05$) và **`36,15 m/s³`** (ở `23 m/s`, tương ứng $1,8075 / 0,05$) cho **mọi** luật lái (`pure_pursuit`, `stanley`, `mpc`) ở `τ = 0,1–0,2 s`. Bỏ qua 1,0 s đầu tiên (`jerk_max_settled`) loại nhiễu khởi động hàng đợi để phản ánh đúng độ êm của luật lái trong vòng kín (ví dụ ở `23 m/s, τ = 0,1 s`: `jerk_max_settled` chỉ `1,18 m/s³` ở pure pursuit và `1,30 m/s³` ở Stanley).

---

## 3. Controller cao tốc (TN B)

Toàn bộ thí nghiệm B chạy đúng quy trình 1 lần duy nhất (`attempt = 1` cho cả `tune` và `eval`, không phải chạy lại, xác nhận trong `results/runs.csv` với `solution_sha = d52832a15362`): chọn tham số hoàn toàn trên 4 seed tuning ở `τ = 0,1 s`, sau đó đánh giá cố định cặp tham số đó trên 4 seed eval ở cả 4 mức trễ `0,0 / 0,1 / 0,2 / 0,3 s`.

- **Tham số chọn trên 4 seed tuning ở trễ `0,1 s` (`v_set = 23 m/s`, có xe khác):** **`k_lat = 2,5`**, **`k_soft = 1,0`**.
  - Lý do (từ `src/av/results/tune.csv`, 36 lượt chạy trên 4 seed tuning): cả `9/9` cặp `(k_lat, k_soft)` đều hoàn thành `4/4` với `0` va chạm ở `τ = 0,1 s`, nên tiêu chí xếp hạng tiếp theo là `CTE rms` trung vị nhỏ nhất. Cụ thể, `CTE rms` trung vị giảm dần khi tăng `k_lat` và giảm `k_soft`:
    - Nhóm `k_lat = 0,8`: `0,2594 m` (`k_soft = 1,0`), `0,2613 m` (`k_soft = 2,0`), `0,2654 m` (`k_soft = 4,0`), `jerk_max_settled` trung vị `6,65–6,66 m/s³`.
    - Nhóm `k_lat = 1,5`: `0,2461 m` (`k_soft = 1,0`), `0,2468 m` (`k_soft = 2,0`), `0,2481 m` (`k_soft = 4,0`), `jerk_max_settled` trung vị `6,71–6,73 m/s³`.
    - Nhóm `k_lat = 2,5`: **`0,2425 m`** (`k_soft = 1,0`, nhỏ nhất trên lưới), `0,2428 m` (`k_soft = 2,0`), `0,2432 m` (`k_soft = 4,0`), `jerk_max_settled` trung vị `6,80–6,84 m/s³`.
- **Kết quả trên 4 seed eval ở trễ `0,0 s`** (`v_set = 23 m/s`, có xe khác, `k_lat = 2,5, k_soft = 1,0`, trích từ `eval.quality.medians` trong `results.json`):

| Metric | Đo được (trung vị 4 seed eval, τ = 0,0 s) | Ngưỡng rubric | Đạt |
|---|---:|---:|---|
| Hoàn thành (`n_completed`) | 4/4 | 4/4 | Đạt (`True`) |
| CTE rms (m) | 0,243 *(gốc 0,242769)* | ≤ 0,30 | Đạt (`True`) |
| `jerk_max_settled` (m/s³) | 6,233 *(gốc 6,233355)* | ≤ 8,0 | Đạt (`True`) |
| Gia tốc ngang lớn nhất `lat_acc_max` (m/s²) | 1,143 *(gốc 1,142677)* | ≤ 3,0 | Đạt (`True`) |
| Thời gian hoàn thành `time_to_complete` (s) | 51,875 | — | — |
| Khoảng cách nhỏ nhất `min_gap` (m) | 1,500 *(tốc độ TB 19,342 m/s)* | — | — |

- **Hiệu năng của `Controller` (`k_lat = 2,5, k_soft = 1,0`, `v_set = 23 m/s`, có xe khác, không filter) trên 4 seed eval ở mọi mức trễ** (trung vị 4 seed từ `src/av/results/eval.csv`):

| Độ trễ τ (s) | Hoàn thành | `progress_frac` trung vị | Lý do kết thúc | CTE rms trung vị (m) | `jerk_max_settled` trung vị (m/s³) | `lat_acc_max` trung vị (m/s²) |
|---:|---:|---:|---|---:|---:|---:|
| 0,0 | 4/4 | 1,000 | `goal` (4/4) | 0,243 | 6,233 | 1,143 |
| 0,1 | 4/4 | 1,000 | `goal` (4/4) | 0,242 | 6,821 | 1,184 |
| 0,2 | 0/4 | 0,215 | `off_road` (4/4) | 0,629 | 223,297 | 54,864 |
| 0,3 | 0/4 | 0,195 | `off_road` (4/4) | 0,612 | 211,708 | 55,576 |

- **Giải thích cơ chế ở trễ `0,1 / 0,2 / 0,3 s`:**
  - Ở `τ = 0,1 s`, `Controller` (`k_lat = 2,5, k_soft = 1,0`, `v_set = 23 m/s`) vẫn hoàn thành `4/4` seed eval với `CTE rms` trung vị `0,242 m` gần như không đổi so với `0,243 m` ở `τ = 0,0 s`, chỉ có `jerk_max_settled` tăng nhẹ từ `6,233` lên `6,821 m/s³` và `lat_acc_max` từ `1,143` lên `1,184 m/s²`. Lý do: tại tốc độ lúc đổi làn và chạy đều (`v ≈ 19–23 m/s`), tích trễ pha vòng hướng $(v/L)\tau \approx 0,68\text{–}0,82 < \pi/2 \approx 1,57$ vẫn giữ đủ biên độ pha.
  - Ở `τ = 0,2 s` và `0,3 s`, `Controller` sụp đổ hoàn toàn (`0/4` hoàn thành, `4/4` bị `off_road` rất sớm ở `progress_frac` trung vị `0,215` tại `τ = 0,2 s` và `0,195` tại `τ = 0,3 s`, tức khoảng `s ≈ 195–215 m` — đúng giai đoạn xe đang/vừa thực hiện đổi làn bậc 5 sang làn phải để tránh xe `id 1` cắt làn). Cơ chế giống hệt Mục 2 nhưng còn **nghiêm trọng hơn** vì hai nguyên nhân cộng hưởng:
    1. **Bất ổn pha vòng hướng của Stanley:** tại `v ≈ 19–22 m/s`, quãng trễ là $v\tau \approx 3,8\text{–}4,4\text{ m}$ (ở `0,2 s`) và $5,7\text{–}6,6\text{ m}$ (ở `0,3 s`) $\gg L/2 = 1,4\text{ m}$, đẩy $(v/L)\tau$ sát và vượt ngưỡng $\pi/2 \approx 1,57$ (`1,43–2,36`).
    2. **Quá khớp độ lợi ngang trên trễ `0,1 s`:** `tune` ở `τ = 0,1 s` đã chọn `k_lat = 2,5, k_soft = 1,0` (độ lợi ngang lớn hơn gấp đôi mặc định `k = 1,2` của `LaneKeeper`). Khi quỹ đạo đổi làn bậc 5 tạo sai số ngang $e$ và sai số hướng $e_\psi$ ban đầu khác 0, độ lợi cao `k_lat = 2,5` đánh lái phản ứng rất mạnh nhưng bị chậm `0,2–0,3 s`, làm dao động ngang khuếch đại bùng nổ (`lat_acc_max` vọt lên `54,86` và `55,58 m/s²`, `jerk_max_settled` lên `223,3` và `211,7 m/s³`) trước khi xe kịp đi qua khúc cua `s = 320 m`. Điều này chứng minh việc chọn tham số tối ưu ở một mức trễ (`0,1 s`) không đảm bảo tính bền vững khi trễ thực tế tăng lên `0,2–0,3 s`.

---

## 4. Giới hạn

1. **Chỉ là mô phỏng động học 2D đơn giản, không suy ra cho xe thật:** AV-SIM dùng mô hình xe đạp động học không trượt lốp (`step_bicycle`, 20 Hz), bỏ qua động lực học ngang/dọc của lốp (góc trượt bánh, ma sát mặt đường, giới hạn vòng tròn bám), hệ thống treo, độ trễ động cơ bậc nhất/bậc hai và nhiễu định vị bản thân (ego state trong `obs["ego"]` là chính xác tuyệt đối). Do đó các ngưỡng ổn định (`τ = 0,2 s`, `CTE rms = 0,243 m`, `lat_acc_max = 1,143 m/s²`) chỉ có ý nghĩa trong mô phỏng này, không áp dụng trực tiếp cho xe tự hành ngoài thực tế.
2. **Phạm vi kịch bản và số lượng seed hạn chế:** TN A chỉ quét trên **một tuyến đường trống duy nhất** (`seed = 12687545332345470442`, đường cao tốc 3 làn chỉ có một khúc cua trái mượt với $\kappa_{\max} \approx 0,00316\text{ m}^{-1}$), không có cua liên hoàn chữ S, không có nhiễu cảm biến hay nhiễu gió ngang. Tương tự, TN B chỉ đánh giá trên 4 seed tuning và 4 seed eval của cùng một kịch bản giao thông theo kịch bản cố định (xe khác không phản ứng lại xe ego), và TN C chỉ kiểm trên 3 bãi đỗ với tốc độ cố định `1,5 m/s`.
3. **Giả thiết trễ actuator thuần túy, hằng số và biết chính xác:** Trong `av_lab/delay.py`, độ trễ được mô hình hóa là hàng đợi FIFO rời rạc không đổi theo thời gian, và ở bonus `mpc + bù trễ`, bộ điều khiển được biết chính xác `comp_delay = τ`. Trên hệ thống thật, tổng độ trễ gồm cả trễ cảm biến, trễ tính toán nhận thức–lập kế hoạch và động lực học cơ cấu chấp hành biến thiên theo tải/tốc độ; nếu ước lượng sai `comp_delay`, lợi thế bù trễ của MPC cũng sẽ suy giảm.

**Thảo luận diffusion planner (từ `docs/READING.md`, mục 1):**
- **(1) Ảnh hưởng đến kết quả TN A:** Quỹ đạo do diffusion planner sinh ra (như Diffuser hay Diffusion-ES) vẫn phải đi qua một controller vòng kín để bám và tác động lên cơ cấu lái có trễ actuator; do đó hiện tượng mất ổn định pha ở trễ `0,2–0,3 s` của Stanley, pure pursuit hay MPC không bù trễ trong TN A **sẽ không thay đổi** nếu chỉ thay planner bằng diffusion mà giữ nguyên controller bám đường cấp dưới. Kết quả chỉ có thể cải thiện nếu bản thân mô hình diffusion được huấn luyện có nhận thức về trễ hệ thống (sinh chuỗi hành động bù pha theo lịch sử lệnh đã gửi) hoặc đi kèm bộ điều khiển bám có dự báo/bù trễ như `mpc + bù trễ`.
- **(2) Kiểm tra quỹ đạo sinh bởi diffusion trước khi gửi cho xe:** Khác với planner viết tay có bảo chứng hình học trực tiếp, quỹ đạo lấy mẫu từ mô hình học máy có thể sinh mẫu lỗi hoặc không khả thi về mặt động học; vì vậy trước khi cấp lệnh cho xe bắt buộc phải qua một tầng kiểm định xác định (deterministic feasibility & safety checker) kiểm tra: (i) giới hạn độ cong $\kappa \le \kappa_{\max}$ và tốc độ quay lái phù hợp với bán kính quay tối thiểu của xe, (ii) giới hạn gia tốc ngang/dọc và độ giật, (iii) kiểm tra va chạm với bản đồ chiếm chỗ và vùng dự đoán xe khác, kèm bộ lọc an toàn (như CBF-QP) hoặc quỹ đạo dự phòng dừng khẩn cấp khi mẫu diffusion vi phạm ràng buộc.

---

## 5. Bonus

*(Lưu ý: phần bonus `tier` không chạy vì yêu cầu mã `--eval-code` chính thức do Key Coach phát trong lớp; báo cáo này hoàn thành 3 phần bonus: **MPC (`+3`)**, **Safety filter (`+3`)**, và **Trình bày biểu đồ (`+2`)**.)*

### 5.1. Bonus MPC (`mpc_step`, `sweep-delay --mpc`)

Bảng so sánh `mpc` (không bù trễ) và `mpc + bù trễ` (`comp_delay = τ`) với `pure_pursuit` và `stanley` trên đường trống (`seed = 12687545332345470442`, nguồn `src/av/results/delay_sweep.csv`), định dạng `trạng thái / CTE rms (m) / jerk_max_settled (m/s³)`:

| Luật | Tốc độ (m/s) | τ = 0,0 s | τ = 0,1 s | τ = 0,2 s | τ = 0,3 s |
|---|---:|---|---|---|---|
| `pure_pursuit` | 15 | `ok` / 0,015 / 0,94 | `ok` / 0,015 / 1,09 | `ok` / 0,015 / 1,30 | `off_road` / 0,371 / 161,4 |
| `stanley` | 15 | `ok` / 0,056 / 0,94 | `ok` / 0,056 / 1,09 | `ok` / 0,056 / 6,40 | `off_road` / 0,307 / 167,4 |
| `mpc` (không bù trễ) | 15 | `ok` / 0,013 / 4,25 | `ok` / 0,013 / 3,87 | `off_road` / 0,310 / 100,1 | `off_road` / 0,321 / 98,6 |
| `mpc + bù trễ` | 15 | — *(như τ=0)* | `ok` / 0,016 / 4,81 | `ok` / 0,018 / 5,90 | `ok` / 0,021 / 6,40 |
| `pure_pursuit` | 23 | `ok` / 0,023 / 1,14 | `ok` / 0,023 / 1,18 | `ok` / 0,023 / 1,26 | `off_road` / 0,443 / 302,7 |
| `stanley` | 23 | `ok` / 0,080 / 1,21 | `ok` / 0,080 / 1,30 | `off_road` / 0,387 / 532,1 | `off_road` / 0,321 / 412,9 |
| `mpc` (không bù trễ) | 23 | `ok` / 0,015 / 7,89 | `ok` / 0,016 / 7,20 | `off_road` / 0,335 / 248,0 | `off_road` / 0,362 / 233,9 |
| `mpc + bù trễ` | 23 | — *(như τ=0)* | `ok` / 0,019 / 9,44 | `ok` / 0,024 / 10,68 | `ok` / 0,028 / 12,03 |
| `pure_pursuit` | 30 | `ok` / 0,028 / 7,53 | `ok` / 0,027 / 8,10 | `ok` / 0,027 / 8,58 | `off_road` / 0,491 / 412,1 |
| `stanley` | 30 | `ok` / 0,094 / 7,53 | `ok` / 0,094 / 8,10 | `off_road` / 0,361 / 507,8 | `off_road` / 0,378 / 667,7 |
| `mpc` (không bù trễ) | 30 | `ok` / 0,016 / 7,53 | `ok` / 0,017 / 8,10 | `off_road` / 0,353 / 291,3 | `off_road` / 0,374 / 312,9 |
| `mpc + bù trễ` | 30 | — *(như τ=0)* | `ok` / 0,021 / 8,33 | `ok` / 0,026 / 9,85 | `ok` / 0,032 / 10,84 |

- **Phân tích có metric và điều kiện:**
  - Ở `τ = 0,0 s` và `0,1 s` trên đường trống (cả 3 tốc độ `15 / 23 / 30 m/s`), `mpc` (không bù trễ) đạt `CTE rms` thấp nhất trong tất cả các luật (`0,013 / 0,015 / 0,016 m` ở `τ = 0,0 s`, so với `0,015 / 0,023 / 0,028 m` của pure pursuit và `0,056 / 0,080 / 0,094 m` của Stanley), nhưng có `jerk_max_settled` cao hơn pure pursuit và Stanley ở `15 m/s` (`4,25` so với `0,94 m/s³`) và `23 m/s` (`7,89` so với `1,14–1,21 m/s³`) do MPC giải bài toán tối ưu trên lưới bước rời rạc `dt_mpc = 0,1 s` với trọng số bám làn `q_y = 2,0`.
  - Khi tăng trễ lên `τ = 0,2 s` mà **không bù trễ**, `mpc` hỏng (`off_road`) ở **cả 3 tốc độ `15 / 23 / 30 m/s`** (thậm chí sớm hơn cả Stanley ở `15 m/s, τ = 0,2 s` nơi Stanley vẫn `ok` với `CTE rms = 0,056 m`), vì mô hình dự báo bên trong MPC giả định lệnh tác dụng tức thời nên phản hồi mạnh vào sai số quá khứ.
  - Khi bật **bù trễ (`comp_delay = τ`)** — tức cuộn trước `(e_y, e_psi)` qua đúng các lệnh lái đã gửi nằm trong hàng đợi trễ — `mpc + bù trễ` là **luật duy nhất hoàn thành `100%` (`9/9`)** trên mọi tốc độ (`15 / 23 / 30 m/s`) và mọi mức trễ đến `τ = 0,3 s`. Đặc biệt ở điều kiện khắc nghiệt nhất (`30 m/s, τ = 0,3 s`, nơi `pure_pursuit`, `stanley` và `mpc` không bù trễ đều `off_road` với `CTE rms = 0,374–0,491 m` và `jerk_max_settled = 312,9–667,7 m/s³`), `mpc + bù trễ` vẫn hoàn thành trọn tuyến (`progress_frac = 1,0`) với `CTE rms = 0,032 m` và `jerk_max_settled = 10,84 m/s³`.

### 5.2. Bonus Safety filter (`safety_filter`, `eval --safety`)

So sánh `Controller` (`k_lat = 2,5, k_soft = 1,0`, `v_set = 23 m/s`, có xe khác) có và không có `safety_filter` trên 4 seed eval (trung vị 4 seed từ `src/av/results/eval.csv`):

| Độ trễ τ (s) | Cấu hình | Hoàn thành | CTE rms trung vị (m) | `jerk_max_settled` trung vị (m/s³) | `lat_acc_max` trung vị (m/s²) | `min_gap` trung vị (m) | Bước kẹp lái trung vị (`filter_lat_steps`) | Tổng bước phanh (`filter_brake_steps`) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0,0 | Không filter | 4/4 | 0,243 | 6,233 | 1,143 | 1,500 | — | — |
| 0,0 | `+ safety_filter` | 4/4 | 0,243 | 6,233 | 1,143 | 1,500 | 0 | 0 |
| 0,1 | Không filter | 4/4 | 0,242 | 6,821 | 1,184 | 1,500 | — | — |
| 0,1 | `+ safety_filter` | 4/4 | 0,242 | 6,821 | 1,184 | 1,500 | 0 | 0 |
| 0,2 | Không filter | 0/4 | 0,629 | 223,297 | 54,864 | 1,833 | — | — |
| 0,2 | `+ safety_filter` | **4/4** | **0,258** | **40,280** | **3,175** | 1,352 | 582,5 | 0 |
| 0,3 | Không filter | 0/4 | 0,612 | 211,708 | 55,576 | 1,815 | — | — |
| 0,3 | `+ safety_filter` | **4/4** | **0,391** | **85,376** | **3,258** | 1,011 | 752,0 | 2 |

![Biểu đồ TN B: So sánh Controller có và không có safety_filter trên 4 seed eval](../../src/av/figures/tn_b_controller_safety.png)

- **An toàn đổi lấy gì (kèm cơ chế và số đo):**
  - Ở `τ = 0,0 s` và `0,1 s` (`v_set = 23 m/s`, 4 seed eval), `safety_filter` hoàn toàn trong suốt (`0` bước kẹp lái, `0` bước phanh) nên không làm thay đổi bất kỳ chỉ số nào (`CTE rms = 0,243 / 0,242 m`, `jerk_max_settled = 6,233 / 6,821 m/s³`).
  - Ở `τ = 0,2 s` và `0,3 s` (`v_set = 23 m/s`, 4 seed eval), `safety_filter` **cứu toàn bộ lượt chạy từ `0/4` (`off_road`) lên `4/4` hoàn thành, `0` va chạm**. Cơ chế: khi dao động bất ổn của Stanley phát ra góc lái lớn, tầng kẹp ngang $|\delta| \le \arctan(a_{\text{lat,max}} L / v^2)$ (tại `23 m/s`, $|\delta| \le 0,0159\text{ rad}$) can thiệp mạnh (`570–590` bước ở `τ = 0,2 s`; `748–756` bước ở `τ = 0,3 s`), biến dao động phân kỳ thành **dao động chu kỳ giới hạn** (limit cycle) giữ được xe trên mặt đường suốt `1000 m`.
  - **Sự đánh đổi:** Để đổi lấy việc hoàn thành `4/4` không rời khỏi đường ở `τ = 0,2–0,3 s`, xe phải chấp nhận: (i) **độ êm suy giảm nặng** — `jerk_max_settled` trung vị là `40,280 m/s³` ở `τ = 0,2 s` và `85,376 m/s³` (đỉnh `132,8 m/s³` ở seed `6423346855467380923`) ở `τ = 0,3 s`, cao gấp `6,5–13,7` lần so với mức `6,233 m/s³` ở `τ = 0,0 s`, do lệnh lái liên tục đập qua lại giữa hai biên kẹp `±δ_lim`; (ii) **sai số bám đường tăng lên** (`CTE rms` trung vị `0,258 m` ở `0,2 s` và `0,391 m` ở `0,3 s`, vượt ngưỡng `0,30 m`) và biên khoảng cách an toàn thu hẹp (`min_gap` trung vị giảm từ `1,500 m` ở `0,0 s` xuống `1,352 m` ở `0,2 s` và `1,011 m` ở `0,3 s`); (iii) đồng thời vì filter không biết độ trễ actuator `0,2–0,3 s`, gia tốc ngang thực đo `lat_acc_max` trung vị (`3,175 m/s²` ở `0,2 s` và `3,258 m/s²` ở `0,3 s`) vẫn hơi vượt ngưỡng thiết kế `3,0 m/s²` — minh họa trực tiếp nhận xét ở `docs/READING.md` mục 2 rằng một safety filter / CBF thiết kế cho hệ không trễ không còn đảm bảo tuyệt đối biên an toàn khi có trễ actuator lớn.

### 5.3. Bonus Trình bày (Biểu đồ)

Hai biểu đồ (`src/av/figures/tn_a_delay_sweep.png`, `241,7 KB` và `src/av/figures/tn_b_controller_safety.png`, `137,1 KB`, đều `< 500 KB`) được sinh tự động từ `src/av/results/delay_sweep.csv` và `src/av/results/eval.csv` bằng script `src/av/figures/plot.py`, đầy đủ nhãn trục, đơn vị và chú thích trạng thái hoàn thành / hỏng, đã chèn ở Mục 2 và Mục 5.2.

---

## Ghi nhận hỗ trợ

- **Công cụ AI:** Dùng trợ lý AI (Antigravity / Gemini) hỗ trợ rà soát công thức động học xe đạp, giải hệ phương trình đa thức bậc 5, tối ưu hàm mục tiêu MPC bằng gradient chiếu, gỡ lỗi hình học cho bước làm mượt góc trong `plan_parking` (phân biệt `inflate` hình đĩa và lưới 3×3 của `point_free`), sinh script vẽ biểu đồ `src/av/figures/plot.py` và rà soát tính nhất quán số liệu báo cáo theo `verify.py`.
- **Tài liệu tham khảo:** Các bài đọc trong `docs/READING.md` (Coulter 1992, Thrun và cộng sự 2006, Werling và cộng sự 2010, Ames và cộng sự 2017/2019, Janner 2022 / Chi 2023 / Yang 2024 / Zheng 2025) và mã nguồn mô phỏng `src/av/avsim/` (AI20K-AV-SIM của anh Nguyễn Mậu Dũng, giấy phép MIT).
- **Xác nhận:** Toàn bộ mã trong `src/av/av_lab/solution.py`, quy trình ghi dự đoán trước thí nghiệm và mọi số đo trong báo cáo đều đã được kiểm chứng trực tiếp bằng `pytest` và `verify.py --rerun`, sẵn sàng giải thích từng dòng code khi bảo vệ miệng.
