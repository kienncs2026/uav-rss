# Paper 9 — UAV-RSS V18: phân rã chứng minh và kiểm chứng Lean 4
Ngày: 19/12/2026. Nguồn: manuscript_v18.pdf và UAV-RSS-V18-overleaf_paper9.zip
(các tệp polygon.tex, radii.tex, ident.tex, model.tex, support.tex).

## 1. Phạm vi

Bài toán: lựa chọn hình học waypoint cho định vị máy phát mặt đất bằng RSS
khi công suất phát chưa biết và shadowing tương quan không gian. Mục tiêu là
kiểm tra các hệ thức toán học và các chứng chỉ số học khoảng phục vụ so sánh
SPEB cục bộ giữa một và hai vòng tròn. Không đồng nhất SPEB với RMSE hậu nghiệm.

Gói này chứa mã Lean 4.19.0 và mathlib v4.19.0. UavRss.lean là các định lý
trên số thực, kiểm tra bởi kernel; Certificate.lean là chương trình số hữu tỉ
Lean độc lập (Std.Internal.Rat), sử dụng native_decide. Không có sorry hoặc tiên
đề do tác giả gói thêm. Các phép chứng minh số học khoảng được thực thi bằng
Lean, nhưng các định lý bảo đảm công thức tổng vô hạn, phần dư Taylor, căn
bậc hai và tích phân đúng với mô hình thực chưa được hình thức hóa trong Lean.
Do đó không được diễn giải như formal verification end-to-end của V18.

## 2. Ma trận đối sánh bài báo → bài toán Lean

| ID V18 | Bài toán con | Định lý / tệp | Trạng thái và điều kiện chưa chứng minh |
|---|---|---|---|
| Model, EFIM | Loại thành phần chung | common_mode_projection_entry | Đã kiểm tra đồng nhất thức phần tử. Cần hình thức hóa Sherman–Morrison, R SPD, FIM từ likelihood Gaussian. |
| Prop.1 | Dấu đạo hàm tam giác/vuông | triangle_lower_slope, triangle_upper_slope | Đã kiểm tra dấu trên miền 3t²≤1 hoặc t²≥1 khi 0<e<1. Cần chứng minh công thức đạo hàm, e bị chặn, tồn tại/nghiệm duy nhất. |
| Prop.2 | Dấu đạo hàm tại H | ordered_rate_slope | Bổ đề thứ tự tốc độ suy giảm. Cần chứng minh tổng sin, nhóm mũ không rỗng, giới hạn U/V→0, tồn tại và duy nhất điểm cắt. |
| Thm.1 | Bán kính cực tiểu duy nhất | sensitivity_max, sensitivity_eq_iff, geometric_factor_identity, unique_from_strict_midpoint | Đã kiểm tra hình học và hệ quả duy nhất từ strict midpoint. Chưa chứng minh phổ Matérn, đổi biến tích phân, log-convexity, strict convexity và tồn tại. |
| Thm.2 | Rút gọn bài toán theo bán kính và KKT | radial_kkt_two_sufficient, radial_kkt_finite_sufficient | Đã chứng minh đủ KKT cho mọi số hữu hạn bán kính, với giả thiết PSD tường minh. Chưa chứng minh chiều cần KKT, phép chiếu harmonic, cận nhiễu Cauchy–Schwarz và hội tụ Riemann. |
| Thm.3 | Ngưỡng độ trơn ν=1/2 | split_gain_dominance | Đã kiểm tra hệ quả đại số của số hạng cải thiện trội hơn sai số O(h²). Chưa chứng minh tích phân hỗn hợp Gamma, khai triển D_h, đạo hàm dưới dấu tích phân hoặc tồn tại η đủ lớn. |
| Prop.3 | Hỗn hợp mũ | split_gain_dominance | Cùng bổ đề, chỉ có điều kiện; chưa chứng minh tính tuyến tính tích phân và hệ số tiệm cận từng thành phần. |
| Prop.4 | 24 waypoint vs bất kỳ 1 vòng ≤28 packet | Certificate.certificate_P4, gain_threshold, estimator_normalization | Tái lập phép tính hữu tỉ tại tiếp tuyến và estimator. Cần nối các enclosure với hàm exp/tích phân thực; cận toàn lớp phụ thuộc Thm.2 và convexity. |
| Prop.5 | Miền κ∈[0.4,0.8], ρ∈(0,0.5] | Certificate.box_160_endpoints, affine_endpoints | Kiểm tra 160 đầu mút bằng hữu tỉ, bổ đề nội suy. Cần chứng minh tỷ số phổ và tiếp tuyến toàn miền. Không mở rộng sang Table I ngoài box này. |
| Prop.6 | Ngưỡng số packet p_min | increment_iff, positive_D_necessary, strict_floor_cutoff, cutoff_existence | Đã chứng minh iff tồn tại p nguyên khi Δ≥0, ρ>0,n>0; cần nối với Schur inverse và hình học đường bay/p_max, trường hợp Δ<0 trực tiếp từ mẫu số dương. |
| Prop.7 | Mơ hồ một vòng và lower bound Bayes | inversion_scaled, two_point_variance | Đã chứng minh đẳng thức khoảng cách và bất đẳng thức phương sai hai điểm (từng tọa độ). Chưa hình thức hóa Jacobian, involution, đổi biến, phân phối contrast và tích phân prior. |
| Thm.4 | Năm waypoint trên vòng và một ngoài | proportional_locus, circle_off_locus, contact_endpoint_signs, contact_at_most_one_interior_root, four_contact_identity, counterexample_endpoints | Chứng minh phần loại locus với 3 điểm không thẳng hàng + điểm ngoài, tính duy nhất nghiệm nội của đa thức trong chứng minh đếm tiếp xúc và phản ví dụ bốn điểm. Chưa chứng minh toàn bộ đếm tiếp xúc qua Rolle, biến đổi log và rank bốn. |
| Prop.8 | Cực suy biến khi t→0 | inverse_trace_schur | Đã kiểm tra cấu trúc nghịch đảo 2×2; cần chứng minh d_P>0, Taylor log, phép chiếu liên tục và giới hạn t·root SPEB. |

Lưu ý: một mệnh đề Lean được kiểm chứng không có nghĩa toàn bộ định lý
mang số tương ứng trong V18 đã được chứng minh hình thức.

## 3. Chứng chỉ số tái lập độc lập

Không sử dụng file exact.py, alternate.py, geometry.py, tangents.csv hoặc box.csv
vì không có trong ZIP Overleaf. Certificate.lean triển khai lại phương pháp
S-I: số hữu tỉ, khoảng π bằng Machin + arctan, recurrence I_j, Taylor 66
cho c và c', Taylor 82 cho exp(-x) với sai số x^83/83! khi x≥0,
căn bậc hai bằng chia đôi 60 bước. Mỗi lần gọi sqrtPoint sử dụng [0,10],
đủ cho cos 12/10 và mọi bình phương khoảng cách dùng ở đây (≤16).
Khoảng có thể bảo thủ hơn nguồn. Không dùng số thực dấu phẩy động trong
phép kiểm tra Lean. Các điểm tiếp tuyến 160 đầu mút được tìm bằng tối ưu
float rồi lượng tử hóa 1e-6, nhưng **không giả định đó là nghiệm tối ưu**;
Lean kiểm tra trực tiếp các cận hữu tỉ tại các điểm đã chọn.

| Đại lượng | Khoảng làm tròn từ floor(scale=10^8) | Kiểm tra |
|---|---|---|
| L, single-circle tangent | [0.52103573,0.52103574) | > 0.5210357 |
| U, dual 12+12 | [0.45118078,0.45118079) | < 0.4511808; giảm >13.4% |
| U10, dual 10+10 | [0.49083941,0.49083942) | <0.49084; giảm >5.79% |
| Lfree (ρ=0 chỉ ở single-circle) | [0.44920274,0.44920275) | >0.44920 |
| Ufree (ρ=1/4 cho dual) | [0.41128866,0.41128867) | <0.41129; giảm >8.4% |

P5: 80 cell × 2 đầu mút ρ; cùng estimator weights (9/8,35/32),
q=(81+i)/(80+i), kappa=(80+i)/200. Kiểm tra L>0 và
q³U<0.87L ở ρ=0 và q³U<0.9332L tại ρ=1/2.
Kết hợp nội suy affine (không nội suy tỷ số của các cực trị) cho cận
giảm >6.68% trong box, với điều kiện các cận giải tích của V18 là đúng.

## 4. Cách chạy lại

Cài Lean bằng elan, VS Code Lean 4 extension nếu cần; pin phiên bản bằng
lean-toolchain. Sau khi giải nén, mở terminal ở folder này.

Linux/macOS/WSL:
    bash verify.sh

Windows PowerShell: chạy lần lượt
    lean --version
    lake update
    lake exe cache get
    lake env lean UavRss.lean
    lean Certificate.lean

Chỉ chạy chứng chỉ số (không cần mathlib, chỉ cần Lean 4.19.0):
    lean Certificate.lean

Lần đầu cần kết nối để lấy Lean/mathlib. Nếu môi trường đã có mathlib4
v4.19.0, có thể chạy trực tiếp lake env lean với đường dẫn UavRss.lean
từ thư mục mathlib. Log thực thi trong gói được ghi bằng cách đó.

Điều kiện PASS: exit code 0, không có error hoặc sorryAx. Các định lý đại số
dùng các tiên đề chuẩn propext, Classical.choice, Quot.sound. Các chứng chỉ
tính toán dùng native_decide và Lean.ofReduceBool (tin cậy phép biên dịch/
thực thi của Lean), vì vậy không gọi là chứng chỉ chỉ-kernel. Log in toàn bộ
phụ thuộc tiên đề cho từng định lý.

## 5. Thứ tự hoàn thiện chứng minh hình thức

A. Chốt lõi đại số: bổ sung chiều cần KKT (directional derivatives), rank-one
Sherman–Morrison và đồng nhất thức EFIM theo ma trận.
B. Ưu tiên chứng chỉ P4–P5: hình thức hóa Taylor/recurrence I_j, interval
soundness, hàm exp/π/căn bậc hai trên ℝ; nối certificate đến SPEB.
C. Thm.4: đếm nghiệm trên đường tròn với Rolle tuần hoàn, rồi injectivity/rank.
D. Thm.1: tích phân phổ dương và convexity theo p.
E. Thm.3/Prop.3: hội tụ và ước lượng phần dư tiệm cận, sau đó Prop.8.
F. Prop.7: Jacobian và Bayes risk. Năng lượng và dữ liệu RMSE/flight là
kiểm chứng mô hình/thực nghiệm độc lập, không phải định lý Lean.
