# CLAUDE.md — Nguyên tắc & Đặc tả kỹ thuật bắt buộc
## Dự án: Phân đoạn Polyp tự động (DINOv2 + SAM 2) trên bộ PraNet

> Tài liệu này là **nguồn sự thật duy nhất (single source of truth)** cho kiến trúc, dữ liệu và quy trình làm việc của dự án. Mọi thay đổi với các mục được đánh dấu "KHÔNG được tự ý thay đổi" phải được người dùng xác nhận trước.

---

## 1. Tổng quan đề tài & Mục tiêu

- **Tên đề tài:** Phát hiện, định vị và phân đoạn tự động polyp trong ảnh nội soi đại trực tràng, kết hợp DINOv2 (trích đặc trưng ngữ nghĩa, đóng băng) và SAM 2 (tinh chỉnh đường viền, fine-tune nhẹ).
- **Bài toán:** Segmentation nhị phân (polyp / nền) trên ảnh nội soi RGB, huấn luyện trên chuẩn dữ liệu PraNet.
- **Tiêu chí đánh giá:** mDice (mean Dice coefficient) và mIoU (mean Intersection-over-Union), đo trên **5 tập test** độc lập:
  - CVC-300 (60 ảnh)
  - CVC-ClinicDB (62 ảnh)
  - CVC-ColonDB (380 ảnh)
  - ETIS-LaribPolypDB (196 ảnh)
  - Kvasir (100 ảnh)
- **Dữ liệu train:** `TrainDataset/TrainDataset` — 1.450 ảnh + 1.450 mask (900 từ Kvasir, 550 từ ClinicDB).
- **Lưu ý cấu trúc thư mục đã xác nhận:** ảnh train nằm trong thư mục tên **`image`** (số ít), **không phải** `images` — khác với một số repo mẫu PraNet khác. Luôn kiểm tra tên thư mục thật trước khi viết code đọc dữ liệu.

---

## 2. Bất biến kiến trúc (Architecture Invariants — KHÔNG được tự ý thay đổi)

### 2.1 Luồng 2 nhánh song song

Một ảnh nội soi RGB gốc được nhân bản và resize khác nhau cho từng nhánh:

- **Nhánh 1 — Định vị ngữ nghĩa (tạo gợi ý tự động):**
  - Input: RGB `518×518` (bội số của patch size 14 của DINOv2 → lưới đặc trưng thô `37×37`).
  - **DINOv2 — checkpoint `dinov2_vitb14` (Frozen hoàn toàn):** trích đặc trưng ngữ nghĩa giàu thông tin (phân biệt mô bệnh lý polyp / niêm mạc lành / ánh đèn lóa). Đóng băng để giữ tri thức thị giác đã học sẵn và tránh overfitting trên tập train nhỏ (~1.450 ảnh).
  - **Custom Adapter (MLP + Conv — phần chính được train):** nhận đặc trưng DINOv2, dùng MLP lọc kênh liên quan đến polyp, Conv làm mượt không gian/loại nhiễu. **Phải có bước nội suy/upsample từ lưới đặc trưng thô `37×37` lên Logit Map `256×256`** — đây không phải là kích thước đầu ra tự nhiên của DINOv2, cần ghi rõ trong code và báo cáo để tránh nhầm lẫn khi implement.
  - Đầu ra: **Logit Map 1 kênh, `256×256`**.
  - **Giám sát trung gian — Loss 1 (Dice + BCE):** so sánh trực tiếp Logit Map với GT Mask, vì bước tạo Box phía sau không khả vi (non-differentiable) nên Adapter cần tín hiệu gradient trực tiếp này.

- **Nhánh 2 — Tinh chỉnh đường viền (SAM 2):**
  - Input: RGB `1024×1024` (kích thước chuẩn của SAM 2).
  - **SAM 2 Image Encoder — Hiera, checkpoint `sam2.1_hiera_small` (Frozen hoàn toàn):** chạy 1 lần duy nhất, trích đặc trưng đa tỉ lệ (stride 16 = ngữ cảnh tổng thể; stride 4 & 8 = chi tiết đường viền/ranh giới mờ). Đóng băng để tránh overfitting và tiết kiệm VRAM.
  - **SAM 2 Prompt Encoder (fine-tune nhẹ):** mã hóa cả Box Prompt và Dense Mask Prompt thành embedding. Learning rate nhỏ để thích nghi với logit map hơi "mờ" từ Adapter.
  - **SAM 2 Mask Decoder (fine-tune nhẹ):** Two-Way Transformer kết hợp đặc trưng ảnh (stride 16) với 2 gợi ý trên; dùng skip connections (stride 4, 8) để làm sắc nét đường biên khi upsample mask ra độ phân giải cao.
  - ⚠️ **Cần xác minh trước khi code:** SAM 2 gốc có thể đã có sẵn cơ chế dùng đặc trưng độ phân giải cao từ Hiera trong decoder. Phải đối chiếu trực tiếp mã nguồn decoder của SAM 2 trước khi mô tả đây là phần "tự thêm" trong báo cáo/implementation.

### 2.2 Quy tắc Dual Prompt

- **Box Prompt** (hàng rào ngoài), sinh từ Logit Map:
  1. Qua Sigmoid → bản đồ xác suất (0–1).
  2. Cắt ngưỡng (ngưỡng được chọn **trên tập `val`**, không bao giờ trên test).
  3. Connected Components để tách các vùng liên thông.
  4. Lọc nhiễu: loại bỏ các vùng có diện tích nhỏ hơn ngưỡng quy định.
  5. Thêm lề (padding) quanh box.
  - **Trường hợp biên — quy tắc fallback đã chốt:**
    - *Empty mask* (không điểm nào vượt ngưỡng): truyền `box=None` — chỉ dùng Dense Mask Prompt cho SAM 2, không ép buộc một box mặc định.
    - *Multi-component* (nhiều vùng liên thông sau khi đã lọc nhiễu diện tích nhỏ): **giữ lại tất cả các vùng hợp lệ**, truyền nhiều box vào SAM 2 (mỗi box chạy riêng), rồi **gộp các mask kết quả bằng phép hợp (`max` / `union`)** thành một Final Mask duy nhất. Khi huấn luyện, cách gộp này phải khớp với cách dùng lúc suy luận để loss không lệch so với quy trình đánh giá.
  - **Khi train:** trộn giữa *GT Box có nhiễu* (dịch chuyển/co giãn ngẫu nhiên) và *Predicted Box*, để mô hình không bị "sốc" lúc suy luận khi box dự đoán lệch nhẹ.

- **Dense Mask Prompt** (chỉ dẫn bên trong):
  - Truyền thẳng **Logit `256×256` (chưa qua Sigmoid)** vào tham số `mask_input` của SAM 2.
  - **Bắt buộc kiểm tra trực tiếp file `sam2_image_predictor.py`** (shape kỳ vọng, convention logit vs probability) **trước khi** viết code tích hợp — không giả định.
  - Có biến cờ **`detach_dense_mask`** (`True`/`False`) để bật/tắt gradient từ Loss 2 chảy ngược về Adapter, phục vụ Ablation Study.

### 2.3 Hai hàm Loss

- **Loss 1:** Dice + BCE giữa Adapter Logit Map (`256×256`) và GT Mask.
- **Loss 2:** Dice + BCE giữa Final Mask (output SAM 2) và GT Mask.
- **Trọng số đã chốt:** `Total Loss = 0.5 * Loss_1 + 1.0 * Loss_2`. Không tự ý đổi trọng số này giữa chừng để đảm bảo so sánh công bằng giữa các thí nghiệm/ablation. Nếu cần thử trọng số khác, phải ghi lại như một thí nghiệm riêng, không ghi đè giá trị mặc định này.

---

## 3. Nguyên tắc dữ liệu & Chống rò rỉ (Data Integrity)

- Ảnh đầu vào **luôn giữ nguyên màu RGB** (không chuyển grayscale).
- Mask `.jpg` của **Kvasir** phải nhị phân hóa bằng **ngưỡng 128**.
- Tách **stratified 10–15%** từ 1.450 ảnh train làm tập **`val`** (phân tầng theo nguồn gốc dữ liệu Kvasir/ClinicDB và theo kích thước polyp; với ClinicDB, chia theo khối video để tránh rò rỉ giữa các khung hình liền kề gần như giống hệt nhau).
  - Tập `val` dùng để: chọn checkpoint tốt nhất, dò ngưỡng cắt Heatmap cho Box Prompt.
- **Tuyệt đối KHÔNG** dùng bất kỳ tập nào trong 5 tập test để tune ngưỡng, chọn checkpoint, hay điều chỉnh siêu tham số dưới bất kỳ hình thức nào.
- **Lưu ý rò rỉ đã biết trong chuẩn PraNet:** ClinicDB test có thể trùng/rất giống ảnh trong ClinicDB train vì cả hai lấy từ cùng ~31 video gốc (nhiều khung hình liền nhau gần như giống hệt). Đây là hạn chế đã có sẵn trong chuẩn PraNet gốc, không phải lỗi do dự án này tạo ra — cần nêu rõ trong phần hạn chế của báo cáo.

---

## 4. Lộ trình triển khai 6 bước (Step-by-Step Workflow)

1. **Chuẩn bị dữ liệu:** viết script tạo `train_list.txt` / `val_list.txt` (stratified theo nguồn + kích thước polyp, ClinicDB chia theo khối video), xác nhận cấu trúc thư mục (`image` số ít, `masks`), kiểm tra nhị phân hóa mask Kvasir.
2. **SAM 2 zero-shot với GT Box (cận trên/upper bound):** sinh box trực tiếp từ GT mask, chạy SAM 2 zero-shot (chưa fine-tune) để lấy mốc hiệu năng trần cho pipeline.
3. **Train Adapter (Nhánh 1 độc lập):** huấn luyện Adapter trên DINOv2 frozen với Loss 1, kiểm tra Logit Map định vị đúng vùng polyp.
4. **Heatmap → Box:** cài đặt pipeline sinh Box Prompt từ Logit Map (sigmoid → ngưỡng → connected components → lọc nhiễu → lề, áp dụng quy tắc fallback empty-mask/multi-component ở Mục 2.2), dò ngưỡng trên tập `val`.
5. **Ghép SAM 2 — chế độ zero-shot (chưa fine-tune):** tích hợp Dual Prompt (Box dự đoán, và Box + Dense Mask dự đoán) vào SAM 2 ở trạng thái đóng băng hoàn toàn, để lấy mốc so sánh cho biết Box/Dense Mask từ Adapter đóng góp được bao nhiêu trước khi fine-tune bất cứ phần nào của SAM 2.
6. **Fine-tune Decoder & Ablation Study + Trực quan hóa:** fine-tune nhẹ Prompt Encoder + Mask Decoder của SAM 2 (tính Loss 2), chạy ablation với cờ `detach_dense_mask`, so sánh trộn GT Box nhiễu vs Predicted Box khi train; trực quan hóa 5 cột: `Ảnh gốc | GT | Heatmap | Box | Final Mask`.

**Quy tắc kiểm chứng (Sanity Check):** chỉ chuyển sang bước tiếp theo khi bước hiện tại đã chạy kiểm thử thành công và kết quả được xác nhận hợp lệ (không chỉ chạy không lỗi — phải kiểm tra kết quả có ý nghĩa).

---

## 5. Quy tắc viết code & Làm việc (Coding & Collaboration Rules)

- **Cấu trúc thư mục PyTorch chuẩn**, tách biệt rõ:
  ```
  configs/
  src/data/
  src/models/
  src/train/
  src/eval/
  ```
- **Cố định random seed** ở mọi nơi có yếu tố ngẫu nhiên (data split, khởi tạo trọng số, augmentation, nhiễu box) để đảm bảo tái lập kết quả.
- **Không viết gộp tất cả các bước cùng lúc.** Làm từng bước nhỏ theo lộ trình ở Mục 4, giải thích ngắn gọn trước khi sửa file.
- **Khi gặp điểm chưa rõ** (ví dụ: shape tensor thực tế trong repo SAM 2, hành vi của `sam2_image_predictor.py` chưa đối chiếu được) — **phải hỏi lại người dùng**, không tự đoán hay tự quyết định thay.
- **Luôn giữ log thí nghiệm có tổ chức** (tên run, hyperparameters, seed, kết quả trên `val`) và lưu checkpoint rõ ràng (tên file gắn với bước/run) để phục vụ viết báo cáo và Ablation Study.

---

## 6. Môi trường chạy (Google Colab Runtime Rules)

- **Quy trình làm việc:** viết và chỉnh code trên máy cá nhân (CPU, không cần GPU để viết/debug cú pháp); huấn luyện và đánh giá thật chạy trên **Google Colab, GPU T4 (15GB VRAM)**.
- **Toàn bộ script phải chạy được qua dòng lệnh CLI** (ví dụ `python src/train/train_stage1.py --config configs/stage1.yaml ...`) để gọi trực tiếp từ notebook Colab bằng `!python ...`.
- **Cấu hình đường dẫn linh hoạt:** mọi đường dẫn dữ liệu đầu vào và nơi lưu output (checkpoint, log, hình trực quan hóa) phải là tham số cấu hình (CLI argument hoặc file config), không hard-code — để hỗ trợ lưu ra Google Drive khi chạy trên Colab.
- **Mixed precision bắt buộc bật (`fp16`)** khi huấn luyện trên GPU T4 15GB, để tiết kiệm VRAM cho cả nhánh DINOv2 + SAM 2 chạy song song.
- **Bắt buộc có cơ chế resume từ checkpoint:** lưu đủ trạng thái (model state_dict, optimizer, scheduler, epoch/step hiện tại, seed) sau mỗi N bước/epoch, và có đường resume lại từ checkpoint gần nhất — vì phiên Colab có thể bị ngắt bất ngờ (hết giờ, mất kết nối).
