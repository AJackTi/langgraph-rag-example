# Bảng mã lỗi NovaDB (Error Codes Runbook)

Hướng dẫn chẩn đoán nhanh và lệnh xử lý chuẩn cho các mã lỗi vận hành thường gặp của NovaDB.

## Lỗi kết nối và Pool

### NDB-1042 — Cạn kiệt connection pool trên PgBouncer
- **Mã lỗi:** `NDB-1042` (HTTP 503 / SQLSTATE 53300).
- **Nguyên nhân:** Số kết nối ứng dụng đồng thời vượt ngưỡng `max_client_conn` (mặc định 500) trên lớp PgBouncer.
- **Cách xử lý:**
  1. Bật chế độ `pool_mode = transaction` trong cấu hình PgBouncer và giảm connection pool phía ứng dụng.
  2. Chạy `novadb pool inspect` để tìm phiên idle-in-transaction kéo dài và đặt `idle_in_transaction_session_timeout = 30s`.

## Lỗi chứng chỉ bảo mật

### NDB-2099 — Chứng chỉ TLS nội bộ hết hạn
- **Mã lỗi:** `NDB-2099` (TLS handshake failed giữa client và proxy).
- **Nguyên nhân:** Chứng chỉ máy chủ cụm đã hết hạn sau chu kỳ 90 ngày mà tiến trình tự động gia hạn bị tạm dừng.
- **Cách xử lý:**
  1. Chạy lệnh `novadb cert rotate` trên node điều phối để phát hành và nạp nóng chứng chỉ TLS mới không gián đoạn kết nối.
  2. Kiểm tra lại trạng thái gia hạn tự động bằng `novadb cert status`.

## Lỗi lưu trữ và dung lượng đĩa

### NDB-3015 — Cụm chuyển sang chế độ chỉ đọc (read-only) do đầy ổ đĩa
- **Mã lỗi:** `NDB-3015` (Storage protection: read-only mode activated).
- **Nguyên nhân:** Dung lượng lưu trữ vượt ngưỡng **90%**, NovaDB tự động khóa thao tác ghi (chỉ cho phép đọc) để tránh hỏng dữ liệu WAL.
- **Cách xử lý:**
  1. Mở rộng volume lưu trữ ngay bằng lệnh `novadb volume expand --size +100GB`.
  2. Dọn các snapshot thủ công cũ và chạy `novadb cluster unlock-writes` sau khi dung lượng trống vượt 20%.
