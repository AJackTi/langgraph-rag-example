# Bảo mật và Tuân thủ NovaDB (Security & Compliance)

Tài liệu quy định tiêu chuẩn mã hóa dữ liệu, kiểm soát truy cập và xuất báo cáo kiểm toán của NovaDB.

## Mã hóa dữ liệu

### Mã hóa lúc lưu trữ và lúc truyền tải
- Toàn bộ dữ liệu đĩa, bản sao lưu và WAL được mã hóa ở trạng thái nghỉ (at rest) bằng chuẩn **AES-256** với khóa quản lý qua KMS.
- Mọi kết nối client-to-server và giao tiếp giữa các node đều bắt buộc sử dụng **TLS 1.3** (mã hóa in transit); các phiên bản TLS 1.0/1.1 bị vô hiệu hóa hoàn toàn.

## Kiểm soát truy cập và Kiểm toán

### Phân quyền theo vai trò (RBAC)
- NovaDB áp dụng nguyên tắc đặc quyền tối thiểu với 3 vai trò chuẩn: `reader` (chỉ SELECT), `writer` (đọc/ghi bảng nghiệp vụ) và `admin` (quản trị schema và cụm).
- Không sử dụng tài khoản `admin` cho dịch vụ web thông thường.

### Báo cáo tuân thủ SOC2 Type II
- Khách hàng gói Scale và Dedicated có thể xuất nhật ký kiểm toán tuân thủ **SOC2 Type II** qua lệnh `novadb audit export --format json`.
