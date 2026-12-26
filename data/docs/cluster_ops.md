# Vận hành cụm NovaDB (Cluster Operations)

Tài liệu hướng dẫn vận hành hàng ngày cho đội ngũ DBA và SRE quản lý cụm cơ sở dữ liệu phân tán NovaDB.

## Khả năng chịu lỗi và Replica

### Cơ chế Failover tự động (`FAILOVER-30S`)
- Khi node Primary mất kết nối quá 10 giây, cụm đồng thuận Raft tự động bầu node Standby mới lên làm Primary theo cam kết `FAILOVER-30S` (thời gian chuyển mạch tối đa 30 giây).
- Ngưỡng độ trễ sao chép (read-replica lag SLO) tiêu chuẩn là dưới **250 ms** trong cùng khu vực triển khai.

## Sao lưu và Khôi phục (Backup & Recovery)

### Tạo bản sao lưu nhất quán và lưu giữ WAL
- Dùng lệnh `novadb backup --consistent` để chụp snapshot nguyên tử trên cụm đang hoạt động mà không khóa luồng đọc.
- Nhật ký Write-Ahead Log (WAL) được lưu giữ mặc định trong **72 giờ** để hỗ trợ Point-in-Time Recovery (PITR) tới từng giây.
