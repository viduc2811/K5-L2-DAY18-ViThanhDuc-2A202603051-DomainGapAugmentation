# Báo cáo Day 18

Mã số: 2A202603051
Link fork GitHub: https://github.com/viduc2811/K5-L2-DAY18-ViThanhDuc-2A202603051-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab, GPU Tesla T4 (YOLO26n, chạy bằng `python scripts/lab.py`).

## 1. Dữ liệu và rà nhãn

Tôi rà tay toàn bộ 24 ảnh test_real và 30 ảnh real_train trên hai trang rà nhãn, theo quy tắc: car gồm sedan, SUV, pickup, van, xe tải; person là người đi bộ hoặc đứng; bỏ xe buýt, người đi xe đạp hoặc xe máy và vật nhỏ hơn khoảng 12×12 px. Kết quả từ lệnh `labels` với test_real: giữ nguyên 106 box, chỉnh 11, thêm 3, xóa 26, còn 95 car và 25 person. Với real_train: giữ nguyên 137, chỉnh 5, thêm 7, xóa 35, còn 132 car và 17 person. Lỗi phổ biến của nhãn gán sẵn là box nhầm lên nắp capo xe của mình (r030), biển báo và cột, người đi xe đạp bị gán là person, và box person thiếu ở nhóm người ở xa. Tôi cũng sửa box person để bao cả khối xám che mặt (r024, r058) cho nhất quán. Hai trường hợp khó quyết định: ở r032 có một box car rộng phủ cả một chiếc xe sáng và một thùng rác tối bên cạnh, tôi xóa vì phóng to thì phần bên phải không phải xe; ở r077 box car chồng lên đuôi chiếc Prius ở giữa ảnh trong khi xe phía sau chỉ lộ một dải rất hẹp, tôi xóa vì dưới ngưỡng 12 px. Ở r021 có một bóng người rất mờ trong bóng tối, tôi không thêm vì không chắc đó là người.

## 2. Baseline và domain gap

Mô hình synth_only train chỉ trên 448 ảnh mô phỏng đạt AP50 synth 100.0 nhưng AP50 thật chỉ 41.0, nên khoảng cách giữa hai miền là 100.0 trừ 41.0 bằng 59.0 điểm AP50. Mô hình real_only (30 ảnh thật) đạt AP50 thật 49.7, cao hơn synth_only 8.7 điểm dù chỉ có 30 ảnh, nghĩa là ảnh mô phỏng không thay thế được ảnh thật. Trong ảnh synth_only_misses.jpg, các ảnh r011, r020 và r028 có nhiều box bị bỏ sót: xe nhỏ ở xa và người đi bộ trên vỉa hè. Khác biệt rõ giữa hai miền: ảnh mô phỏng (CARLA) là cảnh gọn, vật thể lớn và gần như chiếc xe buýt cùng người đi bộ ở giữa khung, còn ảnh thật là cảnh phố có nhiều xe nhỏ ở xa, ánh sáng và bóng đổ mạnh, kính chắn gió có phản chiếu và mờ chuyển động.

Domain gap (điểm AP50): 59.0

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 49.7 | 68.7 | 30.7 | 80.2 |
| synth_only | 41.0 | 56.6 | 25.3 | 100.0 |

Điểm chung: AP50 car luôn cao hơn person ở cả hai baseline, vì có ít box person để học (17 box trong real_train) và người thường nhỏ.

## 3. Quá trình thử nghiệm

Mọi lượt dùng 30 ảnh thật, 400 vòng lặp, freeze 10, imgsz 480 và seed 0, trừ các lượt ghi rõ: thu10, thu12, thu13 dùng imgsz 640, thu11 dùng freeze 0, thu12 dùng seed 1 và thu13 dùng 800 vòng lặp. Ảnh mô phỏng được lấy theo seed, không dùng bộ lọc night, rain, fog, min_car, min_person hay exclude. Các lượt từ thu2 đến thu6 đều so với thu2 (100 ảnh mô phỏng, không augmentation) để chỉ đổi một yếu tố. Sau đó thu7 gộp các augmentation đã giúp làm mốc mới ở 480 px, và thu8, thu9, thu11 đều so với thu7, mỗi lượt chỉ đổi một yếu tố.

- thu1: giả thuyết là thêm nhiều ảnh mô phỏng giúp ích. Thay đổi: 200 ảnh mô phỏng. Kết quả AP50 thật 51.6, hơn real_only 1.9 điểm. Quyết định: thử giảm số ảnh mô phỏng.
- thu2: giả thuyết là ít ảnh mô phỏng hơn giảm lệch miền. Thay đổi: 100 ảnh mô phỏng. Kết quả 53.6 (cao hơn thu1 2.0 điểm). Quyết định: dùng 100 ảnh làm nền cho các lượt sau.
- thu3: thêm lật ngang (fliplr 0.5), augmentation đơn giản. Kết quả 55.2, hơn thu2 1.6 điểm. Quyết định: giữ.
- thu4: thêm biến đổi màu HSV (hsv_s 0.5, hsv_v 0.4), augmentation đơn giản. Kết quả 53.5, gần như không đổi so với thu2 (53.6). Quyết định: chỉ giữ như một thành phần nhỏ, không kỳ vọng nhiều.
- thu5: thêm mosaic, augmentation nâng cao, để mô hình thấy vật nhỏ trong nhiều bối cảnh. Kết quả 58.9, tăng 5.3 điểm so với thu2, tốt nhất trong các lượt đổi một yếu tố ở 480 px. Quyết định: giữ mosaic.
- thu6: dán thêm ô tô và người cắt từ simulator vào ảnh thật (30 ảnh sinh thêm). Kết quả 49.5, thấp hơn thu2. Nhìn thu6_augmented.jpg, ở r055 chiếc xe dán lơ lửng giữa đường và ở r065 xe và người dán có kích thước hoặc ánh sáng không khớp cảnh, nên box sau biến đổi dạy mô hình vật thể không tự nhiên. Quyết định: bỏ hướng dán vật thể.
- thu7: giả thuyết là các augmentation đã giúp (lật ngang, HSV, mosaic) cộng được với nhau. Thay đổi: 100 ảnh mô phỏng và bật cả ba, vẫn 480 px. Kết quả AP50 thật 60.3, hơn thu5 (chỉ mosaic, 58.9) 1.4 điểm và hơn real_only 10.6 điểm. Mức tăng thêm so với mosaic riêng khá nhỏ, nằm trong mức nhiễu của 24 ảnh. Quyết định: dùng thu7 làm mốc cho thu8, thu9, thu11.
- thu8: như thu7 nhưng 200 ảnh mô phỏng, để kiểm tra lại ảnh mô phỏng nhiều hơn có giúp khi đã có augmentation. Kết quả 58.6, thấp hơn thu7 1.7 điểm, giống chiều của thu1 so với thu2. Quyết định: giữ 100 ảnh.
- thu9: như thu7 nhưng thêm mixup 0.1, augmentation nâng cao thứ hai. Kết quả 52.9, thấp hơn thu7 7.4 điểm, riêng person giảm từ 47.5 xuống 31.3. Có thể mixup làm mờ các vật nhỏ vốn đã khó thấy. Quyết định: bỏ mixup.
- thu11: như thu7 nhưng freeze 0 (huấn luyện cả mạng thay vì đóng băng 10 lớp đầu). Kết quả 45.3, thấp hơn thu7 15.0 điểm và thấp hơn cả real_only (49.7), person chỉ 20.6, recall 48.3. Với chỉ 30 ảnh thật và 100 ảnh mô phỏng, mở toàn bộ mạng dễ làm mất đặc trưng đã học trước và học thuộc dữ liệu nhỏ. Quyết định: giữ freeze 10.
- thu10: như thu7 nhưng imgsz 640 để bắt vật nhỏ tốt hơn, vì ở 480 px ba yếu tố ghép chỉ hơn mosaic riêng 1.4 điểm nên tôi nghi ngờ nút thắt là độ phân giải. Kết quả AP50 thật 70.7, hơn thu7 10.4 điểm và hơn real_only 21.0 điểm, person tăng từ 47.5 (thu7) lên 57.5 (real_only chỉ 30.7). Quyết định: kiểm tra độ ổn định.
- thu12: lặp lại thu10 với seed 1 (đổi cả nhóm ảnh mô phỏng được chọn). Kết quả 67.0, hơn real_only 17.3 điểm. Hai seed chênh 3.7 điểm nhưng cùng ở mức cao, nên hướng này đáng tin.
- thu13: như thu10 nhưng 800 vòng lặp. Kết quả 64.5, thấp hơn thu10. Quyết định: không tăng số vòng, giữ 400.

Hạn chế của chuỗi thử: thu7 và thu10 chỉ khác nhau ở imgsz nên đóng góp của độ phân giải (khoảng 10 điểm) tách được rõ, còn đóng góp riêng của lật, HSV và mosaic chỉ đo lẻ ở 480 px (thu3, thu4, thu5) với chênh lệch vài điểm, dễ lẫn với nhiễu. Tôi cũng chưa thử imgsz 640 cho từng augmentation riêng, nên chưa biết chúng có tác dụng giống nhau ở độ phân giải cao hay không. Mỗi cấu hình chỉ chạy một seed, trừ thu10 (thu12).

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 49.7 | 68.7 | 30.7 | 62.5 | 67.0 | 80.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 41.0 | 56.6 | 25.3 | 38.3 | 83.6 | 100.0 |
| thu10 | 30+100+0 | 400 | 640 | 10 | 70.7 | 83.9 | 57.5 | 73.3 | 80.7 | 99.8 |
| thu12 | 30+100+0 | 400 | 640 | 10 | 67.0 | 80.7 | 53.2 | 70.8 | 77.3 | 100.0 |
| thu13 | 30+100+0 | 800 | 640 | 10 | 64.5 | 82.8 | 46.2 | 70.0 | 75.0 | 99.8 |
| thu7 | 30+100+0 | 400 | 480 | 10 | 60.3 | 73.1 | 47.5 | 66.7 | 67.8 | 100.0 |
| thu5 | 30+100+0 | 400 | 480 | 10 | 58.9 | 73.3 | 44.5 | 66.7 | 71.4 | 100.0 |
| thu8 | 30+200+0 | 400 | 480 | 10 | 58.6 | 72.9 | 44.3 | 63.3 | 74.5 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 55.2 | 70.6 | 39.9 | 64.2 | 68.1 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 53.6 | 70.5 | 36.7 | 59.2 | 69.6 | 100.0 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 53.5 | 70.9 | 36.1 | 60.8 | 71.6 | 98.1 |
| thu9 | 30+100+0 | 400 | 480 | 10 | 52.9 | 74.4 | 31.3 | 64.2 | 68.8 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 51.6 | 68.9 | 34.2 | 62.5 | 72.1 | 100.0 |
| thu6 | 30+100+30 | 400 | 480 | 10 | 49.5 | 68.0 | 30.9 | 62.5 | 67.0 | 100.0 |
| thu11 | 30+100+0 | 400 | 480 | 0 | 45.3 | 70.0 | 20.6 | 48.3 | 70.7 | 99.8 |

Cấu hình chọn là thu10: 30 ảnh thật cộng 100 ảnh mô phỏng, mosaic 1, lật ngang 0.5, hsv_s 0.5, hsv_v 0.4, imgsz 640, 400 vòng lặp, freeze 10. Trên 24 ảnh thật nó đạt AP50 70.7 với seed 0 và 67.0 với seed 1 (thu12), trung bình 68.9, hơn real_only (49.7) khoảng 19.2 điểm, và AP50 person tăng từ 30.7 lên khoảng 55. Một giới hạn quan trọng: tôi chọn cấu hình dựa trên chính 24 ảnh thật dùng để báo điểm, nên con số hơi lạc quan và chênh lệch vài điểm giữa các lượt (ví dụ thu3, thu4, thu2) có thể là nhiễu của tập nhỏ; hai seed của thu10 đã chênh 3.7 điểm. Điểm trên tập chấm riêng có thể thấp hơn. Kết luận chính: ảnh mô phỏng chỉ giúp khi được trộn với ảnh thật cùng augmentation và độ phân giải đủ cao, còn dán vật thể, thêm mixup, tăng số ảnh mô phỏng, tăng số vòng lặp và mở freeze đều không giúp.
