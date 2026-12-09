# TV4 · FDA ghép theo điều kiện và đối chứng Tuần 2

Dùng mã A-017 tại `1a56f08` và gói TV3 tại `c482712`. Lượt chạy xác minh SHA-256 cho 329 ảnh Sim, 240 ảnh BDD100K tham chiếu và 150 ảnh BDD100K eval. Hai lượt FDA dùng cùng beta 0.01, seed 42, ảnh Sim và pool Real. Mỗi lượt xuất đủ 329 ảnh.

## Bàn giao cho Lead 2

Từ thư mục dự án, đặt ảnh và metadata vào các đường dẫn dưới đây theo gói TV3.

```bash
python -m src.style_transfer.fda \
  --sim-dir data/processed/sim_week2_merged \
  --real-dir data/raw/bdd100k_style_ref \
  --pairs-manifest data/splits/week2_condition_pairs.json \
  --beta 0.01 --seed 42 \
  --out-dir data/stylized/fda_condition_matched/images \
  --report outputs/metrics/week2_fda_condition.json

python -m src.style_transfer.fda_handoff \
  --sim-dir data/processed/sim_week2_merged \
  --fda-dir data/stylized/fda_condition_matched/images \
  --coco-gt data/processed/sim_week2_merged/sim_week2_bdd10.json \
  --pairs-manifest data/splits/week2_condition_pairs.json \
  --fda-report outputs/metrics/week2_fda_condition.json \
  --out-manifest outputs/metrics/week2_fda_output_manifest.json
```

Để chạy đối chứng ghép ngẫu nhiên, dùng cùng tham số FDA, bỏ `--pairs-manifest` và đặt đường dẫn ảnh và JSON đầu ra riêng. Mỗi lượt cần thư mục ảnh đích mới.

Gói bàn giao gồm thư mục ảnh FDA, ảnh Sim gốc, COCO và các manifest. Lead 2 truyền ảnh FDA vào `--sim-dir`, ảnh Sim gốc vào `--raw-sim-dir` và COCO vào `--coco-gt`. Giữ `image_id` khi xuất manifest Hybrid. Chọn cấu hình trên train/val và giữ test cho lượt đã chốt. Nếu dùng 260 ảnh lõi, lấy các mẫu `vkitti2` và `shift` trong manifest. CARLA và UrbanSyn có nhãn một phần theo TV3.

## Kết quả trên 36 ảnh Sim test

Clean-FID dùng cùng 150 ảnh BDD100K Real eval độc lập. QA dùng Canny 50/120 và bán kính 1 px.

| Đầu vào | Clean-FID ↓ | Edge Recall ↑ | Ảnh có cờ thay đổi biên trong bbox |
| --- | ---: | ---: | ---: |
| Sim gốc | 240,125 | N/A | N/A |
| FDA ghép ngẫu nhiên | 283,330 | 94,15% | 6 |
| FDA ghép điều kiện | 278,235 | 95,98% | 2 |
| CycleGAN, 20 epoch | 253,262 | 83,12% | 23 |
| ControlNet/Hybrid | N/A | N/A | Chờ ảnh cùng test và manifest |

CycleGAN dùng upstream `2a7afba2895d52556dd5dfe07e8555ef657ced6f`, train trên 108 ảnh Sim train và 108 ảnh BDD100K lấy mẫu từ danh sách tham chiếu bằng seed 42. Cấu hình `--epochs 15 --decay-epochs 5 --load-size 256 --crop-size 256 --batch-size 1 --seed 42`. GPU cục bộ hoàn thành 20 epoch trong 718 giây và xuất đủ 36 ảnh test ở kích thước gốc. Khi tái lập, giữ nguyên split theo scene, lấy mẫu theo thứ tự trong metadata Real đã khóa và dùng checkpoint epoch 20.

Để đo lại, chuẩn bị bốn thư mục ảnh theo cùng 36 mục `split=test` trong COCO của TV3 và giữ đường dẫn tương đối. Dùng `measure_fid.py --extra-method` cho hai bộ FDA, `--cycle-dir` cho CycleGAN, và `check_quality.py` với COCO đã lọc cùng các ID test. FID với 36 ảnh Sim là số liệu thăm dò. Toàn gói Sim có GT cho 10 lớp, còn 36 ảnh test chỉ có GT car và truck. Ảnh, ZIP, dữ liệu thô và checkpoint được bàn giao ngoài Git.
