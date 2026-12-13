# TV3 Week 2 — Ban giao 10/10 lop
Toi da bo sung 40 anh CARLA va 29 anh UrbanSyn vao 180 VKITTI2 + 80 SHIFT.
Ket qua CLI merge-coco: 329 anh, 3576 GT, 10/10 lop; train 108, val 185, test 36.
Match: 329 cap, 115 Real reference, mean delta luma 20.308, 0 leakage theo SHA/video ID; FDA beta 0.01: 329 thanh cong, 0 loi.
Drive: https://drive.google.com/drive/folders/1zd_v-n1IosEtcr-8tXcWm3Lv1bu4_WMV
Giai nen ZIP vao root A-017, merge thu muc N3-10B-sim2real-style-transfer, khong thay module goc.
Anh va labels lon nam tren Drive; sao chep thu muc data tu Drive neu can chay local. ZIP chi gom metadata, GT va bao cao; khong phai dataset doc lap.
CARLA: https://huggingface.co/datasets/jkdxbns/autonomous-driving-carla (MIT theo dataset card); UrbanSyn: https://huggingface.co/datasets/UrbanSyn/UrbanSyn (CC BY-SA 4.0, Gomez et al. doi:10.1016/j.neucom.2025.130038).
GT CARLA co nhan khong anh xa, luu ignored_regions.json; UrbanSyn chi co bbox dong. Hai nguon extra va SHIFT val khong dung train. 10/10 la do phu toan goi, khong phai train; khong danh gia mAP day du tren nhan partial. Metadata thoi tiet extra suy luan, khong phai GT. 329 vuot muc 200-300, can thong nhat voi lead; giu 260 anh core VKITTI2+SHIFT.
CLI: them --source carla=data/processed/carla_extra/carla_extra_bdd10.json --source urbansyn=data/processed/urbansyn_extra/urbansyn_extra_bdd10.json vao merge-coco; match them --real-meta data/raw/bdd100k_style_ref/annotations.json.
