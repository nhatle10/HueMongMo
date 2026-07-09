# Setup & chạy pipeline (trên máy Linux có RTX 3090)

Code được viết trên máy Windows dev nhưng **train/render phải chạy trên máy
Linux có GPU** — máy Windows này không có GPU đủ mạnh và không cần cài gì
thêm ngoài editor.

## 1. Đưa code sang máy Linux

Tự chọn cách bạn quen thuộc: `git push` (GitHub/GitLab) rồi `git pull` trên
máy Linux, hoặc `rsync`/`scp` trực tiếp, hoặc thư mục dùng chung. Chỉ cần thư
mục `HueMongMo/` (chứa `docker/`, `scripts/`, `configs/`) xuất hiện trên máy
Linux là đủ — không cần đem theo `data/` hay `outputs/` (đã gitignore).

## 2. Kiểm tra driver GPU trên máy Linux

```bash
nvidia-smi
```

Cần driver `>= 510.39` để chạy CUDA 11.6 (base image mặc định trong
`docker/Dockerfile`). Nếu driver cũ hơn, sửa `CUDA_IMAGE`/base image trong
Dockerfile sang `nvidia/cuda:11.8.0-devel-ubuntu22.04` và bump torch version
tương ứng — hai submodule CUDA (`diff-gaussian-rasterization`, `simple-knn`)
không tự pin torch version nên build lại vẫn tương thích.

Cũng cần `nvidia-container-toolkit` để `docker run --gpus all` hoạt động
(`sudo apt install nvidia-container-toolkit` nếu chưa có).

## 3. Đặt dữ liệu

```
HueMongMo/
└── data/
    ├── scene_001/
    │   ├── train/
    │   │   ├── images/
    │   │   └── sparse/0/{cameras.bin, images.bin, points3D.bin}
    │   └── test/
    │       └── test_poses.csv
    ├── scene_002/
    │   └── ...
```

Copy/rsync data thật của BTC vào đúng cấu trúc này.

## 4. Build Docker image

```bash
cd HueMongMo
docker build -t gs-pipeline -f docker/Dockerfile .
```

Lần build đầu sẽ khá lâu (clone gaussian-splatting, tạo conda env từ
`environment.yml`, build 2 CUDA extension).

## 5. Smoke test với 1 scene, ít iteration trước

Đừng chạy full 30k iteration cho tất cả scene ngay — chạy thử 7k iteration
trên 1 scene, kiểm tra ảnh render bằng mắt trước:

```bash
docker run --gpus all --rm \
  -v $(pwd)/data:/workspace/data \
  -v $(pwd)/outputs:/workspace/outputs \
  gs-pipeline python scripts/train_all_scenes.py --scenes scene_001 --iterations 7000

docker run --gpus all --rm \
  -v $(pwd)/data:/workspace/data \
  -v $(pwd)/outputs:/workspace/outputs \
  gs-pipeline python scripts/render_test_poses.py \
    --model-path outputs/models/scene_001 \
    --csv data/scene_001/test/test_poses.csv \
    --out outputs/renders/scene_001
```

Mở vài file trong `outputs/renders/scene_001/` — kiểm tra không bị méo/đen/lệch.
Nếu ổn, chạy full cho toàn bộ scene:

```bash
docker run --gpus all --rm \
  -v $(pwd)/data:/workspace/data \
  -v $(pwd)/outputs:/workspace/outputs \
  gs-pipeline python scripts/train_all_scenes.py   # mặc định 30000 iterations, resume-skip nếu đã train

docker run --gpus all --rm \
  -v $(pwd)/data:/workspace/data \
  -v $(pwd)/outputs:/workspace/outputs \
  gs-pipeline bash -c 'for d in data/scene_*; do
    s=$(basename "$d");
    python scripts/render_test_poses.py --model-path outputs/models/$s --csv data/$s/test/test_poses.csv --out outputs/renders/$s;
  done'
```

## 6. Đóng gói submission

```bash
docker run --gpus all --rm \
  -v $(pwd)/data:/workspace/data \
  -v $(pwd)/outputs:/workspace/outputs \
  gs-pipeline python scripts/make_submission.py \
    --data-root data --renders-root outputs/renders --out outputs/submission_round1.zip
```

Script tự validate tên file + kích thước ảnh so với `test_poses.csv` trước
khi zip; nếu có lỗi sẽ báo và dừng lại (dùng `--force` để zip bất chấp nếu
bạn hiểu rõ vì sao).

## Việc cần xác nhận khi có data thật
- Kiểm tra camera model trong `cameras.bin` là `PINHOLE`/`SIMPLE_PINHOLE`
  (baseline sẽ crash nếu không).
- `render_test_poses.py` sẽ tự cảnh báo (stderr) nếu phát hiện `cx,cy` lệch
  tâm ảnh đáng kể — đọc kỹ warning này nếu xuất hiện.
- `configs/eval_default.yaml` (LPIPS backbone, `psnr_max`) là giá trị tạm —
  cập nhật khi BTC công bố chi tiết chấm điểm chính xác hơn.
