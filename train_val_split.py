import os
import csv
import random
from shutil import move
from pycocotools.coco import COCO

# ====== Đường dẫn ======
val_dir = "./ms_coco_caption/val2017/"
train_dir = "./ms_coco_caption/train2017/"
test_dir = "./ms_coco_caption/test2017/"

train_ids_csv_orig = "./data_csv/AllImageIds.csv"
train_ids_csv = "./data_csv/TrainImageIds.csv"
val_ids_csv = "./data_csv/ValImageIds.csv"
test_ids_csv = "./data_csv/TestImageIds.csv"

# ====== Tham số split ======
split_size = 0.9   # train chiếm 90%
split_val = 0.05   # val chiếm 5%, test chiếm 5% còn lại

# ====== COCO annotations ======
coco = COCO('./ms_coco_caption/annotations/captions_train2017.json')

# ====== Tạo folder nếu chưa có ======
for d in [val_dir, test_dir]:
    if not os.path.isdir(d):
        os.makedirs(d)

# ====== Load Image IDs từ CSV (GIỮ NGUYÊN THỨ TỰ) ======
with open(train_ids_csv_orig, "r", newline='') as csvfile:
    csvreader = csv.reader(csvfile, delimiter=',')
    img_ids = list(csvreader)[0]  # lấy dòng đầu
img_ids = [int(i) for i in img_ids]

print(f"Tổng số ID đọc được từ CSV: {len(img_ids)}")

# ====== Tạo mapping để kiểm tra nhanh (dùng set cho performance) ======
# Lấy tất cả image IDs có trong COCO annotations
coco_img_ids = set(coco.getImgIds())
print(f"Số ảnh trong COCO annotations: {len(coco_img_ids)}")

# ====== QUAN TRỌNG: Đặt seed để reproducible ======
random.seed(42)

# ====== Lọc ra ID thực sự có file ảnh (KIỂM TRA TẤT CẢ THỰ MỤC) ======
valid_ids = []
missing_from_coco = []
missing_files = []

def find_image_file(img_id):
    """Tìm file ảnh trong tất cả các thư mục có thể"""
    try:
        img_info = coco.loadImgs(img_id)[0]
        filename = img_info['file_name']
        
        # Kiểm tra trong tất cả các thư mục
        possible_paths = [
            os.path.join(train_dir, filename),
            os.path.join(val_dir, filename),
            os.path.join(test_dir, filename)
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                return path
        return None
    except:
        return None

for img_id in img_ids:  # Giữ nguyên thứ tự từ CSV gốc
    # Kiểm tra xem ID có trong COCO annotations không
    if img_id not in coco_img_ids:
        missing_from_coco.append(img_id)
        continue
    
    # Tìm file trong tất cả thư mục
    file_path = find_image_file(img_id)
    if file_path:
        valid_ids.append(img_id)
    else:
        missing_files.append(img_id)

print(f"Số ảnh hợp lệ (có file): {len(valid_ids)}")
print(f"Số ảnh thiếu trong COCO annotations: {len(missing_from_coco)}")
print(f"Số ảnh thiếu file: {len(missing_files)}")

# In ra một vài ID đầu tiên để kiểm tra thứ tự
print(f"10 ID đầu tiên trong CSV gốc: {img_ids[:10]}")
print(f"10 ID đầu tiên sau khi lọc: {valid_ids[:10]}")

# ====== Tiến hành split (GIỮ NGUYÊN THỨ TỰ) ======
split_id = int(split_size * len(valid_ids))
split_id_val = int(split_val * len(valid_ids))

train_ids = valid_ids[0:split_id]
val_ids = valid_ids[split_id:split_id+split_id_val]
test_ids = valid_ids[split_id+split_id_val:]

print(f"Train: {len(train_ids)}, Val: {len(val_ids)}, Test: {len(test_ids)}")

# ====== Lưu CSV ======
def save_csv(path, data):
    with open(path, "w", newline='') as csvfile:
        csvwriter = csv.writer(csvfile, dialect='excel')
        csvwriter.writerow(data)

save_csv(train_ids_csv, train_ids)
save_csv(val_ids_csv, val_ids)
save_csv(test_ids_csv, test_ids)

# ====== Move ảnh VỀ ĐÚNG THƯ MỤC ======
def move_images_to_correct_dir(ids, target_dir, label):
    """Move ảnh về đúng thư mục đích"""
    moved_count = 0
    for idx in ids:
        try:
            img_info = coco.loadImgs(idx)[0]
            filename = img_info['file_name']
            dst = os.path.join(target_dir, filename)
            
            # Tìm file trong tất cả thư mục
            possible_sources = [
                os.path.join(train_dir, filename),
                os.path.join(val_dir, filename),
                os.path.join(test_dir, filename)
            ]
            
            src = None
            for possible_src in possible_sources:
                if os.path.exists(possible_src):
                    src = possible_src
                    break
            
            if src and src != dst:  # Chỉ move nếu cần thiết
                move(src, dst)
                moved_count += 1
            elif not src:
                print(f"[{label}] Không tìm thấy file: {filename}")
                
        except Exception as e:
            print(f"[{label}] Lỗi khi move ID {idx}: {e}")
    
    print(f"[{label}] Đã move {moved_count}/{len(ids)} files")

# Move về đúng thư mục
move_images_to_correct_dir(train_ids, train_dir, "Train")
move_images_to_correct_dir(val_ids, val_dir, "Val")
move_images_to_correct_dir(test_ids, test_dir, "Test")

print("Split hoàn tất!")

# ====== Verification: Đếm files thực tế trong mỗi thư mục ======
def count_files_in_dir(directory):
    if os.path.exists(directory):
        return len([f for f in os.listdir(directory) if f.endswith('.jpg')])
    return 0

actual_train = count_files_in_dir(train_dir)
actual_val = count_files_in_dir(val_dir)
actual_test = count_files_in_dir(test_dir)

print(f"\n=== VERIFICATION ===")
print(f"Files thực tế - Train: {actual_train}, Val: {actual_val}, Test: {actual_test}")
print(f"Expected - Train: {len(train_ids)}, Val: {len(val_ids)}, Test: {len(test_ids)}")

# ====== Tạo file log các ID bị thiếu (tùy chọn) ======
if missing_from_coco or missing_files:
    with open("./data_csv/missing_ids_log.csv", "w", newline='') as csvfile:
        csvwriter = csv.writer(csvfile)
        csvwriter.writerow(["image_id", "reason"])
        for img_id in missing_from_coco:
            csvwriter.writerow([img_id, "not_in_coco_annotations"])
        for img_id in missing_files:
            csvwriter.writerow([img_id, "file_not_found"])
    print("Đã lưu log các ID bị thiếu vào: ./data_csv/missing_ids_log.csv")