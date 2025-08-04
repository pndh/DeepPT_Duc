import os
import pandas as pd

def dataloader(img_root, label_root, spotfile_root=None):
    records = []

    for group in os.listdir(img_root):
        group_path = os.path.join(img_root, group)
        if not os.path.isdir(group_path):
            continue

        for subfolder in os.listdir(group_path):
            subfolder_path = os.path.join(group_path, subfolder)
            if not os.path.isdir(subfolder_path):
                continue

            # Đường dẫn file label và spotfile
            label_file = os.path.join(label_root, f"{subfolder}.tsv")
            spotfile_path = None
            if spotfile_root:
                possible_spotfile = os.path.join(spotfile_root, f"{subfolder}_selection.tsv")
                if os.path.exists(possible_spotfile):
                    spotfile_path = possible_spotfile

            # Bỏ qua nếu label chính không tồn tại
            if not os.path.exists(label_file):
                print(f"⚠️ Missing label: {label_file}")
                continue

            # Duyệt qua các ảnh
            for img_name in os.listdir(subfolder_path):
                if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    continue

                img_path = os.path.join(subfolder_path, img_name)

                records.append({
                    "image_path": img_path,
                    "label_path": label_file,
                    "spotfile_path": spotfile_path
                })

    df = pd.DataFrame(records)
    return df
if __name__ == "__main__":
    img_root = "/home/jovyan/shared/tienhuu060102/ducntm/her2st/data/ST-imgs"
    label_root = "/home/jovyan/shared/tienhuu060102/ducntm/her2st/data/ST-labels"
    spotfile_root = "/home/jovyan/shared/tienhuu060102/ducntm/her2st/data/ST-spotfiles"

    df = dataloader(img_root, label_root, spotfile_root)

    df.to_csv("data.csv", index=False)