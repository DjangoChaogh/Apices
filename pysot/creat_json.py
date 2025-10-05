import os
import re
import json

def extract_number_from_filename(filename):
    # 使用正则表达式从文件名中提取数字
    match = re.search(r'\d+', filename)
    return int(match.group()) if match else 0

# 指定视频帧目录
video_frames_dir = "/data_C/dataset_trackingNet/TEST/frames/"
# 指定注释文件目录
anno_dir = "/data_C/dataset_trackingNet/TEST/anno/"

# 初始化一个空的JSON数据对象
all_json_data = {}

# 遍历视频帧目录下的所有文件夹
for folder_name in sorted(os.listdir(video_frames_dir), key=extract_number_from_filename):
    # 构建完整的视频目录路径和注释文件路径
    video_dir_path = os.path.join(video_frames_dir, folder_name)
    anno_file_path = os.path.join(anno_dir, f"{folder_name}.txt")

    # 检查路径是否为文件夹
    if os.path.isdir(video_dir_path) and os.path.isfile(anno_file_path):
        # 获取文件夹内的所有图片文件名，并按照数字的顺序排列
        img_names = sorted([img_name for img_name in os.listdir(video_dir_path) if img_name.endswith('.jpg')], key=extract_number_from_filename)

        # 读取对应的注释文件，使用逗号分隔解析第一行的四个值
        with open(anno_file_path, 'r') as anno_file:
            first_line = anno_file.readline().strip().split(',')
            init_rect = [float(value) for value in first_line]

        # 创建gt_rect列表，第一个元素与init_rect一样，后面的元素数量与图片数一致，填充为[0, 0, 0, 0]
        gt_rect = [init_rect] + [[0, 0, 0, 0] for _ in range(len(img_names) - 1)]

        # 将文件夹名、图片文件名列表、init_rect和gt_rect添加到总的JSON数据中
        all_json_data[folder_name] = {
            "video_dir": video_dir_path,
            "img_names": [f"{folder_name}/{img_name}" for img_name in img_names],
            "init_rect": init_rect,
            "gt_rect": gt_rect
        }

# 将所有JSON数据保存到一个文件
all_json_file_path = "/data_B/renjie/trackingnet.json"
with open(all_json_file_path, 'w') as all_json_file:
    json.dump(all_json_data, all_json_file, indent=2)

print(f"所有视频的JSON信息已生成并保存到: {all_json_file_path}")
