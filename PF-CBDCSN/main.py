import os
import scipy.io as sio
import numpy as np

root_path = "D:/Pycharm/CRWU/12k Drive End Bearing Fault Data/Normal"
output_path = "drive_end_Ball_all.npy"

de_data = []
segment_length = 1024
stride_length =32

for root, dirs, files in os.walk(root_path):
    for file in files:
        if not file.endswith(".mat"):
            continue
        file_path = os.path.join(root, file)
        mat_data = sio.loadmat(file_path)
        print(f"读取文件: {file}")

        for key, val in mat_data.items():
            if "DE_time" not in key:
                continue
            ts = val.squeeze()
            print(f"  提取 {key}, 长度 {len(ts)}")
            if len(ts) < segment_length:
                print("    序列太短，跳过")
                continue
            n_seg = (len(ts) - segment_length)//stride_length + 1
            print(f"    可切分为 {n_seg} 段")
            for i in range(n_seg):
                start = i*stride_length
                de_data.append(ts[start:start+segment_length])

de_data = np.array(de_data)
np.save(output_path, de_data)
print(f"总共切分出 {len(de_data)} 段驱动端信号，保存在 {output_path}")