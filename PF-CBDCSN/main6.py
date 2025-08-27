import glob
import scipy.io as sio
import numpy as np
from scipy.signal import butter, filtfilt
import matplotlib.pyplot as plt
import os

def load_vibration_signal(mat_path):
    """从 .mat 文件中提取 vibration_1 信号"""
    mat = sio.loadmat(mat_path)
    # 找到最后一个 key（通常是数据结构）
    key = [k for k in mat.keys() if not k.startswith("__")][-1]
    data_struct = mat[key]
    y_field = data_struct[0, 0]['Y'][0]

    for entry in y_field:
        name = entry[0][0]
        if name == 'vibration_1':
            signal = entry[2].squeeze()
            print(f"✅ {os.path.basename(mat_path)} 振动信号提取成功，长度：{len(signal)}")
            return signal
    raise ValueError(f"❌ 在 {mat_path} 中没有找到 'vibration_1' 信号")


def bandpass_filter(signal, lowcut, highcut, fs, order=5):
    """带通滤波器，去除信号中的噪声"""
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, signal)


def split_signal(signal, window_size=1024, stride=64):
    """按滑窗划分信号"""
    segments = []
    for i in range(0, len(signal) - window_size + 1, stride):
        segments.append(signal[i:i + window_size])
    return np.array(segments)


def plot_random_signal(all_segments, original_signal, filtered_signal):
    """随机选择一个信号片段，展示处理效果"""
    random_index = np.random.randint(0, len(all_segments))
    sample = all_segments[random_index]

    # 绘制原始信号、滤波后信号和片段的对比图
    plt.figure(figsize=(10, 6))

    plt.subplot(3, 1, 1)
    plt.plot(original_signal)
    plt.title("Original Signal")

    plt.subplot(3, 1, 2)
    plt.plot(filtered_signal)
    plt.title("Filtered Signal")

    plt.subplot(3, 1, 3)
    plt.plot(sample)
    plt.title(f"Random Signal Segment (Index {random_index})")

    plt.tight_layout()
    plt.show()


def main():
    data_dir = r"D:\shujuji\K001 (1)\K001"
    # 使用更精确的模式选择特定的文件
    pattern = "N09_M07_F10_K001_[1-9].mat"  # 匹配从 1 到 8 的文件
    mat_paths = glob.glob(os.path.join(data_dir, pattern))

    all_segments = []
    fs = 64000  # 采样频率为 64kHz
    lowcut = 20  # 低频截止为 20Hz
    highcut = 16000  # 高频截止为 16KHz

    # 加载选定的文件
    for path in mat_paths:
        sig = load_vibration_signal(path)

        # 进行带通滤波处理
        filtered_signal = bandpass_filter(sig, lowcut, highcut, fs)

        # 将滤波后的信号进行滑窗分割
        seg = split_signal(filtered_signal, window_size=1024, stride=64)

        all_segments.append(seg)

    # 合并所有文件的片段
    all_segments = np.vstack(all_segments)
    print(f"✅ 总共读取 {len(mat_paths)} 个文件，生成 {all_segments.shape[0]} 个样本")

    # 保存
    save_path = "segments_K001_N09_M07_F10_filtered.npy"
    np.save(save_path, all_segments)
    print(f"💾 已保存到：{save_path}")

    # 随机选择一段信号并进行展示
    plot_random_signal(all_segments, sig, filtered_signal)


if __name__ == "__main__":
    main()