import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, random_split
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
import time  # 新增：用于高精度计时
import math
import random
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt

# 加载滚珠轴承震动数据集
data = np.load("drive_end_segments.npy", allow_pickle=True)

# 数据集划分：80% 训练集，20% 测试集
train_size = int(0.8 * len(data))
test_size = len(data) - train_size

torch.manual_seed(42)
train_data, test_data = random_split(data, [train_size, test_size])

# 转换为 NumPy 数组
train_data = np.array([sample for sample in train_data], dtype=np.float32).reshape(-1, 1024)
test_data = np.array([sample for sample in test_data], dtype=np.float32).reshape(-1, 1024)

def normalize_to_zero_to_one(data):
   return np.array([(sample - sample.min()) / (sample.max() - sample.min() + 1e-10) for sample in data], dtype=np.float32)

train_data = normalize_to_zero_to_one(train_data)
test_data = normalize_to_zero_to_one(test_data)
# 打印数据形状确认
print(f"Train data shape: {train_data.shape}")
print(f"Test data shape: {test_data.shape}")

# 转换为 PyTorch 数据集
train_dataset = TensorDataset(torch.tensor(train_data, dtype=torch.float32),
                              torch.tensor(train_data, dtype=torch.float32))
test_dataset = TensorDataset(torch.tensor(test_data, dtype=torch.float32),
                             torch.tensor(test_data, dtype=torch.float32))

# 数据加载器
batch_size = 32
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


# 定义 Swish 激活函数
class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)

class CBAM1D(nn.Module):
    def __init__(self, in_channels, reduction=4):
        super(CBAM1D, self).__init__()
        self.channel_attention = ChannelAttention1D(in_channels, reduction)
        self.spatial_attention = SpatialAttention1D()

    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x

class ChannelAttention1D(nn.Module):
    def __init__(self, in_channels, reduction):
        super(ChannelAttention1D, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.fc1 = nn.Conv1d(in_channels, in_channels // reduction, kernel_size=1, padding=0)
        self.relu = nn.ReLU()
        self.fc2 = nn.Conv1d(in_channels // reduction, in_channels, kernel_size=1, padding=0)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return x * self.sigmoid(out)

class SpatialAttention1D(nn.Module):
    def __init__(self):
        super(SpatialAttention1D, self).__init__()
        self.conv1 = nn.Conv1d(2, 1, kernel_size=5, padding=2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv1(out)
        return x * self.sigmoid(out)

# 编码器的定义双路径卷积块，带有残差连接，每条路径包含4个卷积层
class DualPathConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size1=3, kernel_size2=3, padding1=1, padding2=2, dilation2=2):
        super(DualPathConvBlock, self).__init__()
        self.cbam1 = CBAM1D(32)
        # 第一条路径（3x3卷积）
        self.path1 = nn.Sequential(
            nn.Conv1d(in_channels, 16, kernel_size=kernel_size1, padding=padding1),
            Swish(),
            nn.Conv1d(16, 32, kernel_size=kernel_size1, padding=padding1),
            Swish(),
            self.cbam1,
            nn.Conv1d(32, 16, kernel_size=kernel_size1, padding=padding1),
            Swish(),
            nn.Conv1d(16, out_channels, kernel_size=kernel_size1, padding=padding1),
            Swish()
        )
        self.cbam2 = CBAM1D(32)
        # 第二条路径（3x3卷积 + 空洞卷积，确保感受野为5x5）
        self.path2 = nn.Sequential(
            # 使用空洞卷积（dilation=2），3x3卷积核，padding适配扩张
            nn.Conv1d(in_channels, 16, kernel_size=kernel_size2, padding=padding2, dilation=dilation2),
            Swish(),
            nn.Conv1d(16, 32, kernel_size=kernel_size2, padding=padding2, dilation=dilation2),
            Swish(),
            self.cbam2,
            nn.Conv1d(32, 16, kernel_size=kernel_size2, padding=padding2, dilation=dilation2),
            Swish(),
            nn.Conv1d(16, out_channels, kernel_size=kernel_size2, padding=padding2, dilation=dilation2),
            Swish()
        )

    def forward(self, x):
        #两条路径并行计算
        out1 = self.path1(x)
        out2 = self.path2(x)
        # 残差连接：将输入与卷积输出相加
        out = out1 + out2 + x  # 残差连接
        return out


# 非线性量化深度压缩感知模型 - 编码器（双路径卷积结构）
class Encoder(nn.Module):
    def __init__(self, input_dim, compressed_dim):
        super(Encoder, self).__init__()
        self.conv1 = DualPathConvBlock(1, 1)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(input_dim, compressed_dim)

    def forward(self, x):
        x = self.conv1(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x

# 解码器定义双路径卷积块
class DualPathConvBlockD(nn.Module):
    def __init__(self, in_channels, out_channels,kernel_size1=3, dilation2=2):
        super(DualPathConvBlockD, self).__init__()
        self.cbam3 = CBAM1D(64)
        # 第一条路径
        self.path1 = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=kernel_size1, padding=2,dilation=dilation2),
            Swish(),
            nn.Conv1d(32, 64, kernel_size=7, padding=((7 - 1) * 2) // 2, dilation=2),
            Swish(),
            self.cbam3,  # 在这里直接添加 cbam 块
            nn.Conv1d(64, 32, kernel_size=7, padding=((7 - 1) * 2) // 2, dilation=2),
            Swish(),
            nn.Conv1d(32, out_channels, kernel_size=kernel_size1, padding=2,dilation=dilation2),
            Swish()
        )

        self.cbam4 = CBAM1D(64)
        # 第二条路径（3x3卷积）
        self.path2 = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=kernel_size1, padding=1),
            Swish(),
            nn.Conv1d(32, 64, kernel_size=kernel_size1, padding=1),
            Swish(),
            self.cbam4,
            nn.Conv1d(64, 32, kernel_size=kernel_size1, padding=1),
            Swish(),
            nn.Conv1d(32, out_channels, kernel_size=kernel_size1, padding=1),
            Swish()
        )

    def forward(self, x):
        out1 = self.path1(x)
        out2 = self.path2(x)
        out = out1 + out2 + x
        return out

# 非线性量化深度压缩感知模型 - 解码器（双路径卷积结构）
class Decoder(nn.Module):
    def __init__(self, compressed_dim, output_dim):
        super(Decoder, self).__init__()

        self.cbam = CBAM1D(32)

        self.fc = nn.Linear(compressed_dim,1*1024)

        self.conv1 = nn.Conv1d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(32, 2, kernel_size=3, padding=1)
        self.swish = Swish()

        self.path1 = DualPathConvBlockD(2, 2)

        self.path2 = DualPathConvBlockD(2, 2)

        self.path3 = DualPathConvBlockD(2, 2)

        self.final_conv = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=3, padding=1),  # 双路径合并后进入单路径
            #nn.BatchNorm2d(8),
            self.swish,
            self.cbam,  # 在这里直接添加 cbam 块
            nn.Conv1d(32, 16, kernel_size=3, padding=2,dilation=2),  # 双路径合并后进入单路径
            # nn.BatchNorm2d(16),
            self.swish,
            nn.Conv1d(16, 2, kernel_size=3, padding=1),
            #nn.BatchNorm2d(2),
            self.swish,
            nn.Conv1d(2, 1, kernel_size=1)
        )
        self.flatten = nn.Flatten()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        # 解压缩过程
        x = self.fc(x)
        x = x.view(-1, 1, 1024)  # 这里确保 x 形状正确

        # 经过两个3x3卷积层，每个卷积层后都有Swish激活函数
        x = self.conv1(x)
        x = self.swish(x)
        x = self.cbam(x)
        x = self.conv2(x)
        x = self.swish(x)

        # 经过多块双路径卷积结构
        x1 = self.path1(x)
        x2 = self.path2(x1)
        x3 = self.path3(x2)

        # 单路径结构
        x = self.final_conv(x3)
        x = self.sigmoid(x)
        x = self.flatten(x)
        return x.view(-1, 1024)



# 非线性量化深度压缩感知网络（NL-QDCS-Net）
class NLQDCSNet(nn.Module):
    def __init__(self, input_dim, compressed_dim, output_dim):
        super(NLQDCSNet, self).__init__()
        self.encoder = Encoder(input_dim, compressed_dim)
        self.decoder = Decoder(compressed_dim, output_dim)

    def forward(self, x):
        compressed = self.encoder(x)
        reconstructed = self.decoder(compressed)
        return compressed, reconstructed

def pcc_loss(x, y):
    mean_x = torch.mean(x, dim=1, keepdim=True)
    mean_y = torch.mean(y, dim=1, keepdim=True)
    numerator = torch.sum((x - mean_x) * (y - mean_y), dim=1)
    denominator = torch.sqrt(torch.sum((x - mean_x) ** 2, dim=1) * torch.sum((y - mean_y) ** 2, dim=1))
    pcc = numerator / (denominator + 1e-10)  # 防止除零
    return torch.mean(1 - pcc)

# 优化后的 FFT2（频域 + 相位）损失函数
def fft2_loss_optimized(x, y, use_phase=True, use_log_mag=False):
    """
    x, y: [batch_size, signal_length]
    use_phase: 是否使用相位损失
    use_log_mag: 是否使用对数频谱损失
    """
    # 计算频谱
    X = torch.fft.fft(x)
    Y = torch.fft.fft(y)

    # 幅度谱
    mag_X = torch.abs(X)
    mag_Y = torch.abs(Y)

    # 归一化幅度（防止数值爆炸）
    mag_X = mag_X / (torch.norm(mag_X, dim=-1, keepdim=True) + 1e-8)
    mag_Y = mag_Y / (torch.norm(mag_Y, dim=-1, keepdim=True) + 1e-8)

    # 使用对数幅度谱（更稳定）
    if use_log_mag:
        mag_X = torch.log1p(mag_X)
        mag_Y = torch.log1p(mag_Y)

    mag_loss = torch.mean((mag_X - mag_Y) ** 2)

    # 相位谱
    if use_phase:
        phase_X = torch.angle(X)
        phase_Y = torch.angle(Y)
        phase_loss = torch.mean((phase_X - phase_Y) ** 2)
    else:
        phase_loss = 0.0

    return mag_loss + phase_loss

class CombinedLoss(nn.Module):
    def __init__(self, mse_weight=1.0, pcc_weight=0.7,fft_weight=0.9, use_phase=True, use_log_mag=False):
        super(CombinedLoss, self).__init__()
        self.mse_weight = mse_weight
        self.pcc_weight = pcc_weight
        self.fft_weight = fft_weight
        self.use_phase = use_phase
        self.use_log_mag = use_log_mag
        self.mse_loss = nn.MSELoss()

    def forward(self, x, y):
        mse = self.mse_loss(x, y)
        pcc = pcc_loss(x, y)
        # 频域损失（默认开启相位 & 幅度归一化）
        fft_loss = fft2_loss_optimized(x, y, use_phase=self.use_phase, use_log_mag=self.use_log_mag)
        # 综合损失函数
        total_loss = (self.mse_weight * mse) + (self.pcc_weight * pcc) +(self.fft_weight * fft_loss)
        return total_loss

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
input_dim = 1024  # 输入信号长度
compressed_dim = 512 # 压缩到1/4
output_dim = 1024  # 输出信号长度

model = NLQDCSNet(input_dim, compressed_dim, output_dim).to(device)

criterion = CombinedLoss(
    mse_weight=1.0,
    pcc_weight=0.7,
    fft_weight=0.9,
    use_phase=False,
    use_log_mag=True
)

optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = StepLR(optimizer, step_size=125, gamma=0.1)

# 计算 SNR
def calculate_snr(original, reconstructed):
    signal_power = torch.sum(original ** 2)
    noise_power = torch.sum((original - reconstructed) ** 2)
    snr = 10 * torch.log10(signal_power / noise_power)
    return snr.item()

# 训练过程
epochs = 500
train_losses = []

for epoch in range(epochs):
    model.train()
    train_loss = 0
    for signals, targets in train_loader:
        signals, targets = signals.to(device), targets.to(device)
        optimizer.zero_grad()
        signals = signals.unsqueeze(1)
        _, reconstructed = model(signals)
        loss = criterion(reconstructed, targets)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    # 计算平均训练损失并记录
    avg_train_loss = train_loss / len(train_loader)
    train_losses.append(avg_train_loss)
    print(f"Epoch [{epoch + 1}/{epochs}], Train Loss: {avg_train_loss:.6f}")
    scheduler.step()

plt.figure(figsize=(10, 5))
plt.plot(range(1, epochs + 1), train_losses, label="Train Loss (MSE)")
plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.title("Training Loss (MSE) vs. Epoch")
plt.legend()
plt.grid()
plt.savefig("0.5_WUloss_CBAM1D_yiwei pf-DCSNet_mse_loss_curve.png", dpi=300, bbox_inches="tight")
plt.show()


model.eval()
mse_total = 0
psnr_total = 0
ssim_total = 0
snr_total = 0
total_comp_time  = 0.0
total_recon_time = 0.0

with torch.no_grad():
    for signals, targets in test_loader:
        signals, targets = signals.to(device), targets.to(device)
        signals = signals.unsqueeze(1)

        if device.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        compressed = model.encoder(signals)  # (B, compressed_dim)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        batch_comp_time = t1 - t0
        total_comp_time += batch_comp_time

        if device.type == 'cuda':
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        reconstructed = model.decoder(compressed)  # (B, 1024)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t3 = time.perf_counter()
        batch_recon_time = t3 - t2
        total_recon_time += batch_recon_time

        # MSE
        mse = ((targets - reconstructed) ** 2).mean().item()
        mse_total += mse

        psnr = 20 * math.log10(1.0 / (math.sqrt(mse) + 1e-10)) if mse > 0 else float('inf')
        psnr_total += psnr

        # SSIM、SNR: 需逐样本累加
        rec_np = reconstructed.cpu().numpy()  # (B,1024)
        targ_np = targets.cpu().numpy()  # (B,1024)
        for i in range(rec_np.shape[0]):
            ssim_total += ssim(targ_np[i], rec_np[i], data_range=1.0)
            # 计算 SNR 时必须把 NumPy → Tensor，再送入 calculate_snr
            orig_ten = torch.from_numpy(targ_np[i]).to(device)
            rec_ten = torch.from_numpy(rec_np[i]).to(device)
            snr_val = calculate_snr(orig_ten, rec_ten)
            snr_total += snr_val

# 计算并打印测试集上的平均指标
num_test_samples = len(test_loader.dataset)
num_batches      = len(test_loader)
avg_mse = mse_total / len(test_loader)
avg_psnr = psnr_total / len(test_loader)
avg_ssim = ssim_total / num_test_samples
avg_snr = snr_total / num_test_samples

avg_comp_time_per_sample  = total_comp_time  / num_test_samples
avg_recon_time_per_sample = total_recon_time / num_test_samples

print(f"Test Set Results after Training:")
print(f"Average MSE: {avg_mse:.6f}")
print(f"Average PSNR: {avg_psnr:.6f}")
print(f"Average SSIM: {avg_ssim:.6f}")
print(f"Average SNR: {avg_snr:.6f}")
print(f"Average compression time per sample:  {avg_comp_time_per_sample:.6f} s")
print(f"Average reconstruction time per sample: {avg_recon_time_per_sample:.6f} s")

# 绘制评估指标图
metrics = ["MSE", "PSNR", "SSIM", "SNR"]
values  = [avg_mse, avg_psnr, avg_ssim, avg_snr]

plt.figure(figsize=(8, 5))
plt.bar(metrics, values, color="blue")
plt.xlabel("Metrics")
plt.ylabel("Value")
plt.title("Evaluation Metrics on Test Set")
plt.savefig("0.5_WUloss_CBAM1D_yiwei pf-DCSNet_Evaluation_example.png", dpi=300, bbox_inches="tight")
plt.show()

# --------- 可视化重建信号 ---------
with torch.no_grad():
    for batch_signals, batch_targets in test_loader:
        batch_signals = batch_signals.to(device)
        batch_targets = batch_targets.to(device)

        inputs = batch_signals.unsqueeze(1)
        _, reconstructed = model(inputs)

        orig_np = batch_targets.cpu().numpy()
        rec_np  = reconstructed.cpu().numpy()

        idx = random.randint(0, orig_np.shape[0] - 1)
        plt.figure(figsize=(10, 5))
        plt.plot(orig_np[idx], label="Original Signal")
        plt.plot(rec_np[idx],  linestyle="--", label="Reconstructed Signal")
        plt.legend()
        plt.title("Signal Reconstruction")
        plt.savefig("0.5_WUloss_CBAM1D_yiwei pf-DCSNet_reconstructed_example.png", dpi=300, bbox_inches="tight")
        plt.show()
        break
