import numpy as np
import torch
from torch.utils.data import Dataset


# ---------------------------------------------------------
#  工具：wrap 相位差到 [-pi, pi)
# ---------------------------------------------------------
def wrap_to_pi(x: np.ndarray) -> np.ndarray:
    """
    将任意角度（弧度）wrap到 [-pi, pi)
    """
    return (x + np.pi) % (2 * np.pi) - np.pi


# ---------------------------------------------------------
#  核心转换函数：单样本 IQ -> (Amp, ΔPhase/π)
# ---------------------------------------------------------
def iq_to_ap_dphase(iq_data: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    将 IQ 信号转换为 2 通道 AP:
      - Channel 0: Amplitude
      - Channel 1: ΔPhase / π  (∈ [-1, 1))

    输入:
      iq_data: [2, T] (I, Q)
    输出:
      ap_data: [2, T] float32
    """
    # iq_data shape: [2, T]
    I = iq_data[0].astype(np.float32)
    Q = iq_data[1].astype(np.float32)

    # 1) Amplitude
    amp = np.sqrt(I * I + Q * Q + eps)  # [T]

    # 2) Phase ∈ [-pi, pi]
    phase = np.arctan2(Q, I + eps)      # [T]

    # 3) ΔPhase(t) = wrap(Phase(t) - Phase(t-1))
    dphase = np.empty_like(phase, dtype=np.float32)
    dphase[0] = 0.0
    dphase[1:] = wrap_to_pi(phase[1:] - phase[:-1]).astype(np.float32)

    # 4) 归一化到 [-1, 1)
    dphase = dphase / np.pi

    # 5) stack -> [2, T]
    ap_data = np.stack([amp, dphase], axis=0).astype(np.float32)
    return ap_data


# ---------------------------------------------------------
#  Dataset 类定义（IQ + AP 双输入）
# ---------------------------------------------------------
class RMLAPDataset(Dataset):
    def __init__(self, data, labels, snr):
        """
        data:   [N, 2, T]  原始 IQ 数据
        labels: [N,]         标签
        snr:    [N,]         信噪比
        """
        self.data = data
        self.labels = labels
        self.snr = snr

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        # 1) 原始 IQ [2, T]
        iq_sample = self.data[index].astype(np.float32)

        # 2) AP = [Amp, ΔPhase/π] -> [2, T]
        ap_sample = iq_to_ap_dphase(iq_sample)

        # 3) to Tensor
        x_iq = torch.from_numpy(iq_sample)          # [2, T]
        x_ap = torch.from_numpy(ap_sample)          # [2, T]
        y = torch.tensor(self.labels[index]).long()
        snr = int(self.snr[index])                   # ✅ 强制 int

        return x_iq, x_ap, snr, y


# ---------------------------------------------------------
#  训练脚本兼容别名
# ---------------------------------------------------------
RMLgeneralAP = RMLAPDataset
RMLvalAP     = RMLAPDataset
RMLtestAP    = RMLAPDataset
