import torch
import torchvision
from torch.utils.data import Dataset, random_split, DataLoader
import os
from PIL import Image
from torchvision import transforms
import numpy as np

# 图像形状为 (512, 512)
class MyDataset(Dataset):

    
    def __init__(self, img_dir, mask_dir):
        self.img_dir = img_dir      # 存储图像目录路径
        self.mask_dir = mask_dir    # 存储掩码目录路径
        self.img_files = os.listdir(img_dir)  # 获取图像目录下所有文件名列表，不保证顺序排序
        print(f"img_files index0: {self.img_files[0]}")
        self.mask_files = self.img_files      # 掩码文件名与图像文件名相同
        self.transform = transforms.Compose([transforms.ToTensor()]
        )

    def __getitem__(self, index):

        # 构建图像和掩码的完整文件路径
        img_path = os.path.join(self.img_dir, self.img_files[index])
        mask_path = os.path.join(self.mask_dir, self.img_files[index])
        # print(f"img_path: {img_path}, mask_path: {mask_path}")
        
        # 使用PIL打开图像和掩码文件
        img_, mask_ = Image.open(img_path), Image.open(mask_path)

        # 将PIL Image转换为numpy数组以便获取形状和数值范围
        img_np = np.array(img_)
        mask_np = np.array(mask_)
        # print(f"img.shape: {img_np.shape}, img.min: {img_np.min()}, img.max: {img_np.max()}")
        # print(f"mask.shape: {mask_np.shape}, mask.min: {mask_np.min()}, mask.max: {mask_np.max()}")
        
        # 设置随机种子，确保图像和掩码应用相同的随机变换（如翻转、旋转）
        # 这对于图像分割任务至关重要，因为变换必须同步应用到图像和掩码上
        seed = torch.random.seed()           # 获取当前随机种子
        torch.random.manual_seed(seed)       # 设置随机种子
        img = self.transform(img_)           # 对图像应用变换
        
        torch.random.manual_seed(seed)       # 重新设置相同的随机种子
        mask = self.transform(mask_)         # 对掩码应用相同的变换
        
        # 将掩码值乘以255，恢复原始像素值范围（因为ToTensor会将值归一化到[0,1]）
        mask *= 255.

        return img, mask

    def __len__(self):
        """
        返回数据集的长度（样本数量）
        
        返回:
            int: 数据集中样本的总数
        """
        return len(self.img_files)
