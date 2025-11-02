import torch
import torchvision
from torch.utils.data import Dataset, random_split, DataLoader
import os
from PIL import Image
from torchvision import transforms
import numpy as np

# 图像形状为 (512, 512)
class MyDataset(Dataset):
    # __init__和__getitem__函数继承了PyTorch的Dataset类
    # 根据数据集任务的需求，重写（override）了Dataset基类中的这两个方法。
    # 这样PyTorch的DataLoader等组件才能按照你的数据格式正确读取和处理样本。
    
    def __init__(self, img_dir, mask_dir):
        """
        初始化数据集
        
        参数:
            img_dir (str): 图像文件所在的目录路径
            mask_dir (str): 掩码（ground truth）文件所在的目录路径
        
        功能说明:
            1. 保存图像和掩码的目录路径
            2. 获取所有图像文件名列表
            3. 设置数据增强的变换操作（随机水平翻转、随机旋转、转换为张量）
        """
        self.img_dir = img_dir      # 存储图像目录路径
        self.mask_dir = mask_dir    # 存储掩码目录路径
        self.img_files = os.listdir(img_dir)  # 获取图像目录下所有文件名列表，不保证顺序排序
        print(f"img_files index0: {self.img_files[0]}")
        self.mask_files = self.img_files      # 掩码文件名与图像文件名相同
        
        # 定义数据增强和预处理变换
        self.transform = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(p=0.2),  # 随机水平翻转，概率为50%
                transforms.RandomRotation(30),            # 随机旋转，角度范围为±30度
                # ToTensor做了三件事：
                # (1) 将PIL图像或numpy.ndarray转换为PyTorch的FloatTensor类型；
                # (2) 将(H,W,C)的图像转为(C,H,W)的张量（channel置前）；
                # (3) 同时将像素值归一化到[0,1]（原uint8[0,255]除以255.0）
                transforms.ToTensor()              
            ]
        )

    def __getitem__(self, index):
        """
        根据索引获取数据集中的一个样本（图像和对应的掩码）
        
        参数:
            index (int): 样本的索引，范围从0到数据集长度-1
        
        返回:
            tuple: (img, mask) - 返回处理后的图像张量和掩码张量
        
        功能说明:
            1. 根据索引构建图像和掩码的完整文件路径
            2. 使用PIL打开图像和掩码
            3. 使用相同的随机种子确保图像和掩码应用相同的随机变换（保持对齐）
            4. 对图像和掩码应用相同的变换操作
            5. 将掩码值乘以255（因为ToTensor会将值归一化到[0,1]，这里恢复原值范围）
        """
        # 构建图像和掩码的完整文件路径
        img_path = os.path.join(self.img_dir, self.img_files[index])
        mask_path = os.path.join(self.mask_dir, self.img_files[index])
        # print(f"img_path: {img_path}, mask_path: {mask_path}")
        
        # 使用PIL打开图像和掩码文件
        img_, mask_ = Image.open(img_path), Image.open(mask_path)

        # 将PIL Image转换为numpy数组以便获取形状和数值范围
        # img_np = np.array(img_)
        # mask_np = np.array(mask_)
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



if __name__ == '__main__':
    dataset = MyDataset('./data/train/img', './data/train/gt')
    img, mask =dataset[4] # 调用 __getitem__ 函数
    print(f"img.shape:{img.shape}, img.min:{img.min()}, img.max:{img.max()}")
    print(f"mask.shape:{mask.shape}, mask.min:{mask.min()}, mask.max:{mask.max()}")

    import cv2
    cv2.imwrite('img.png', img.permute(1, 2, 0).numpy()*255)
    cv2.imwrite('mask.png', mask.permute(1, 2, 0).numpy()*255)
