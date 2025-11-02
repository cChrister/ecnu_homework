
from dataset import *
from model.net import *
from model.training import *
import configs.config_loader as cfg_loader



if __name__ == '__main__':

    args = cfg_loader.get_config()


    dataset = MyDataset('data/val/img', 'data/val/gt')
    dataset_test = MyDataset('data/train/img', 'data/train/gt')
    dataloader = DataLoader(dataset=dataset, batch_size=5, shuffle=True)
    dataloader_test = DataLoader(dataset=dataset_test, batch_size=4, shuffle=True)

    model = UNet(in_channels=1, out_channels=1)

    print("\033[31mStatring Training\033[0m")
    trainer = Trainer(dataloader, dataloader_test, model, args)
    trainer.train_model()
    print("\033[31m#Training Ending\033[0m")