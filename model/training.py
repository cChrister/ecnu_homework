from __future__ import division
import torch



class Trainer(object):
    def __init__(self,train_loader,test_loader, model, opt):
        self.args = opt
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.model = model
        self.criterion = torch.nn.functional.binary_cross_entropy
        self.optimizer = torch.optim.Adam(lr=0.003, params=model.parameters())
        self.epochs = 200
        self.model.cuda()



    def train_model(self):
        for epoch in range(self.epochs):
            losses = []
            val_losses = []
            for i, (img, mask) in enumerate(self.train_loader):
                img, mask = img.cuda(), mask.float().cuda()

                self.optimizer.zero_grad()
                output = self.model(img)
                loss = self.criterion(output, mask)
                loss.backward()
                self.optimizer.step()
                losses.append(loss.item())
                # if i % 10 == 0:
                print(f'setp{i}---train_loss, ', loss.item())


            # # 如果需要一边训练，一边在验证集上做测试，需要把 eval 和 training 耦合在一起
            # with torch.no_grad():
            #     self.model.eval()
            #     for i, (img, mask) in enumerate(self.test_loader):
            #         img, mask = img.cuda(), mask.float().cuda()
            #         output = self.model(img)
            #         mse = torch.nn.functional.mse_loss(output, mask)
            #         val_losses.append(mse.item())
            #     self.model.train()

            # log_message = f'epoch{epoch}------train_loss:{sum(losses) / len(losses)}\n' +\
            #               f'\033[31mepoch{epoch}--------val_loss:{sum(val_losses) / len(val_losses)}\033[0m'
            log_message = f'epoch{epoch}------train_loss:{sum(losses) / len(losses)}\n'
            print(log_message) # 打印训练 loss 到日志文件
            with open('training.log', 'a') as f:
                f.write(log_message + '\n')
            if epoch % 10 == 0:
                torch.save(self.model, f'unet-{epoch}.pth.tar')

        torch.save(self.model, f'Unet-epochs{self.epochs}.pth')


