from __future__ import division
import torch



class Trainer(object):
    def __init__(self,train_loader,test_loader, model, opt):
        self.args = opt
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.model = model
        self.criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([120.0]).cuda())  # 替换binary_cross_entropy
        # self.criterion = torch.nn.functional.binary_cross_entropy
        self.optimizer = torch.optim.Adam(lr=0.00002, params=model.parameters())
        self.epochs = 400
        self.model.cuda()



    def train_model(self):
        def dice_loss(pred, target, smooth=1e-6):
            intersection = (pred * target).sum()
            return 1 - (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)


        for epoch in range(self.epochs):
            losses = []
            metrics_mse = []
            metrics_iou = []
            metrics_pixelerror = []
            for i, (img, mask) in enumerate(self.train_loader):
                img, mask = img.cuda(), mask.float().cuda()

                self.optimizer.zero_grad()
                output = self.model(img)

                import cv2
                # print(f"gt.shape {mask.detach().cpu().numpy().shape}")
                # print(f"gt.max: {mask.max()}, gt.min: {mask.min()}, gt.sum: {mask.sum()/5}")
                # print(f"output shape: {output.detach().cpu().numpy().shape}")
                # print(f"output.max: {output.max()}, output.min: {output.min()}")
                cv2.imwrite('gt.png', mask[0].permute(1,2,0).detach().cpu().numpy()*255)
                cv2.imwrite('predict.png', output[0].permute(1,2,0).detach().cpu().numpy()*255)
                # loss = self.criterion(output, mask) + dice_loss(output, mask, smooth=1e-6)
                loss = self.criterion(output, mask)
                loss.backward()
                self.optimizer.step()
                losses.append(loss.item())
                if i % 10 == 0:
                    print(f'setp{i}---train_loss, ', loss.item())


            # # 如果需要一边训练，一边在验证集上做测试，需要把 eval 和 training 耦合在一起
            with torch.no_grad():
                self.model.eval()
                for i, (img, mask) in enumerate(self.test_loader):
                    img, mask = img.cuda(), mask.float().cuda()
                    output = self.model(img)*255
                    mse = torch.nn.functional.mse_loss(output, mask)                    
                    metrics_mse.append(mse.item())

                    import cv2
                    # print(f"output.shape: {output.shape}, mask.shape: {mask.shape}")
                    cv2.imwrite('predict.png', output[0].permute(1, 2, 0).cpu().numpy()*255)
                    cv2.imwrite('gt.png', mask[0].permute(1, 2, 0).cpu().numpy()*255*255)


                    # 计算output和mask的交并比（IoU），保留四位小数，还要计算pixelerror
                    # output和mask都是BCHW
                    pred = (output > 0.5).float()
                    mask_bin = (mask > 0.5).float()

                    intersection = (pred * mask_bin).sum(dim=[1,2,3])
                    union = ((pred + mask_bin) > 0).float().sum(dim=[1,2,3])
                    # 加1e-6防止除零
                    iou = (intersection / (union + 1e-6)).mean().item()
                    iou = round(iou, 8)
                    metrics_iou.append(iou)

                    # pixel error: 单像素的预测错误率（0-1）
                    pixel_diff = (pred != mask_bin).float()
                    pixel_error = pixel_diff.mean().item()
                    pixel_error = round(pixel_error, 8)
                    self.model.train()
                    metrics_pixelerror.append(pixel_error)

            log_message = f'epoch{epoch}------train_loss:{sum(losses) / len(losses)}\n' +\
                          f'\033[31mepoch{epoch}--------val_mse:{sum(metrics_mse) / len(metrics_mse)} |\
                        val_iou:{sum(metrics_iou)/len(metrics_iou):.4f} |\
                        pixel_error:{sum(metrics_pixelerror)/len(metrics_pixelerror):.4f}\033[0m'
            # log_message = f'epoch{epoch}------train_loss:{sum(losses) / len(losses)}\n'
            print(log_message) # 打印训练 loss 到日志文件
            with open('training.log', 'a') as f:
                f.write(log_message + '\n')
            if epoch % 10 == 0:
                torch.save(self.model, f'unet-{epoch}.pth.tar')

        torch.save(self.model, f'Unet-epochs{self.epochs}.pth')


