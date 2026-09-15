from torch import Tensor
from torch.nn import Module, Conv2d, ReLU, MaxPool2d, ConvTranspose2d
from utils import center_crop
import torch


class Unet(Module):
    def __init__(self, in_channels: int):
        super().__init__()
        # U left side
        self.conv_l_11 = Conv2d(
            in_channels=in_channels, out_channels=64, kernel_size=(3, 3)
        )
        self.conv_l_12 = Conv2d(in_channels=64, out_channels=64, kernel_size=(3, 3))
        self.conv_l_21 = Conv2d(in_channels=64, out_channels=128, kernel_size=(3, 3))
        self.conv_l_22 = Conv2d(in_channels=128, out_channels=128, kernel_size=(3, 3))
        self.conv_l_31 = Conv2d(in_channels=128, out_channels=256, kernel_size=(3, 3))
        self.conv_l_32 = Conv2d(in_channels=256, out_channels=256, kernel_size=(3, 3))
        self.conv_l_41 = Conv2d(in_channels=256, out_channels=512, kernel_size=(3, 3))
        self.conv_l_42 = Conv2d(in_channels=512, out_channels=512, kernel_size=(3, 3))
        self.max_pool = MaxPool2d(kernel_size=(2, 2), stride=2)
        # U bottom
        self.conv_b_1 = Conv2d(in_channels=512, out_channels=1024, kernel_size=(3, 3))
        self.conv_b_2 = Conv2d(in_channels=1024, out_channels=1024, kernel_size=(3, 3))
        # U right side
        self.up_conv_4 = ConvTranspose2d(
            in_channels=1024, out_channels=512, kernel_size=(2, 2), stride=2
        )
        self.conv_r_41 = Conv2d(in_channels=1024, out_channels=512, kernel_size=(3, 3))
        self.conv_r_42 = Conv2d(in_channels=512, out_channels=512, kernel_size=(3, 3))
        self.up_conv_3 = ConvTranspose2d(
            in_channels=512, out_channels=256, kernel_size=(2, 2), stride=2
        )
        self.conv_r_31 = Conv2d(in_channels=512, out_channels=256, kernel_size=(3, 3))
        self.conv_r_32 = Conv2d(in_channels=256, out_channels=256, kernel_size=(3, 3))
        self.up_conv_2 = ConvTranspose2d(
            in_channels=256, out_channels=128, kernel_size=(2, 2), stride=2
        )
        self.conv_r_21 = Conv2d(in_channels=256, out_channels=128, kernel_size=(3, 3))
        self.conv_r_22 = Conv2d(in_channels=128, out_channels=128, kernel_size=(3, 3))
        self.up_conv_1 = ConvTranspose2d(
            in_channels=128, out_channels=64, kernel_size=(2, 2), stride=2
        )
        self.conv_r_11 = Conv2d(in_channels=128, out_channels=64, kernel_size=(3, 3))
        self.conv_r_12 = Conv2d(in_channels=64, out_channels=64, kernel_size=(3, 3))
        self.conv_output = Conv2d(in_channels=64, out_channels=2, kernel_size=(1, 1))

    def forward(self, x: Tensor) -> Tensor:
        # U left side
        x_l1 = self.conv_l_12(self.conv_l_11(x).relu()).relu()
        x_l2 = self.conv_l_22(self.conv_l_21(self.max_pool(x_l1)).relu()).relu()
        x_l3 = self.conv_l_32(self.conv_l_31(self.max_pool(x_l2)).relu()).relu()
        x_l4 = self.conv_l_42(self.conv_l_41(self.max_pool(x_l3)).relu()).relu()
        # U bottom
        x_b = self.conv_b_2(self.conv_b_1(self.max_pool(x_l4)).relu()).relu()
        # U right side

        return x
