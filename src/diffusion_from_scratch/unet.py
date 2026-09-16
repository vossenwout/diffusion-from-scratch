from torch import Tensor
from torch.nn import Module, Conv2d, MaxPool2d, ConvTranspose2d, GroupNorm, SiLU
from diffusion_from_scratch.utils import center_crop
import torch

# GroupNorm(num_channels=3, num_groups=8) ddpm paper

# Our 32 × 32 models use four feature map resolutions (32 × 32 to 4 × 4)
# diffusion time, t specified by adding Transformer siusional position embedding
# to each res block
# sine, cosine formulas here: https://arxiv.org/pdf/1706.03762

# risidual network is just skip connection F(x) + x = H(x)
# much easier to learn F(x) = x than the identity directly.
# https://arxiv.org/pdf/1512.03385

# self-attention blocks at the 16 × 16 resolution between the convolutional blocks


class ResBlock(Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.norm = GroupNorm(num_channels=in_channels, num_groups=32)
        self.act = SiLU()
        self.conv_1 = Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=(3, 3),
            padding=1,
        )
        self.conv_2 = Conv2d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=(3, 3),
            padding=1,
        )

    def forward(self, x: Tensor, emb: Tensor) -> Tensor:
        # x: [B, C, H, W]
        # emb: [B, emb_dim]
        h = self.conv_1(self.act(self.norm(x)))
        h = h + emb
        h = self.conv_2(self.act(self.norm(h)))
        return h + x


class NoiseEmbedding(Module):
    def __init__(self, d: int):
        super().__init__()
        if d <= 0:
            raise ValueError("d must be positive")
        self.d = d
        self.register_buffer(
            name="denom",
            tensor=torch.full(size=(self.d,), fill_value=10000).pow(
                (torch.arange(start=0, end=self.d) // 2) * 2 / self.d
            ),
        )
        self.register_buffer(name="idx", tensor=torch.arange(start=0, end=self.d))

    def forward(self, t: Tensor) -> Tensor:
        if t.ndim != 1:
            raise ValueError("t can only have one dimension")
        emb = t[:, None] / self.get_buffer("denom")
        return torch.where(
            self.get_buffer("idx")[None, :] % 2 == 0, emb.sin(), emb.cos()
        )


class Unet(Module):
    def __init__(self, in_channels: int, out_channels: int):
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
        self.conv_output = Conv2d(
            in_channels=64, out_channels=out_channels, kernel_size=(1, 1)
        )

    def forward(self, x: Tensor) -> Tensor:
        # U left side
        x_l1 = self.conv_l_12(self.conv_l_11(x).relu()).relu()
        assert x_l1.shape[2:] == (x.shape[2] - 4, x.shape[3] - 4)
        x_l2 = self.conv_l_22(self.conv_l_21(self.max_pool(x_l1)).relu()).relu()
        x_l3 = self.conv_l_32(self.conv_l_31(self.max_pool(x_l2)).relu()).relu()
        x_l4 = self.conv_l_42(self.conv_l_41(self.max_pool(x_l3)).relu()).relu()

        # U bottom
        x_b = self.conv_b_2(self.conv_b_1(self.max_pool(x_l4)).relu()).relu()

        # U right side
        x_up_4 = self.up_conv_4(x_b)
        x_r4 = self.conv_r_42(
            self.conv_r_41(
                torch.concat(
                    (center_crop(x=x_l4, target_shape=x_up_4.shape[2:]), x_up_4),
                    dim=1,
                )
            ).relu()
        ).relu()

        x_up_3 = self.up_conv_3(x_r4)
        x_r3 = self.conv_r_32(
            self.conv_r_31(
                torch.concat(
                    (center_crop(x=x_l3, target_shape=x_up_3.shape[2:]), x_up_3),
                    dim=1,
                )
            ).relu()
        ).relu()

        x_up_2 = self.up_conv_2(x_r3)
        x_r2 = self.conv_r_22(
            self.conv_r_21(
                torch.concat(
                    (center_crop(x=x_l2, target_shape=x_up_2.shape[2:]), x_up_2),
                    dim=1,
                )
            ).relu()
        ).relu()

        x_up_1 = self.up_conv_1(x_r2)
        x_r1 = self.conv_r_12(
            self.conv_r_11(
                torch.concat(
                    (center_crop(x=x_l1, target_shape=x_up_1.shape[2:]), x_up_1),
                    dim=1,
                )
            ).relu()
        ).relu()

        return self.conv_output(x_r1)
