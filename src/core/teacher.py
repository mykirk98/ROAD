from torch import nn



def get_pdn_small(out_channels=384, padding=False):
    if padding == True:
        pad_mult = 1
    else:
        pad_mult = 0

    model = nn.Sequential(
        # Conv-1
        nn.Conv2d(in_channels=3, out_channels=128, kernel_size=4, padding=3 * pad_mult),
        nn.ReLU(inplace=True),
        # AvgPool-1
        nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult),
        # Conv-2
        nn.Conv2d(in_channels=128, out_channels=256, kernel_size=4, padding=3 * pad_mult),
        nn.ReLU(inplace=True),
        # AvgPool-2
        nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult),
        # Conv-3
        nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, padding=1 * pad_mult),
        nn.ReLU(inplace=True),
        # Conv-4
        nn.Conv2d(in_channels=256, out_channels=out_channels, kernel_size=4)
    )
    
    return model

#TODO: pdn_small에서 kernel_size=3으로 변경하고, padding도 변경하여 새로운 모델 생성. 단, 입력, 출력 크기는 동일하게 유지 필요

def get_pdn_medium(out_channels=384, padding=False):
    if padding == True:
        pad_mult = 1
    else:
        pad_mult = 0
        
    model = nn.Sequential(
        # Conv-1
        nn.Conv2d(in_channels=3, out_channels=256, kernel_size=4, padding=3 * pad_mult),
        nn.ReLU(inplace=True),
        # AvgPool-1
        nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult),
        # Conv-2
        nn.Conv2d(in_channels=256, out_channels=512, kernel_size=4, padding=3 * pad_mult),
        nn.ReLU(inplace=True),
        # AvgPool-2
        nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult),
        # Conv-3
        nn.Conv2d(in_channels=512, out_channels=512, kernel_size=1),
        nn.ReLU(inplace=True),
        # Conv-4
        nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1 * pad_mult),
        nn.ReLU(inplace=True),
        # Conv-5
        nn.Conv2d(in_channels=512, out_channels=out_channels, kernel_size=4),
        nn.ReLU(inplace=True),
        # Conv-6
        nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=1)
    )
    
    return model

class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding=0, stride=1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size,
                                   stride=stride, padding=padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return self.relu(x)

def get_pdn_small_depthwise(out_channels=384, padding=False):
    if padding:
        pad_mult = 1
    else:
        pad_mult = 0

    model = nn.Sequential(
        # Conv-1
        DepthwiseSeparableConv(in_channels=3, out_channels=128, kernel_size=4, padding=3 * pad_mult),
        # AvgPool-1
        nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult),

        # Conv-2
        DepthwiseSeparableConv(in_channels=128, out_channels=256, kernel_size=4, padding=3 * pad_mult),
        # AvgPool-2
        nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult),

        # Conv-3
        DepthwiseSeparableConv(in_channels=256, out_channels=256, kernel_size=3, padding=1 * pad_mult),

        # Conv-4 (마지막 conv는 pointwise 성격으로 유지해도 무방)
        nn.Conv2d(in_channels=256, out_channels=out_channels, kernel_size=4)
    )

    return model

def get_pdn_medium_depthwise(out_channels=384, padding=False):
    if padding:
        pad_mult = 1
    else:
        pad_mult = 0

    model = nn.Sequential(
        # Conv-1
        DepthwiseSeparableConv(in_channels=3, out_channels=256, kernel_size=4, padding=3 * pad_mult),
        # AvgPool-1
        nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult),

        # Conv-2
        DepthwiseSeparableConv(in_channels=256, out_channels=512, kernel_size=4, padding=3 * pad_mult),
        # AvgPool-2
        nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult),

        # Conv-3
        DepthwiseSeparableConv(in_channels=512, out_channels=512, kernel_size=1),

        # Conv-4
        DepthwiseSeparableConv(in_channels=512, out_channels=512, kernel_size=3, padding=1 * pad_mult),

        # Conv-5
        DepthwiseSeparableConv(in_channels=512, out_channels=out_channels, kernel_size=4),

        # Conv-6
        nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=1)
    )

    return model
