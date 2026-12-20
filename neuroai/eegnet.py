"""EEGNet-style temporal, depthwise spatial and separable convolution model."""
import torch
from torch import nn


class EEGNet(nn.Module):
    def __init__(self,n_channels=21,n_samples=240,f1=8,depth=2,kernel=41,dropout=.4):
        super().__init__()
        if kernel%2!=1: raise ValueError("Use an odd temporal kernel for symmetric padding.")
        f2=f1*depth
        self.config=dict(n_channels=n_channels,n_samples=n_samples,f1=f1,depth=depth,kernel=kernel,dropout=dropout)
        self.temporal=nn.Sequential(nn.Conv2d(1,f1,(1,kernel),padding=(0,kernel//2),bias=False),
                                    nn.BatchNorm2d(f1))
        self.spatial=nn.Conv2d(f1,f2,(n_channels,1),groups=f1,bias=False)
        self.block1=nn.Sequential(nn.BatchNorm2d(f2),nn.ELU(),nn.AvgPool2d((1,4)),nn.Dropout(dropout))
        self.separable=nn.Sequential(nn.Conv2d(f2,f2,(1,15),padding=(0,7),groups=f2,bias=False),
                                     nn.Conv2d(f2,f2,(1,1),bias=False),nn.BatchNorm2d(f2),
                                     nn.ELU(),nn.AvgPool2d((1,8)),nn.Dropout(dropout))
        self.classifier=nn.Linear(f2*(n_samples//4//8),2)

    def forward(self,x):
        if x.ndim!=3: raise ValueError("Expected batch × channels × samples.")
        x=self.temporal(x.unsqueeze(1))
        x=self.block1(self.spatial(x))
        x=self.separable(x)
        return self.classifier(x.flatten(1))

    @torch.no_grad()
    def constrain(self):
        # Max norm per spatial filter and output neuron.
        for w,limit in [(self.spatial.weight,1.),(self.classifier.weight,.25)]:
            flat=w.reshape(w.shape[0],-1)
            norm=flat.norm(dim=1,keepdim=True).clamp(min=1e-8)
            w.copy_((flat*(limit/norm).clamp(max=1.)).reshape_as(w))


def mirror_eeg(x,y):
    """Mirror 21 electrodes rowwise; reverse the task label."""
    order=[6,5,4,3,2,1,0,13,12,11,10,9,8,7,20,19,18,17,16,15,14]
    return x[:,order,:],1-y
