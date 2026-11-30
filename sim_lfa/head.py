"""Equation 4 of LFA; no backbone, logit scale, or target-name prompts."""
import math
import torch
from torch import nn
from torch.nn import functional as F

class CachedLFA(nn.Module):
    def __init__(self,visual_projection,text_projection,W,variant='full',dropout=.2,beta=.9):
        super().__init__()
        assert variant in ['full','last']
        self.variant=variant;self.p=dropout;self.beta=beta
        self.text_encoder=nn.Module()
        t=self.text_encoder
        # Keep native constructor/RNG order, including overwritten V draws.
        for name in ['Q_self','K_self','V_self','K_cross','V_cross']:
            setattr(t,name,nn.Linear(512,512,bias=False))
        with torch.no_grad():
            t.V_self.weight.copy_(text_projection.t());t.V_cross.weight.copy_(text_projection.t())
        self.image_encoder=nn.Module();v=self.image_encoder
        for name in ['Q','K','V']:setattr(v,name,nn.Linear(768,512,bias=False))
        with torch.no_grad():v.V.weight.copy_(visual_projection.t())
        self.W=nn.Parameter(W.clone().float())

    def project_text(self,text):
        t=self.text_encoder
        qt=t.Q_self(text[:,-1]);kt=t.K_self(text);vt=t.V_self(text)
        at=torch.softmax(torch.einsum('md,mld->ml',qt,kt)/math.sqrt(512),dim=-1)
        zt=F.normalize(torch.einsum('ml,mld->md',at,vt),dim=-1)
        return zt,t.K_cross(text),t.V_cross(text)

    @torch.no_grad()
    def prepare_text(self,text):
        assert not self.training
        if self.variant=='last':text=text[:,-1:]
        return self.project_text(text)

    def similarities(self,image,text,prepared=None):
        # image [B,L,768], source text [M,L,512]. Native image dropout is
        # applied before restricting image layers; text cache is restricted first.
        image=F.dropout(image.transpose(0,1),self.p,self.training).transpose(0,1)
        if self.variant=='last':image=image[:,-1:];text=text[:,-1:]
        text=F.dropout(text.transpose(0,1),self.p,self.training).transpose(0,1)
        v=self.image_encoder;t=self.text_encoder
        qv=v.Q(image[:,-1])
        kv=v.K(image);vv=v.V(image)
        av=torch.softmax(torch.einsum('bd,bld->bl',qv,kv)/math.sqrt(512),dim=-1)
        zv=F.normalize(torch.einsum('bl,bld->bd',av,vv),dim=-1)
        zt,kc,vc=self.project_text(text) if prepared is None else prepared
        ac=torch.softmax(torch.einsum('bd,mld->bml',qv,kc)/math.sqrt(512),dim=-1)
        zc=F.normalize(torch.einsum('bml,mld->bmd',ac,vc),dim=-1)
        return self.beta*torch.einsum('bd,bmd->bm',zv,zc)+(1-self.beta)*(zv@zt.t())

    def forward(self,image,text):return self.similarities(image,text)@self.W

def ridge(R,y,classes,lambda_reg=.1):
    R=R.detach().cpu().float();y=y.detach().cpu().long()
    Y=F.one_hot(y,num_classes=classes).float()
    normal=R.t()@R+lambda_reg*torch.eye(R.shape[1],dtype=torch.float32)
    W=torch.linalg.solve(normal,R.t()@Y)
    assert torch.isfinite(W).all()
    residual=(normal@W-R.t()@Y).norm()/(R.t()@Y).norm().clamp_min(1e-8)
    return W,float(residual)
