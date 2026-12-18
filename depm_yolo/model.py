"""Inference-only exact resolved YOLO12m graph with trained DCNv2 refinement."""
from __future__ import annotations
import hashlib,json,math
from pathlib import Path
from types import SimpleNamespace
import cv2,numpy as np,torch,torchvision
from torch import nn
from . import layers
from .ops import fuse_conv_and_bn,xywh2xyxy,scale_boxes

class M3Model(nn.Module):
    def __init__(self,metadata):
        super().__init__();self.metadata=metadata;self.save=set(metadata['save_indices'])
        layers.Detect.legacy=metadata['head_legacy']
        layers.Detect.end2end=metadata['head_end2end']
        modules=[]
        for spec in metadata['recipe']:
            kind=getattr(layers,spec['module'],None) or getattr(nn,spec['module'])
            module=nn.Sequential(*(kind(*spec['args']) for _ in range(spec['repeats']))) if spec['repeats']>1 else kind(*spec['args'])
            module.i=spec['index'];module.f=spec['from_index'];modules.append(module)
        self.model=nn.Sequential(*modules)
        head=self.model[-1];head.xyxy=metadata['head_xyxy'];head.stride=torch.tensor(metadata['strides'])
        head.anchors=torch.empty(0);head.strides=torch.empty(0);head.shape=None
        channels=[branch[0].conv.in_channels for branch in head.cv2]
        cfg=SimpleNamespace(**metadata['dcn'])
        if not cfg.enabled or not cfg.modulated:raise ValueError('Package requires actual modulated DCNv2')
        head.dcn_refinement=nn.ModuleList(layers.DCNRefinement(c,cfg) for c in channels)
        for name,attributes in metadata['module_attributes'].items():
            module=self.get_submodule(name)
            for key,value in attributes.items():setattr(module,key,value)
        self.names={int(key):value for key,value in metadata['names'].items()}

    def _apply(self,fn):
        super()._apply(fn)
        head=self.model[-1]
        for name in ['stride','anchors','strides']:setattr(head,name,fn(getattr(head,name)))
        return self

    def forward(self,x):
        if self.training:raise RuntimeError('This package supports inference only')
        saved=[]
        for module in self.model:
            if module.f!=-1:x=saved[module.f] if isinstance(module.f,int) else [x if index==-1 else saved[index] for index in module.f]
            if module is self.model[-1]:x=[block(feature) for block,feature in zip(module.dcn_refinement,x)]
            x=module(x);saved.append(x if module.i in self.save else None)
        return x

    def fuse(self):
        for module in self.modules():
            if isinstance(module,layers.Conv) and hasattr(module,'bn'):
                module.conv=fuse_conv_and_bn(module.conv,module.bn)
                delattr(module,'bn');module.forward=module.forward_fuse
        return self

def load_model(root,device,fuse=True):
    root=Path(root);metadata=json.loads((root/'weights/model.json').read_text(encoding='utf-8'))
    weights=root/'weights/m3_lambda010.pt'
    if hashlib.sha256(weights.read_bytes()).hexdigest()!=metadata['tensor_checkpoint_sha256']:
        raise RuntimeError('Tensor checkpoint checksum mismatch')
    model=M3Model(metadata)
    state=torch.load(str(weights),map_location='cpu',weights_only=True)
    model.load_state_dict(state,strict=True)
    del state
    model.eval().to(device)
    for parameter in model.parameters():parameter.requires_grad_(False)
    if fuse:
        with torch.no_grad():model.fuse()
    return model

def read_image(path):
    image=cv2.imdecode(np.fromfile(str(path),dtype=np.uint8),cv2.IMREAD_COLOR)
    if image is None:raise ValueError('Cannot read image '+str(path))
    return image

def preprocess(image,device,imgsz=512,stride=32):
    if imgsz<=0 or imgsz%stride:raise ValueError('imgsz must be a positive multiple of stride')
    h,w=image.shape[:2];ratio=min(imgsz/h,imgsz/w)
    new_w,new_h=round(w*ratio),round(h*ratio)
    dw,dh=(imgsz-new_w)%stride,(imgsz-new_h)%stride
    if (w,h)!=(new_w,new_h):image=cv2.resize(image,(new_w,new_h),interpolation=cv2.INTER_LINEAR)
    image=cv2.copyMakeBorder(image,round(dh/2-.1),round(dh/2+.1),round(dw/2-.1),round(dw/2+.1),cv2.BORDER_CONSTANT,value=(114,114,114))
    array=np.ascontiguousarray(image[:,:,::-1].transpose(2,0,1)[None])
    return torch.from_numpy(array).to(device=device,dtype=torch.float32)/255.

def detections(raw,input_shape,image_shape,conf=.25,nms_iou=.5,max_det=300):
    prediction=raw[0] if isinstance(raw,tuple) else raw
    rows=prediction[0].transpose(0,1)
    rows=rows[rows[:,4:].amax(1)>conf]
    if not len(rows):return torch.empty((0,6),device=prediction.device)
    boxes=xywh2xyxy(rows[:,:4]);scores,classes=rows[:,4:].max(1,keepdim=True)
    result=torch.cat((boxes,scores,classes.float()),1)
    result=result[scores.view(-1)>conf]
    keep=torchvision.ops.nms(result[:,:4]+result[:,5:6]*7680,result[:,4],nms_iou)[:max_det]
    result=result[keep]
    scale_boxes(input_shape,result[:,:4],image_shape)
    if not torch.isfinite(result).all():raise RuntimeError('Nonfinite decoded detection')
    return result
