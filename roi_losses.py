"""Frozen continuous-FP32 per-instance ROI reconstruction; no execution on import."""
import math
import torch

def rasterize_xyxy(box, size=512):
    x1,y1,x2,y2=[float(v) for v in box]
    ix1=max(0,min(size,int(math.floor(x1)))); iy1=max(0,min(size,int(math.floor(y1))))
    ix2=max(0,min(size,int(math.ceil(x2)))); iy2=max(0,min(size,int(math.ceil(y2))))
    if ix2<=ix1 or iy2<=iy1: raise ValueError(f"Empty ROI after frozen rasterization: {box}")
    return ix1,iy1,ix2,iy2

def flip_xyxy(box, size=512):
    x1,y1,x2,y2=[float(v) for v in box]
    out=(size-x2,y1,size-x1,y2)
    if not (0<=out[0]<out[2]<=size and 0<=out[1]<out[3]<=size): raise ValueError("Flipped box out of bounds")
    return out

def image_per_box_l1(enhanced, target, boxes):
    if enhanced.shape!=target.shape or enhanced.ndim!=3 or enhanced.shape[0]!=3: raise ValueError("Expected matching RGB CHW")
    if not boxes: raise ValueError("Valid ROI image must have at least one box")
    values=[]
    for box in boxes:
        x1,y1,x2,y2=rasterize_xyxy(box,enhanced.shape[-1])
        values.append((enhanced[:,y1:y2,x1:x2]-target[:,y1:y2,x1:x2]).abs().mean())
    return torch.stack(values).mean()

def batch_per_box_l1(enhanced, target, boxes_by_image, valid):
    if enhanced.shape!=target.shape or enhanced.ndim!=4 or len(boxes_by_image)!=enhanced.shape[0]: raise ValueError("Batch/ROI mismatch")
    values=[]
    for i,is_valid in enumerate(valid):
        if bool(is_valid): values.append(image_per_box_l1(enhanced[i],target[i],boxes_by_image[i]))
        elif boxes_by_image[i]: raise ValueError("Invalid ROI sample must not expose boxes")
    return torch.stack(values).mean() if values else enhanced.sum()*0.0

