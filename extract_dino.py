"""Extract the frozen DINOv2 ViT-S/14 class token for the 10,000 CIFAR-10 test images."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import time
import urllib.request
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'results'/'transfer'
REVISION = 'ed25f3a31f01632728cabb09d1542f84ab7b0056'
URL = f'https://huggingface.co/facebook/dinov2-small/resolve/{REVISION}/model.safetensors'
SHA = 'ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1'


def load(path, device):
    """Only accept the pinned F32 safetensors file, without any remote code."""
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SHA:
        raise ValueError('Unexpected DINOv2 checkpoint')
    off=8+struct.unpack_from('<Q',raw)[0]
    d={}
    for k,v in json.loads(raw[8:off]).items():
        if k=='__metadata__':
            continue
        assert v['dtype']=='F32'
        a,b=v['data_offsets']
        w=np.frombuffer(raw[off+a:off+b],dtype='<f4').reshape(v['shape'])
        d[k]=torch.from_numpy(w.copy()).to(device)
    assert len(d)==223
    return d


def prepare(d):
    # Interpolate the pretrained positional embedding once for a 16 x 16 grid.
    pos=d['embeddings.position_embeddings']
    grid=pos[:,1:].reshape(1,37,37,384).permute(0,3,1,2)
    grid=F.interpolate(grid,(16,16),mode='bicubic',align_corners=False)
    d['pos']=torch.cat([pos[:,:1],grid.flatten(2).transpose(1,2)],1)
    for i in range(12):
        base=f'encoder.layer.{i}.attention.attention.'
        for suffix in ('.bias','.weight'):
            d[base+'qkv'+suffix]=torch.cat([d[base+q+suffix] for q in ('query','key','value')],0)


def encode(x,d):
    def pair(k):
        return d[k+'.weight'],d[k+'.bias']
    def norm(x,k):
        return F.layer_norm(x,(384,),*pair(k),eps=1e-6)
    n=len(x)
    x=F.conv2d(x,*pair('embeddings.patch_embeddings.projection'),stride=14).flatten(2).transpose(1,2)
    x=torch.cat([d['embeddings.cls_token'].expand(n,-1,-1),x],1)+d['pos']
    for i in range(12):
        b=f'encoder.layer.{i}.'
        qkv=F.linear(norm(x,b+'norm1'),*pair(b+'attention.attention.qkv'))
        q,k,v=qkv.reshape(n,257,3,6,64).permute(2,0,3,1,4).unbind()
        a=F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(n,257,384)
        x=x+F.linear(a,*pair(b+'attention.output.dense'))*d[b+'layer_scale1.lambda1']
        h=F.gelu(F.linear(norm(x,b+'norm2'),*pair(b+'mlp.fc1')))
        x=x+F.linear(h,*pair(b+'mlp.fc2'))*d[b+'layer_scale2.lambda1']
    return norm(x[:,0],'layernorm')


def preprocess(x):
    x=F.interpolate(x.float()/255,(256,256),mode='bicubic',align_corners=False,
                    antialias=True).clamp_(0,1)[:,:,16:240,16:240]
    mu=x.new_tensor([.485,.456,.406])[None,:,None,None]
    sd=x.new_tensor([.229,.224,.225])[None,:,None,None]
    return (x-mu)/sd


@torch.inference_mode()
def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--weights',type=Path,default=ROOT/'datasets/dinov2-small.safetensors')
    cli.add_argument('--download',action='store_true')
    cli.add_argument('--batch',type=int,default=16)
    cli.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    args=cli.parse_args()
    if not args.weights.exists() and args.download:
        temp=args.weights.with_suffix('.part')
        urllib.request.urlretrieve(URL,temp)
        if hashlib.sha256(temp.read_bytes()).hexdigest()!=SHA:
            raise ValueError('Checkpoint download incomplete')
        temp.replace(args.weights)
    torch.set_num_threads(2)
    torch.manual_seed(0)
    d=load(args.weights,args.device)
    prepare(d)
    images=np.load(ROOT/'datasets/CIFAR-10/images.npy',mmap_mode='r')
    assert images.shape==(60000,3,32,32)
    ix=np.arange(50000,60000)
    features=[]
    start=time.perf_counter()
    for j in range(0,len(ix),args.batch):
        batch=torch.from_numpy(images[ix[j:j+args.batch]]).to(args.device)
        features.append(encode(preprocess(batch),d).cpu().numpy())
        if j%(50*args.batch)==0:
            print(j,len(ix),round(time.perf_counter()-start,1),flush=True)
    arr=np.concatenate(features)
    assert arr.shape==(10000,384) and np.isfinite(arr).all()
    info=dict(model='facebook/dinov2-small',url=URL,sha256=SHA,
              torch=torch.__version__,batch=args.batch,device=args.device,shape=list(arr.shape),
              input='CIFAR-10 test, float32, bicubic 256, center crop 224, ImageNet normalization',
              descriptor='last normalized CLS token',seconds=time.perf_counter()-start)
    OUT.mkdir(exist_ok=True,parents=True)
    temp=OUT/'dino.part.npz'
    np.savez_compressed(temp,indices=ix,features=arr)
    temp.replace(OUT/'dino.npz')
    (OUT/'dino.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    print(info)


if __name__=='__main__':
    main()
