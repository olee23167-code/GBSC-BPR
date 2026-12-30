"""Extract frozen ResNet-18 global average pooled CIFAR-10 features.
The checkpoint can be supplied offline, or explicitly fetched from the pinned mirror.
"""
from pathlib import Path
import argparse
import hashlib
import json
import struct
import time
import urllib.request
import platform

import numpy as np
import torch
import torchvision
from torchvision.models import resnet18, ResNet18_Weights

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'supplement'
URL = 'https://huggingface.co/timm/resnet18.tv_in1k/resolve/bbd144b3e5565108aad885f145491d11bc6ce807/model.safetensors'
DIGEST = '694f673df6520a3158624e8a89af086f59923ee4cd7436fe5bc3bc71d295ad81'


def weights(path):
    # Limited to the pinned, non-executable tensor file used here.
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError('ResNet-18 weight SHA-256 mismatch')
    start = 8 + struct.unpack_from('<Q', raw)[0]
    header = json.loads(raw[8:start])
    state = {}
    for name, item in header.items():
        if name == '__metadata__':
            continue
        left, right = item['data_offsets']
        a = np.frombuffer(raw[start+left:start+right],
                          dtype={'I64':'<i8','F32':'<f4'}[item['dtype']])
        state[name] = torch.from_numpy(a.copy().reshape(item['shape']))
    return state


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--weights', type=Path, default=ROOT/'datasets'/'resnet18.safetensors')
    cli.add_argument('--download', action='store_true')
    cli.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    cli.add_argument('--batch', default=32, type=int)
    cli.add_argument('--split', choices=('test','train'), default='test')
    args = cli.parse_args()
    if args.download and not args.weights.exists():
        args.weights.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.weights.with_suffix('.part')
        urllib.request.urlretrieve(URL, tmp)
        weights(tmp)
        tmp.replace(args.weights)
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = resnet18(weights=None)
    model.load_state_dict(weights(args.weights), strict=True)
    model.fc = torch.nn.Identity()
    model.eval().to(args.device)
    transform = ResNet18_Weights.IMAGENET1K_V1.transforms()
    source = ROOT/'datasets'/'CIFAR-10'/'images.npy'
    images = np.load(source, mmap_mode='r')
    assert images.shape == (60000,3,32,32)
    train = args.split=='train'
    indices = np.arange(50000) if train else np.arange(50000,60000)
    folder = (ROOT/'results'/'lifting') if train else OUT
    batches = []
    t = time.perf_counter()
    for pos in range(0, len(indices), args.batch):
        x = torch.from_numpy(images[indices[pos:pos+args.batch]])
        x = transform(x).to(args.device)
        batches.append(model(x).cpu().numpy())
        if pos % (args.batch * 40) == 0:
            print('CIFAR-10',args.split,pos, 'elapsed', round(time.perf_counter()-t, 2), flush=True)
    features = np.concatenate(batches)
    assert features.shape == (len(indices),512) and np.isfinite(features).all()
    info = dict(torch=torch.__version__, torchvision=torchvision.__version__,
                device=torch.cuda.get_device_name() if args.device=='cuda' else args.device,
                python=platform.python_version(), model='ResNet-18 torchvision ImageNet-1K V1',
                weight_sha256=DIGEST, url=URL, batch_size=args.batch, transform=repr(transform),
                source=('CIFAR-10 train, offsets 0:50000' if train else 'CIFAR-10 official test set, archive offsets 50000:60000'),
                shape=list(features.shape), seconds=time.perf_counter()-t)
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/'cifar_resnet18.npz',indices=indices,features=features)
    (folder/'resnet18.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print(info)


if __name__ == '__main__':
    main()
