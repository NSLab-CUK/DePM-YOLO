"""Verify the actual torchvision DCNv2/NMS operators on the requested device."""
import argparse,json,platform,os,sys

def check(device='0'):
    import torch,torchvision
    from torchvision.ops import deform_conv2d,nms
    target=torch.device('cpu' if device=='cpu' else 'cuda:'+device)
    if target.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable')
    x=torch.randn(1,4,8,8,device=target);weight=torch.randn(4,4,3,3,device=target)
    offset=torch.zeros(1,18,8,8,device=target);mask=torch.full((1,9,8,8),.5,device=target)
    try:
        out=deform_conv2d(x,offset,weight,padding=(1,1),mask=mask)
        assert out.shape==x.shape and torch.isfinite(out).all()
        kept=nms(torch.tensor([[0.,0.,10.,10.]],device=target),torch.tensor([.9],device=target),.5)
        assert len(kept)==1
    except Exception as error:
        raise RuntimeError('Actual DCNv2/NMS operators failed. Install mutually compatible torch/torchvision binaries for this machine/JetPack. No convolution fallback is used. '+str(error)) from error
    if target.type=='cuda':torch.cuda.synchronize(target)
    return {'hostname':platform.node(),'machine':platform.machine(),'platform':platform.platform(),
        'python':platform.python_version(),'python_executable':sys.executable,'torch':torch.__version__,
        'torchvision':torchvision.__version__,'cuda':torch.version.cuda,'device':str(target),
        'gpu':torch.cuda.get_device_name(target) if target.type=='cuda' else None,
        'CUDA_VISIBLE_DEVICES':os.environ.get('CUDA_VISIBLE_DEVICES'),'actual_dcnv2':'PASS','actual_nms':'PASS'}

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--device',default='0');args=parser.parse_args()
    print(json.dumps(check(args.device),ensure_ascii=False,indent=2))
