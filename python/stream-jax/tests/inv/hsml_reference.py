"""Regenerate a deterministic hsml interoperability fixture or verify an existing saved model.

Run this script with PyTorch from the repository checkout. The StreamJAX tests only need NumPy/JAX.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

HSML = Path(__file__).resolve().parents[4] / "python/stream-sim"
sys.path.insert(0,str(HSML))
from export_streamjax import export
from hsml import params
from hsml.surrogate import Net, Surrogate


# 保存 Torch 输入、集成均值、离散度和雅可比供跨框架比较。
def capture(saved, destination, create=False):
    if create:
        torch.manual_seed(4161)
        names=["n0.leaf.T","n0.ground.H","n1.leaf.Tsh"]
        nets=[Net(len(params.NAMES),3,width=5,depth=2) for _ in range(3)]
        seed=Surrogate(nets,torch.tensor([295.,80.,289.]),torch.tensor([8.,60.,4.]),names,list(params.NAMES))
        seed.save(saved)
    # Reference load is used only for this project's locally generated weights.
    model=Surrogate.load(saved).to(torch.float64)
    u=np.stack([np.linspace(lo,hi,len(model.param_names)) for lo,hi in [(0.,1.),(.35,.75),(.86,.14)]])
    mean,spread=model.predict(u)
    jac=torch.func.vmap(torch.func.jacrev(model.mean_fn))(torch.as_tensor(u)).detach().numpy()
    destination.mkdir(exist_ok=True,parents=True)
    export(saved,destination/'ensemble.npz')
    np.savez_compressed(destination/'torch_reference.npz',u=u,mean=mean,spread=spread,jacobian=jac)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("saved",type=Path)
    parser.add_argument("destination",type=Path)
    parser.add_argument("--create",action="store_true")
    args=parser.parse_args()
    capture(args.saved,args.destination,args.create)
