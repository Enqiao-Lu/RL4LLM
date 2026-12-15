from itertools import islice
import hashlib, json
import torch
from torch.utils.data import DataLoader,RandomSampler
from accelerate import Accelerator, skip_first_batches
from accelerate.data_loader import prepare_data_loader
acc=Accelerator(cpu=True)
def loader(rank,epoch):
    torch.manual_seed(42)
    ds=range(10005)
    dl=DataLoader(ds,batch_size=1,sampler=RandomSampler(ds),num_workers=0)
    out=prepare_data_loader(dl,num_processes=4,process_index=rank,use_seedable_sampler=True,data_seed=42,put_on_device=False)
    out.set_epoch(epoch)
    return out
def ids(dl,skip=0):
    return [int(x[0]) for x in islice(dl,skip,skip+32)]
skip=(500-313)*8
for rank in range(4):
    expected=ids(loader(rank,1),skip)
    resumed=skip_first_batches(loader(rank,1),skip)
    actual=ids(resumed)
    corrected=skip_first_batches(loader(rank,1),skip)
    corrected.set_epoch(1)
    repaired=ids(corrected)
    print('SFT_SAMPLER_AUDIT',rank,'match_on_resume',expected==actual,'match_after_set_epoch',expected==repaired,'normal_first4',expected[:4],'resume_first4',actual[:4],flush=True)
