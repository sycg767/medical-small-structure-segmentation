"""2D nnU-Net v2.9.0 adapter for the B experiments. Native resolution, float32."""

import numpy as np
import torch
from acvl_utils.cropping_and_padding.padding import pad_nd_image
from nnunetv2.inference.sliding_window_prediction import compute_gaussian, compute_steps_for_sliding_window
from nnunetv2.inference.export_prediction import convert_predicted_logits_to_segmentation_with_correct_shape
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
from shared.contracts import validate_image, validate_mask
from itertools import product

class Predictor:
    def __init__(self, model, plans, dataset, device):
        self.model=model
        self.pm=plans
        self.cfg=plans.get_configuration('2d')
        self.ds=dataset
        self.label=plans.get_label_manager(dataset)
        self.device=device
        self.pp=self.cfg.preprocessor_class(verbose=False)
        self.patch=tuple(self.cfg.patch_size)
        self.gaussian=compute_gaussian(self.patch,dtype=torch.float32,device=torch.device('cpu')).numpy()

    @torch.inference_mode()
    def predict(self,image,*,prompt=None):
        validate_image(image)
        if prompt is not None:
            raise ValueError('Automatic segmentation expects prompt=None')
        if not np.any(image):
            return np.zeros(image.shape[:2],dtype=np.uint8)
        if len(self.ds['channel_names'])==3:
            x=image.transpose(2,0,1)[:,None]
        else:
            x=image[:,:,0][None,None] if np.array_equal(image[:,:,0],image[:,:,1]) and np.array_equal(image[:,:,0],image[:,:,2]) else (image @ np.array([.299,.587,.114],np.float32))[None,None]
        x,_,props=self.pp.run_case_npy(x,None,{'spacing':(999,1,1)},self.pm,self.cfg,self.ds,return_seg=False)
        if x.shape[1]!=1:
            raise ValueError('Expected a single 2D image')
        x,undo=pad_nd_image(x,self.patch,'constant',{'constant_values':0},True,None)
        height,width=x.shape[-2:]
        ph,pw=self.patch
        accum=np.zeros((2,1,height,width),np.float32)
        weights=np.zeros((height,width),np.float32)
        positions=list(product(*compute_steps_for_sliding_window((height,width),self.patch,0.5)))
        for i in range(0,len(positions),2):
            subset=positions[i:i+2]
            data=np.stack([x[:,0,y:y+ph,z:z+pw] for y,z in subset])
            logits=self.model(torch.from_numpy(data).to(self.device)).float().cpu().numpy()
            if not np.isfinite(logits).all():
                raise RuntimeError('Non-finite prediction')
            for (y,z),a in zip(subset,logits,strict=True):
                accum[:,0,y:y+ph,z:z+pw]+=a*self.gaussian
                weights[y:y+ph,z:z+pw]+=self.gaussian
        if weights.min()<=0:
            raise ValueError('Incomplete image coverage')
        accum/=weights
        logits=torch.from_numpy(np.ascontiguousarray(accum[(slice(None),*undo[1:])]))
        _,p=convert_predicted_logits_to_segmentation_with_correct_shape(logits,self.pm,self.cfg,self.label,props,
                                                                      return_probabilities=True,num_threads_torch=1)
        mask=(p[1,0]>=0.5).astype(np.uint8)
        validate_mask(mask,image.shape[:2])
        return mask

def build_predictor(cfg, state, device):
    pm = PlansManager(cfg["plans"])
    ds = cfg["dataset_json"]
    net = nnUNetTrainer.build_network_architecture(
        pm, pm.get_configuration("2d"), len(ds["channel_names"]), 2, False)
    net.load_state_dict(state, strict=True)
    return Predictor(net.to(device).eval(), pm, ds, torch.device(device))
