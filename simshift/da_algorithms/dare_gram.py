"""
CORrelation ALignment (CORAL) for Deep Domain Adaptation algorithm.
"""

import torch
import torch.nn as nn
from torch.cuda.amp import autocast

from simshift.da_algorithms import DAAlgorithm, register_da_algorithm


@register_da_algorithm("dare_gram")
class DareGram(DAAlgorithm):
    r"""
    TODO: COMPLETE THIS
    """

    def __init__(self, **base_class_kwargs):
        super().__init__(**base_class_kwargs)
        self.threshold = 0.95
        self.tradeoff_scale = 0.001
        self.tradeoff_angle = 0.02

    def _update(self, src_sample, trgt_sample, **kwargs):
        _ = kwargs
        # predictions
        src_pred, src_latents = self.model(**src_sample.as_dict())
        src_pred, pred_coords = src_pred
        _, trgt_latents = self.model(**trgt_sample.as_dict())

        # positions loss
        pos_loss = self.mse_loss(pred_coords, src_sample.y_mesh_coords)

        # prediction loss
        mse_loss = self.mse_loss(src_pred, src_sample.y)


        # dare gram loss
        with autocast(enabled=False):
            b,p = src_latents.shape

            H1 = src_latents
            H2 = trgt_latents

            A = torch.cat((torch.ones(b,1).to(src_latents.device), H1), 1)
            B = torch.cat((torch.ones(b,1).to(src_latents.device), H2), 1)

            cov_A = (A.t()@A)
            cov_B = (B.t()@B) 

            _,L_A,_ = torch.linalg.svd(cov_A)
            _,L_B,_ = torch.linalg.svd(cov_B)
            
            eigen_A = torch.cumsum(L_A.detach(), dim=0)/L_A.sum()
            eigen_B = torch.cumsum(L_B.detach(), dim=0)/L_B.sum()

            if(eigen_A[1]>self.threshold):
                T = eigen_A[1].detach()
            else:
                T = self.threshold
                
            index_A = torch.argwhere(eigen_A.detach()<=T)[-1]

            if(eigen_B[1]>self.threshold):
                T = eigen_B[1].detach()
            else:
                T = self.threshold

            index_B = torch.argwhere(eigen_B.detach()<=T)[-1]
            
            k = max(index_A, index_B)[0]

            A = torch.linalg.pinv(cov_A ,rtol = (L_A[k]/L_A[0]).detach())
            B = torch.linalg.pinv(cov_B ,rtol = (L_B[k]/L_B[0]).detach())
            
            cos_sim = nn.CosineSimilarity(dim=0,eps=1e-6)
            cos = torch.dist(torch.ones((p+1)).to(src_latents.device),(cos_sim(A,B)),p=1)/(p+1)
            
            dare_gram_loss = self.tradeoff_angle*(cos) + self.tradeoff_scale*torch.dist((L_A[:k]),(L_B[:k]))/k

        # set total loss
        self.loss = pos_loss + mse_loss + self.da_loss_weight * dare_gram_loss

        # loss dictionary
        self.loss_dict["mse_loss"] = mse_loss.item()
        self.loss_dict["da_loss"] = dare_gram_loss.item()
        self.loss_dict["summed_loss"] = self.loss.item()
