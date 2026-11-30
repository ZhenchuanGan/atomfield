"""Compare the tensor contractions, derivatives and symmetries to explicit v1 Gaussian fields."""
import json
import math

import torch

from qm7b_field_tensor import FieldTensorFeatures, traceless


def check(channels=4):
    torch.manual_seed(43)
    model = FieldTensorFeatures(3, channels=channels).double()
    pos = torch.randn(7, 3, dtype=torch.float64).requires_grad_()
    batch = torch.tensor([0, 0, 0, 1, 1, 1, 1])
    kinds = torch.tensor([0, 0, 1, 2, 2, 1, 0])
    neighbor = (torch.cdist(pos, pos) < 3.) & (batch[:, None] == batch[None, :])
    neighbor.fill_diagonal_(False)
    edges = neighbor.nonzero().T
    h, moment = model(kinds, pos, edges, batch)
    if h.shape != (len(kinds), channels) or moment.shape != (len(kinds), channels, 3, 3):
        raise ValueError("The tensor contraction did not retain all hidden channels")
    fields = [field for mol in range(2) for field in model.field(pos[batch == mol], kinds[batch == mol])]
    ref_h = torch.stack([f.evaluate(pos.new_zeros(3)) for f in fields])
    ref_moment = []
    for field in fields:
        volume = (2 * math.pi * field.variances[:, None]).pow(1.5)
        centers = field.centers
        dyad = traceless(centers[:, :, None] * centers[:, None, :])
        ref_moment.append(torch.einsum("kc,kij->cij", volume * field.amplitudes, dyad))
    ref_moment = torch.stack(ref_moment)
    v, w = torch.randn_like(h), torch.randn_like(moment)
    inputs = (pos, *model.parameters())
    ref_grad = torch.autograd.grad((ref_h*v).sum() + (ref_moment*w).sum(), inputs)
    grad = torch.autograd.grad((h*v).sum() + (moment*w).sum(), inputs)
    q = torch.linalg.qr(torch.randn(3, 3, dtype=pos.dtype)).Q
    q[:, 0] *= torch.det(q)
    perm = torch.tensor([0, 4, 1, 5, 3, 2, 6])
    rotated_h, rotated_moment = model(
        kinds[perm], (pos @ q.T + pos.new_tensor([2, 4, -11]))[perm],
        neighbor[perm][:, perm].nonzero().T, batch[perm])
    errors = dict(explicit_center=(h-ref_h).abs().max().item(),
                  explicit_tensor=(moment-ref_moment).abs().max().item(),
                  coordinate_and_parameter_grad=max((a-b).abs().max().item() for a,b in zip(grad,ref_grad)),
                  transformed_center=(rotated_h-h[perm]).abs().max().item(),
                  transformed_tensor=(rotated_moment-q@moment[perm]@q.T).abs().max().item(),
                  trace=moment.diagonal(dim1=-2,dim2=-1).sum(-1).abs().max().item())
    if max(errors.values()) > 1.e-10:
        raise ValueError(f"Contraction or symmetry mismatch: {errors}")
    return errors


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps({c: check(c) for c in (4, 12)}, indent=2))
