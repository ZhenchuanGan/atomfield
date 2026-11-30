"""Compare the streamed Gaussian square and mixed derivatives with direct evaluation."""
import argparse

import torch

from large_gaussian_pairs import stream_pairs


def dense_pairs(x, v, amp, t, lengths):
    # Combine product and normalized convolution directly in original coordinates.
    values = []
    for pos, var, amplitude in zip(x.split(lengths), v.split(lengths), amp.split(lengths)):
        radius = pos.square().sum(-1)
        distance = (pos[:,None]-pos[None,:]).square().sum(-1)
        product = var[:,None]*var
        denom = product + t*(var[:,None]+var)
        numerator = radius[:,None]*var + var[:,None]*radius + t*distance
        weights = (product/denom).pow(1.5) * (-.5*numerator/denom).exp()
        values.append((amplitude*(weights@amplitude)).sum(0))
    return torch.stack(values)


def run(device):
    torch.manual_seed(45)
    torch.backends.cuda.matmul.allow_tf32 = False
    lengths = [1,6,79]
    offsets = torch.tensor([0,*lengths],device=device).cumsum(0)
    count = sum(lengths)
    coords = torch.randn(count,3,device=device).requires_grad_()
    var = (.2+torch.rand(count,device=device)).requires_grad_()
    amp = (.3*torch.randn(count,4,device=device)).requires_grad_()
    t = torch.tensor(.3,device=device,requires_grad=True)
    g = torch.randn(len(lengths),4,device=device,requires_grad=True)
    inputs = (coords,var,amp,t)
    vec = tuple(torch.randn_like(z) for z in inputs)

    def derivatives(output):
        grad = torch.autograd.grad((g*output).sum(),inputs,create_graph=True)
        mixed = torch.autograd.grad(sum((a*b).sum() for a,b in zip(grad,vec)),(*inputs,g))
        return (output.detach(),*grad,*mixed)

    computed = derivatives(stream_pairs(*inputs,offsets,max(lengths)))
    expected = derivatives(dense_pairs(*inputs,lengths))
    errors = [(x-y).abs().max().detach().item() for x,y in zip(computed,expected)]
    for x,y in zip(computed,expected):
        torch.testing.assert_close(x,y,rtol=3e-4,atol=1e-4)
    print("Maximum absolute discrepancies: value, first derivatives, Hessian-vector / readout derivatives",
          errors[0],max(errors[1:5]),max(errors[5:]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda:0")
    run(parser.parse_args().device)
