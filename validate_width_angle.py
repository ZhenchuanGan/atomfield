"""Verify the Gaussian angular response of the first interaction layer in FP64."""
import argparse
import json
import math
from pathlib import Path

import torch

from atom_field import AtomFieldGNN, GaussianField


# Illustrative widths, in angstroms, for a controlled analytic check.
WIDTHS = (0.35, 0.50, 0.70, 1.00)
R = 1.0
TAU = 0.5


def geometry(angle):
    return torch.tensor([[0., 0., 0.], [R, 0., 0.],
                         [R*math.cos(angle), R*math.sin(angle), 0.]], dtype=torch.float64)


def make_model():
    torch.manual_seed(13)
    field = AtomFieldGNN(3, channels=4, width_mode='per_channel', tau=TAU, depth=1).double()
    with torch.no_grad():
        field.log_sigma.copy_(torch.tensor(WIDTHS, dtype=torch.float64).log())
    return field


def pair_observations(degrees):
    """Directly form two unit Gaussians per width and inspect their product."""
    widths = torch.tensor(WIDTHS, dtype=torch.float64)
    theta = torch.deg2rad(torch.tensor(degrees, dtype=torch.float64))
    result = []
    for v in widths.square():
        entries = []
        for angle in theta:
            xyz = geometry(angle.item())[1:]
            pair = GaussianField(xyz, v.expand(2), xyz.new_ones((2, 1))).square()
            # triu_indices(2,2) orders pairs as (0,0), (0,1), (1,1).
            cross = GaussianField(pair.centers[1:2], pair.variances[1:2], pair.amplitudes[1:2])
            origin = torch.zeros(3, dtype=xyz.dtype)
            entries.append(torch.stack((cross.amplitudes.squeeze(),
                                        cross.evaluate(origin).squeeze(),
                                        cross.smooth(v.new_tensor(TAU**2)).evaluate(origin).squeeze())))
        vals = torch.stack(entries)
        result.append(vals / vals[0])
    measured = torch.stack(result)
    peak, center, smoothed = measured.unbind(-1)
    v = widths.square()[:, None]
    angular_distance = R**2 * (1 - theta.cos()[None, :])
    ref_peak = torch.exp(-angular_distance / (2*v))
    ref_smooth = torch.exp(-TAU**2 * angular_distance / (v*(v+2*TAU**2)))
    maximum = max((peak-ref_peak).abs().max().item(),
                  (center-1).abs().max().item(), (smoothed-ref_smooth).abs().max().item())
    assert maximum < 2e-13
    return peak, smoothed, maximum


def mixed_observed(field, xyz):
    """Subtract single-neighbor responses to isolate the cross term after smoothing."""
    z = torch.tensor([0, 1, 2])
    origin = xyz.new_zeros(3)

    def one(ids):
        return field(xyz[ids], z[ids])[0].evaluate(origin)

    return one([0,1,2])-one([0,1])-one([0,2])+one([0])


def mixed_reference(field, angle):
    """Closed form for 16 ordered width combinations of two distinct neighbors."""
    layer = field.layers[0]
    # A and B have axes [output channel, source width]. Both are generally dense.
    A = layer.neighbor_mix.weight * field.embedding.weight[1][None, :]
    B = layer.neighbor_mix.weight * field.embedding.weight[2][None, :]
    v = field.initial_widths().square()
    vp, vq = v[:, None], v[None, :]
    t = layer.log_tau.exp().square()
    denom = vp*vq + t*(vp+vq)
    sep2 = 2*R**2*(1-math.cos(angle))
    exponent = -(R**2*(vp+vq) + t*sep2)/(2*denom)
    kernel = (vp*vq/denom).pow(1.5) * exponent.exp()
    cutoff = 0.5*(1+math.cos(math.pi*R/field.cutoff))
    return 2*layer.gamma*cutoff**2 * torch.einsum('ca,ab,cb->c', A, kernel, B)


def check_mixed():
    field = make_model()
    max_value, max_grad = 0., 0.
    for degrees in (15, 70, 125, 180):
        angle = math.radians(degrees)
        observed = mixed_observed(field, geometry(angle))
        reference = mixed_reference(field, angle)
        max_value = max(max_value, (observed-reference).abs().max().item())
        d = observed.new_tensor([0.3, -0.6, 0.7, 0.9])
        g = torch.autograd.grad(observed @ d, field.log_sigma)[0]
        expect = torch.autograd.grad(reference @ d, field.log_sigma)[0]
        assert expect.abs().min() > 1e-8
        max_grad = max(max_grad, (g-expect).abs().max().item())
    assert max_value < 2e-13 and max_grad < 2e-13
    return max_value, max_grad


def plot_curves(path, degrees, peak, smoothed):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    theta = torch.deg2rad(torch.linspace(0., 180., 361, dtype=torch.float64))
    angular_distance = R**2*(1-theta.cos())
    colors = ('#7A208B', '#B94026', '#187F62', '#155991')
    fig, axes = plt.subplots(1,2, figsize=(8.8,3.95), sharex=True, sharey=True,
                             layout='constrained')
    for i,(width,color) in enumerate(zip(WIDTHS, colors)):
        v = width**2
        for ax,curve,samples in zip(axes, ((-angular_distance/(2*v)).exp(),
                (-TAU**2*angular_distance/(v*(v+2*TAU**2))).exp()), (peak, smoothed)):
            ax.plot(theta.rad2deg(), curve, color=color, label=f'{width:.2f} Å', lw=2)
            ax.plot(degrees, samples[i], 'o', color=color, markerfacecolor='white',
                    ms=3.6, mew=1)
    for ax,title in zip(axes, ('Product at its peak', 'After smoothing, at the central atom')):
        ax.set(title=title, xlabel='Bond angle θ (degrees)', xlim=(-3,183), ylim=(-.025,1.03))
        ax.set_xticks([0,45,90,135,180])
        ax.grid(alpha=.16)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Cross-term amplitude / value at θ = 0')
    axes[0].legend(title='Initial width σ', frameon=False, loc='upper right')
    fig.suptitle('Two equal bonds at 1.0 Å   ·   kernel width τ = 0.5 Å', fontsize=13)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path,dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/widths'))
    args=parser.parse_args()
    torch.set_num_threads(1)
    degrees=list(range(0,181,15))
    peak,smoothed,err=pair_observations(degrees)
    value_err,grad_err=check_mixed()
    plot_curves(args.output/'angular_response.png', degrees, peak, smoothed)
    result = dict(sigma_A=WIDTHS, tau_A=TAU, bond_length_A=R, angle_degrees=degrees,
                  peak_normalized=peak.tolist(), smoothed_center_normalized=smoothed.tolist(),
                  max_normalized_response_error=err, max_dense_layer_error=value_err,
                  max_dense_logsigma_grad_error=grad_err, learned_from_data=False)
    (args.output/'angular_response.json').write_text(json.dumps(result,indent=2)+'\n')
    print(f'Normalized angle profiles: max error {err:.3e}; dense mixed layer: max error {value_err:.3e}; '
          f'projected log-width gradients: max error {grad_err:.3e}.')


if __name__ == '__main__':
    main()
