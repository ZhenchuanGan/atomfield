"""Exact two-layer AtomField on sparse radius graphs, for one conformer.

Topology contains integer indices only. Equal Gaussian functions produced at
different first-layer atoms are accumulated before the second-layer square.
"""
import numpy as np
import torch
from torch import nn

from atom_field import AtomFieldPotential, cutoff_weight


def _tensor(data, device):
    return torch.as_tensor(np.ascontiguousarray(data), dtype=torch.long, device=device)


def _prepare(n, edges, widths, device):
    u = widths
    nsrc = n*u
    direct = [[] for _ in range(n)]
    for a,b in edges.T:
        if a != b:
            direct[a].append(int(b))
    direct = [np.unique(np.r_[i,v]).astype(int) for i,v in enumerate(direct)]

    msg_source, msg_owner, pair_p, pair_q = [], [], [], []
    groups, layer1_basis = [], []
    linear_term, square_term, own_term = [], [], []
    offset = 0
    count = 0
    for i, nodes in enumerate(direct):
        sources = (nodes[:, None]*u + np.arange(u)).ravel()
        p,q = np.triu_indices(len(sources))
        # The global key identifies a peak location and variance by source IDs.
        keys = np.r_[np.arange(i*u,(i+1)*u),nsrc+sources,
                     2*nsrc + sources[p]*nsrc+sources[q]]
        layer1_basis.append(keys)
        groups.append(np.arange(count,count+len(keys)))
        own_term.extend(range(count,count+u))
        linear_term.extend(range(count+u,count+u+len(sources)))
        square_term.extend(range(count+u+len(sources),count+len(keys)))
        pair_p.append(p+offset)
        pair_q.append(q+offset)
        msg_source.append(sources)
        msg_owner.append(np.full(len(sources),i))
        offset += len(sources)
        count += len(keys)
    keys, term_basis = np.unique(np.concatenate(layer1_basis), return_inverse=True)
    pair_key = keys[keys>=2*nsrc]-2*nsrc

    accumulated, refs, receiver, sender, slot_ids = [], [], [], [], []
    offsets = [0]
    for i, nodes in enumerate(direct):
        pieces = np.concatenate([groups[j] for j in nodes])
        bases, inv = np.unique(term_basis[pieces], return_inverse=True)
        refs.append(pieces)
        receiver.append(np.full(len(pieces),i))
        sender.append(np.concatenate([np.full(len(groups[j]),j) for j in nodes]))
        slot_ids.append(offsets[-1]+inv)
        accumulated.append(bases)
        offsets.append(offsets[-1]+len(bases))
    return dict(source=_tensor(np.concatenate(msg_source),device),
                msg_owner=_tensor(np.concatenate(msg_owner),device),
                p=_tensor(np.concatenate(pair_p),device),q=_tensor(np.concatenate(pair_q),device),
                own_idx=_tensor(own_term,device),linear_idx=_tensor(linear_term,device),
                square_idx=_tensor(square_term,device),term_base=_tensor(term_basis,device),
                key_p=_tensor(pair_key//nsrc,device),key_q=_tensor(pair_key%nsrc,device),
                first_owner=_tensor(np.repeat(np.arange(n),list(map(len,groups))),device),
                second_base=_tensor(np.concatenate(accumulated),device),
                ref=_tensor(np.concatenate(refs),device),owner=_tensor(np.concatenate(receiver),device),
                sender=_tensor(np.concatenate(sender),device),slot=_tensor(np.concatenate(slot_ids),device),
                second_owner=_tensor(np.repeat(np.arange(n),np.diff(offsets)),device),
                offsets=offsets,offset_tensor=_tensor(offsets,device),max_count=int(np.diff(offsets).max()))


def _contract(x,v,a,t,plan,n,backend):
    if callable(backend):
        return backend(x,v,a,t,plan,n)
    if backend == "stream":
        from large_gaussian_pairs import stream_pairs
        return stream_pairs(x,v,a,t,plan["offset_tensor"],plan["max_count"])
    from width_energy import pair_readout
    rows=[]
    for lo,hi in zip(plan["offsets"],plan["offsets"][1:]):
        rows.append(pair_readout(x[None,lo:hi],v[lo:hi],a[None,None,lo:hi],
                                 x.new_zeros((1,1,3)),t)[0,0])
    return torch.stack(rows)


class LargeAtomField(nn.Module):
    def __init__(self, n_elements, width, readout="linear", *, channels=4):
        super().__init__()
        if width == "distinct" and channels != 4:
            raise ValueError("The distinct-width preset defines four Gaussian widths")
        self.channels = channels
        self.base=AtomFieldPotential(n_elements, channels)
        if readout not in ("linear", "tied", "element"):
            raise ValueError("readout must be linear, tied or element")
        self.quadratic_weights = None
        if readout != "linear":
            # Keep cancelling linear and quadratic contributions in one precision
            # before backpropagating the combined derivative into the field.
            self.base.readout.double()
            self.base.element_bias.double()
            rows = 1 if readout == "tied" else n_elements
            self.quadratic_weights = nn.Parameter(torch.zeros(rows, channels * (channels + 1) // 2, dtype=torch.float64))
            self.register_buffer("quadratic_pairs", torch.triu_indices(channels, channels), persistent=False)
        self.offset=nn.Parameter(self.base.readout.weight.new_zeros(n_elements-1,channels))
        self.widths=(.6,) if width=="shared" else (.36,.50,.72,1.)
        self.backend="stream"
        self.plan_device=None

    def prepare_topology(self, z, edge_index):
        return _prepare(len(z),edge_index.detach().cpu().numpy(),len(self.widths),self.plan_device or z.device)

    def atomic_channels(self,z,pos,plan,*,probe_variance=None,evaluation_offset=None):
        """Evaluate each atomic field and optional Gaussian averages at its local offset."""
        if isinstance(plan,torch.Tensor):
            plan = self.prepare_topology(z,plan)
        if plan["source"].device != pos.device:
            plan={k:(v.to(pos.device) if torch.is_tensor(v) else v) for k,v in plan.items()}
        n=len(z)
        u=len(self.widths)
        layer1,layer2 = self.base.field.layers
        t1,t2=(2*layer1.log_tau).exp(),(2*layer2.log_tau).exp()
        sig=pos.new_tensor(self.widths).square().repeat(n)
        embed=self.base.field.embedding(z)
        source=(embed if u==1 else embed.diag_embed().reshape(-1,self.channels))
        src,j=plan["source"],plan["msg_owner"]
        # Differentiable weights for fixed member edges. Self uses a separate W.
        envelope=cutoff_weight(pos[:,None,:]-pos[None,:,:],self.base.field.cutoff)
        a1=torch.where((src//u==j)[:,None],layer1.self_mix(source)[src],
                       layer1.neighbor_mix(source)[src]*envelope[j,src//u,None])
        p,q=plan["key_p"],plan["key_q"]
        xp=pos[p//u]; xq=pos[q//u]
        total=sig[p]+sig[q]
        pc=xp+(sig[p]/total)[:,None]*(xq-xp)
        pv=sig[p]*sig[q]/total
        ov=(1+(p!=q).to(pos.dtype))*(-(xp-xq).square().sum(-1)/(2*total)).exp()
        centers0=pos.repeat_interleave(u,dim=0)
        centers=torch.cat((centers0,centers0,pc))
        variance=torch.cat((sig,sig+t1,pv+t1))
        tbase=plan["term_base"]
        se_q=tbase[plan["square_idx"]]-2*n*u
        amps=pos.new_zeros((len(tbase),self.channels))
        amps=amps.index_copy(0,plan["own_idx"],source)
        amps=amps.index_copy(0,plan["linear_idx"],a1*(sig/(sig+t1)).pow(1.5)[src,None])
        sq_amp=layer1.gamma*a1[plan["p"]]*a1[plan["q"]]*(ov*(pv/(pv+t1)).pow(1.5))[se_q,None]
        amps=amps.index_copy(0,plan["square_idx"],sq_amp)

        own=plan["first_owner"]
        observation = pos if evaluation_offset is None else pos + evaluation_offset
        r2=(observation[own]-centers[tbase]).square().sum(-1)
        i,j,ref=plan["owner"],plan["sender"],plan["ref"]
        second=torch.where((i==j)[:,None],layer2.self_mix(amps)[ref],
                           layer2.neighbor_mix(amps)[ref]*envelope[i,j,None])
        b=plan["second_base"]; owner=plan["second_owner"]
        a=amps.new_zeros((len(b),self.channels)).index_add(0,plan["slot"],second)
        v=variance[b]; x=centers[b]-observation[owner]
        def evaluate(propagation, residual_scale, residual_variance):
            residual_amp = amps * (residual_scale * (-r2/(2*residual_variance)).exp())[:,None]
            residual = amps.new_zeros((n,self.channels)).index_add(0,own,residual_amp)
            lp = (v/(v+propagation)).pow(1.5)*(-x.square().sum(-1)/(2*(v+propagation))).exp()
            linear = amps.new_zeros((n,self.channels)).index_add(0,owner,lp[:,None]*a)
            return residual+linear+layer2.gamma*_contract(x,v,a,propagation,plan,n,self.backend)

        residual_variance = variance[tbase]
        center = evaluate(t2, 1., residual_variance)
        if probe_variance is None:
            return center
        # Convolution adds the probe variance to both the residual and the second-layer kernel.
        variances = probe_variance if isinstance(probe_variance, tuple) else (probe_variance,)
        outputs = [center]
        for s in variances:
            smoothed_variance = residual_variance + s
            outputs.append(evaluate(t2 + s, (residual_variance/smoothed_variance).pow(1.5),
                                    smoothed_variance))
        return tuple(outputs)

    def forward(self,z,pos,plan):
        channels=self.atomic_channels(z,pos,plan)
        weights=self.base.readout.weight+nn.functional.pad(self.offset,(0,0,0,1))[z]
        channels = channels.to(weights.dtype)
        atomic_energy = (channels * weights).sum(-1) + self.base.element_bias(z).squeeze(-1)
        if self.quadratic_weights is not None:
            p, q = self.quadratic_pairs
            w = self.quadratic_weights
            by_atom = w[0] if w.shape[0] == 1 else w[z]
            atomic_energy = atomic_energy + (by_atom * channels[:, p] * channels[:, q]).sum(-1)
        return atomic_energy.sum()


def build_large_field(num_elements, width, *, readout="linear", channels=4):
    if width not in ("shared","distinct"):
        raise ValueError("width must be shared or distinct")
    return LargeAtomField(num_elements,width,readout,channels=channels)
