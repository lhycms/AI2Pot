# SPDX-License-Identifier: LGPL-3.0-only
"""Opt-in replay on the original LinearMtp basis, with one update per batch."""
import struct

import torch

from ai2pot.fromcc import mtpr_evo
from ai2pot.models.mtp.graph_training import LinearMtpGraph


def _pack_rows(rows, groups):
    """Each aligned subgroup writes one contraction, with three terms per lane."""
    buckets = {}
    for dest, row in rows.items():
        power = min(5, ((len(row)-1)//3).bit_length())
        buckets.setdefault(power, []).append((dest, row))
    for power, bucket in buckets.items():
        width = 1 << power
        per_warp = 32 // width
        for i in range(0, len(bucket), per_warp):
            chunk = bucket[i:i+per_warp]
            tiles = (max(len(row) for _, row in chunk) + width*3-1)//(width*3)
            groups.append((power, tiles, chunk))


def _encode(groups):
    """Pack three rows per warp tile, with extra tiles after the main table.

    The first word of metadata holds a destination, a subgroup width exponent
    and the number of extra tiles. The second indexes overflow storage. Each
    coefficient is kept exactly as the high bits of a native FP32 constant.
    """
    table, extra = [], []
    constants = {}
    for power, tiles, chunk in groups:
        width = 1 << power
        offset = len(groups) + len(extra)//96
        if tiles > 4 or offset > 65535:
            return None
        # Use a safe input from this layer for padding. In reverse mode
        # moment zero may itself be written by another warp.
        u, v, _ = chunk[0][1][0]
        for j in range(3*tiles):
            dst = table if j < 3 else extra
            for lane in range(32):
                group, k = divmod(lane, width)
                k += j*width
                dest, row = chunk[group] if group < len(chunk) else (2047, ())
                a, b, c = row[k] if k < len(row) else (u, v, 0)
                if c not in constants:
                    bits, = struct.unpack('i', struct.pack('f', float(c)))
                    if bits & 65535:
                        return None
                    constants[c] = bits
                flags = dest | power << 11 | (tiles-1) << 14 if j == 0 else offset
                dst.append((a | b << 16, constants[c] | flags))
    return table + extra


def _plan(model):
    """Keep all terms, grouping edges by the depth of their destination."""
    basic = model.alpha_index_basic_tensor.tolist()
    if not (2 <= model.mtp_level <= 20 and 1 <= model.nmus <= 5 and
            len(basic) <= model.alpha_moments_count <= 1352 and
            all(0 <= mu < model.nmus and min(a, b, c) >= 0 and a+b+c <= 8
                for mu, a, b, c in basic)):
        return None
    depth = [1] * len(basic) + [0] * (model.alpha_moments_count - len(basic))
    edges = model.alpha_index_times_tensor.tolist()
    for a, b, c, d in edges:
        if d < len(basic) or not (0 <= a < d < len(depth) and 0 <= b < d and -32768 <= c < 32768):
            return None
        depth[d] = max(depth[d], 1 + max(depth[a], depth[b]))
    if (min(depth) != 1 or max(depth) > 4 or
            any(depth[d] <= max(depth[a], depth[b]) for a, b, _, d in edges)):
        return None
    # Reversing a product creates two contributions, including both terms of
    # a square. Group by the moment written, so warps do not race on sums.
    groups, stops = [], []
    for reverse in (False, True):
        for level in (2, 3, 4):
            rows = {}
            for a, b, c, d in edges:
                if depth[d] != level:
                    continue
                if reverse:
                    rows.setdefault(a, []).append((d, b, c))
                    rows.setdefault(b, []).append((d, a, c))
                else:
                    rows.setdefault(d, []).append((a, b, c))
            _pack_rows(rows, groups)
            stops.append(len(groups))
    packed = _encode(groups)
    if packed is None:
        return None
    rank = model.mtp_level // 2 - 2
    # Only enable the unrolled polynomials for a matching Cartesian order.
    if rank not in (7, 8) or basic != [
            [mu, k-i, i-j, j] for mu in range(5)
            for k in range(max(0, rank-2*mu)+1) for i in range(k+1) for j in range(i+1)]:
        rank = 0
    return torch.tensor(packed, dtype=torch.int32, device=model.coeffs_tensor.device), stops, rank


def prepare_replay(graph, opt):
    if (not isinstance(graph, LinearMtpGraph) or graph.model.use_evo or
            not graph.cache_sites or graph.found_inf is None or
            mtpr_evo is None or not hasattr(mtpr_evo, 'original_packed_loss') or
            not hasattr(mtpr_evo, 'original_update')):
        return None
    group = opt.param_groups[0]
    if (group['amsgrad'] or group['maximize'] or
            graph.metrics is None or sum(p.numel() for p in graph.params) > 1024 or
            len(graph.data[0]) > 65535 or graph.data[4].numel() > 2**31 - 1 or
            not all(x.is_contiguous() for x in graph.data)):
        return None
    plan = _plan(graph.model)
    if plan is None:
        return None
    # Gather site metadata once. A padded block can exit with one vector load.
    counts, ilist, degree, _, _, types = graph.data[:6]
    atoms = ilist.shape[1]
    valid = torch.arange(atoms, device=ilist.device) < counts.reshape(-1, 1)
    ids = ilist.view_as(valid).masked_fill(~valid, 0).long()
    meta = torch.stack([ilist.view_as(valid).masked_fill(~valid, -1),
                        degree.view_as(valid).gather(1, ids),
                        types.view_as(valid).gather(1, ids), valid.int()], dim=-1)
    return (*plan, meta)


def batch_loss(graph, plan, indices, controls):
    m = graph.model
    inputs, config = graph._loss._inputs(graph.data)
    return mtpr_evo.original_packed_loss(
        inputs, *config, m.zbl_rmax, m.zbl_typewise_factor,
        m.zbl_cks_tensor, m.zbl_dks_tensor, list(graph.data[6:]),
        *plan, indices, controls)


class MtpReplay:
    """Group control transfers, retaining every parameter and scheduler update."""

    @torch.no_grad()
    def __init__(self, graph, opt, plan):
        self.plan = plan
        self.bs = max(graph.graphs)
        # Limit the unrolled graph to eight updates and 128 frame slots
        # while amortizing host transfers for multi-frame batches too.
        self.capacity = max(1, min(8, 128 // self.bs))
        self.indices = graph.weights.new_zeros(self.capacity*self.bs, dtype=torch.int32)
        self.controls = graph.weights.new_zeros((self.capacity, 4))
        buffers = [opt.state[p][key] for key in ('exp_avg', 'exp_avg_sq', 'step')
                   for p in graph.params]
        self.state = [*graph.params, *buffers, graph.ema, graph.found_inf,
                      graph.last_metrics, graph.totals]
        group = opt.param_groups[0]
        args = (graph.max_clip_norm, *group['betas'], group['eps'], group['weight_decay'])

        def record(size, state):
            for j in range(0, size, self.bs):
                row = self.controls[j//self.bs]
                result = batch_loss(graph, plan, self.indices[j:min(size, j+self.bs)], row)
                mtpr_evo.original_update(state, row, result, *args)
                del result

        stream = graph._stream
        stream.wait_stream(torch.cuda.current_stream())
        self.captures = {}
        with torch.cuda.stream(stream):
            record(1, [t.clone() for t in self.state])
            for size in sorted({*graph.graphs, self.capacity*self.bs}):
                replay = torch.cuda.CUDAGraph()
                replay.capture_begin()
                try:
                    record(size, self.state)
                finally:
                    replay.capture_end()
                self.captures[size] = replay
        torch.cuda.current_stream().wait_stream(stream)

    def run(self, rows, indices):
        """Replay up to capacity full batches and an optional final partial batch."""
        if not 0 < len(rows) <= self.capacity or (len(indices)+self.bs-1)//self.bs != len(rows):
            raise ValueError('Inconsistent LinearMtp control rows and frame indices')
        if len(indices) == self.capacity*self.bs:
            self.controls.copy_(rows, non_blocking=True)
            self.indices.copy_(indices)
            self.captures[len(indices)].replay()
        else:
            for row, idx in zip(rows, indices.split(self.bs)):
                self.controls[0].copy_(row, non_blocking=True)
                self.indices[:len(idx)].copy_(idx)
                self.captures[len(idx)].replay()
