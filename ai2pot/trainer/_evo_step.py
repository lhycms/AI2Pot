# SPDX-License-Identifier: LGPL-3.0-only
"""Single-frame Evo replay. Only the Lightning-compatible FP32 loop uses this."""
import copy

import torch
import triton
import triton.language as tl

from ai2pot.fromcc import mtpr_evo


@triton.jit
def _update(p, g, first, second, step, slots, mask, scale, lr, ok,
            beta1: tl.constexpr, beta2: tl.constexpr, eps: tl.constexpr,
            decay: tl.constexpr):
    t = tl.load(step) + 1.
    grad = tl.load(g + slots, mask, 0.) * scale
    a = tl.load(first + slots, mask, 0.)
    b = tl.load(second + slots, mask, 0.)
    a += (grad - a) * (1. - beta1)
    b = b * beta2 + grad * grad * (1. - beta2)
    inv = lr / (1. - tl.exp(t * tl.log(beta1)))
    denom = tl.sqrt(b) / tl.sqrt(1. - tl.exp(t * tl.log(beta2))) + eps
    value = tl.load(p + slots, mask, 0.) * (1. - decay * lr) - inv * a / denom
    tl.store(p + slots, value, mask & ok)
    tl.store(first + slots, a, mask & ok)
    tl.store(second + slots, b, mask & ok)
    tl.store(step, t, ok)


@triton.jit
def _finish(p0, p1, p2, g0, g1, g2, a0, a1, a2, b0, b1, b2, s0, s1, s2,
            ema, bad, rate, loss, stats, last, totals, cursor,
            N0: tl.constexpr, N1: tl.constexpr, N2: tl.constexpr,
            LIMIT: tl.constexpr, B1: tl.constexpr, B2: tl.constexpr,
            EPS: tl.constexpr, DECAY: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    x = tl.load(g0+i, i < N0, 0.)
    y = tl.load(g1+i, i < N1, 0.)
    z = tl.load(g2+i, i < N2, 0.)
    norm = tl.sqrt(tl.sum(x*x + y*y + z*z, 0))
    old = tl.load(ema)
    avg = tl.where(old != old, norm, .9*old + .1*norm)
    limit = tl.minimum(avg, LIMIT)
    cap = tl.minimum(1., 1.e10/(norm+1.e-6))
    scale = cap * tl.minimum(1., limit/(norm*cap+1.e-6))
    ok = (tl.load(bad) == 0.) & (norm < float("inf"))
    tl.store(bad, tl.where(ok, 0., 1.))
    tl.store(ema, avg)
    k = tl.arange(0, 8)
    values = tl.where(k == 0, tl.load(loss),
                      tl.load(stats+k-1, (k > 0) & (k < 4), 0.))
    values = tl.where(k == 4, norm, tl.where(k == 5, avg, tl.where(k == 6, limit, values)))
    tl.store(last+k, values, k < 7)
    tl.store(totals+k, tl.load(totals+k, k < 7, 0.) + values, k < 7)
    tl.store(cursor, tl.load(cursor) + 1)
    lr = tl.load(rate)
    _update(p0,g0,a0,b0,s0,i,i<N0,scale,lr,ok,B1,B2,EPS,DECAY)
    _update(p1,g1,a1,b1,s1,i,i<N1,scale,lr,ok,B1,B2,EPS,DECAY)
    _update(p2,g2,a2,b2,s2,i,i<N2,scale,lr,ok,B1,B2,EPS,DECAY)


@triton.jit
def _copy(index, src, dst, width: tl.constexpr, i):
    tl.store(dst+i, tl.load(src+index*width+i, i<width, 0), i<width)


@triton.jit
def _gather(cursor, rows, control, n, ids, degree, edges, r, species, e, f, v,
            on, oi, od, oe, orcs, ot, oenergy, oforce, ov,
            A: tl.constexpr, E: tl.constexpr, BLOCK: tl.constexpr):
    # Put the padded coordinates and neighbour indices in separate blocks.
    # One final block copies the remaining (small) fields and targets.
    row = rows + 5 * tl.load(cursor)
    frame = tl.load(row + 4).to(tl.int64)
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    if pid < tl.cdiv(3*E, BLOCK):
        _copy(frame, r, orcs, 3*E, pid*BLOCK+lane)
    elif pid < tl.cdiv(3*E, BLOCK) + tl.cdiv(E, BLOCK):
        _copy(frame, edges, oe, E, (pid-tl.cdiv(3*E, BLOCK))*BLOCK+lane)
    else:
        tl.store(control+lane, tl.load(row+lane, lane < 4, 0.), lane < 4)
        _copy(frame, n, on, 1, lane)
        _copy(frame, ids, oi, A, lane)
        _copy(frame, degree, od, A, lane)
        _copy(frame, species, ot, A, lane)
        _copy(frame, e, oenergy, 1, lane)
        _copy(frame, f, oforce, 3*A, lane)
        _copy(frame, v, ov, 9, lane)


def _evo_plan(loss):
    """Group products by dependency depth instead of polynomial degree.

    Use the compact int2 layout from mtpSchedule.cuh. The two encodings
    differ only in level boundaries. Keep the TT plan for other layouts.
    """
    model = loss.model
    m = model.alpha_moments_count
    if not 128 <= m <= 1024:
        return loss._schedule
    edges = model.alpha_index_times_tensor.tolist()
    depth = [1] * len(model.alpha_index_basic_tensor) + [0] * (m - len(model.alpha_index_basic_tensor))
    for a, b, _, dst in edges:
        if not depth[a] or not depth[b]:
            return loss._schedule
        depth[dst] = max(depth[dst], max(depth[a], depth[b]) + 1)
    plan = torch.zeros(loss._schedule.shape, dtype=torch.int32)
    plan[0] = max(depth)
    plan[1] = 1  # COMPACT, without the legacy polynomial ordering flag
    packed = (2*m + 6) & ~3
    start = 0
    for level in range(2, max(depth) + 1):
        rows = [(a | (b << 10) | (dst << 20), c)
                for a, b, c, dst in edges if depth[dst] == level]
        stop = start + len(rows)
        plan[2 + m + level] = stop
        plan[packed+2*start:packed+2*stop] = torch.tensor(rows, dtype=torch.int32).flatten()
        start = stop
    return plan.to(loss.weights.device)


def _compute(loss, batch, plan, weights):
    if mtpr_evo is None or not loss.cache_sites:
        # The ordinary graph owns its weights, including on warmup. The
        # fallback must read the control row without mutating that storage.
        frame = copy.copy(loss)
        frame.weights = weights
        return frame.compute(batch)
    m = loss.model
    inputs, config = loss._inputs(batch)
    result = mtpr_evo.frame_loss(
        inputs, *config, m.zbl_rmax, m.zbl_typewise_factor,
        m.zbl_cks_tensor, m.zbl_dks_tensor, [*batch[6:], weights], plan)
    return result[0], result[1], result[2:]


class EvoStep:
    """Capture after the regular first step creates the optimizer state."""
    capacity = 64
    unroll = 8

    def __init__(self, graph, opt):
        # Transfer weights, learning rate and frame number together.
        self.control = graph.weights.new_zeros(4)
        self.rows = graph.weights.new_zeros((self.capacity, 5))
        self.cursor = self.rows.new_zeros(1, dtype=torch.int32)
        self.plan = (_evo_plan(graph._loss) if mtpr_evo is not None and graph.cache_sites
                     else None)
        self.single = torch.cuda.CUDAGraph()
        self.multi = torch.cuda.CUDAGraph()
        params = graph.params
        group = opt.param_groups[0]
        state = [opt.state[p] for p in params]
        buffers = [s[k] for k in ('exp_avg', 'exp_avg_sq', 'step') for s in state]
        sizes = [p.numel() for p in params]
        block = triton.next_power_of_2(max(sizes))
        stream = graph._stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.no_grad():
            def record(warm):
                batch = [torch.empty_like(src[:1]) for src in graph.data]
                atoms, edges = batch[1].numel(), batch[3].numel()
                grid = triton.cdiv(3*edges, 1024) + triton.cdiv(edges, 1024) + 1
                _gather[(grid,)](self.cursor, self.rows, self.control, *graph.data, *batch,
                                 atoms, edges, 1024)
                loss, stats, grads = _compute(graph._loss, batch, self.plan, self.control[:3])
                # The warmup must never modify live state. Keep read-only
                # inputs at their real alignments for Triton specialization.
                def writable(v):
                    return v.clone() if warm else v

                outputs = [*map(writable, params), *grads, *map(writable, buffers),
                           writable(graph.ema), writable(graph.found_inf),
                           self.control[3:4], loss, stats, writable(graph.last_metrics),
                           writable(graph.totals), writable(self.cursor)]
                _finish[(1,)](*outputs, *sizes, graph.max_clip_norm, *group['betas'],
                              group['eps'], group['weight_decay'], block, num_warps=8)
            record(True)
            for capture, count in ((self.single, 1), (self.multi, self.unroll)):
                capture.capture_begin()
                try:
                    for _ in range(count):
                        record(False)
                finally:
                    capture.capture_end()
        torch.cuda.current_stream().wait_stream(stream)

    def run(self, rows):
        """Transfer one group of controls, then make one update per row."""
        if rows.ndim != 2 or rows.shape[1] != 5 or not 0 < len(rows) <= self.capacity:
            raise ValueError("Expected one to 64 rows of E/F/V weights, LR and frame")
        self.cursor.zero_()
        self.rows[:len(rows)].copy_(rows, non_blocking=True)
        whole, tail = divmod(len(rows), self.unroll)
        for _ in range(whole):
            self.multi.replay()
        for _ in range(tail):
            self.single.replay()
