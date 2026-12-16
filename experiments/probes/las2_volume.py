"""Inference-only fused LAS2 correlation. Avoid the B*C*D*H*W unfold/flip/product."""
import triton
import triton.language as tl


@triton.jit
def _correlation(left, right, out, W: tl.constexpr, HW: tl.constexpr,
                 D: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    # Each program owns contiguous pixels in one (batch, group, disparity) slice.
    group = tl.program_id(2)
    shift = tl.program_id(1)
    pixel = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    good = (pixel < HW) & (pixel % W >= shift)
    base = group*K*HW + pixel
    total = tl.full((BLOCK,), 0, tl.float32)
    for i in tl.static_range(K):
        a = tl.load(left + base + i*HW, good, 0.)
        b = tl.load(right + base + i*HW - shift, good, 0.)
        total += (a*b).to(tl.float32)
    tl.store(out + (group*D + shift)*HW + pixel, total/K, pixel < HW)


def correlation(left, right, maxdisp, num_groups):
    n, c, h, w = left.shape
    if c % num_groups or right.shape != left.shape:
        raise ValueError('Invalid LAS2 feature shapes')
    out = left.new_empty((n, num_groups, maxdisp, h, w))
    block = 256
    grid = (triton.cdiv(h*w, block), maxdisp, n*num_groups)
    _correlation[grid](left.contiguous(), right.contiguous(), out, w, h*w, maxdisp,
                       c//num_groups, block, enable_fp_fusion=False)
    return out
