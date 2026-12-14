"""Direction-preserving joint correction limiter, independent of the task."""


def radial(request,bound):
    if bound<=0.:
        raise ValueError('Nonpositive adjustment range')
    peak = request.abs().amax(dim=-1,keepdim=True)
    return request*(bound/peak.clamp_min(bound))
