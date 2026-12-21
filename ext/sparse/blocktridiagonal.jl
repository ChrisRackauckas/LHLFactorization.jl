# A mechanical chain has three positions and three velocities per node.
# The position equations couple each coordinate only to its own velocity;
# the remaining rows may couple to every variable of either neighbor.
const _Vec3 = NTuple{3, Float64}
const _Mat3 = NTuple{3, _Vec3}  # columns

struct _ChainPlan
    step::Int
    stride::Int
    slots::Array{Int, 3}
end

# Validate the stored graph before allocating slots. Most inputs fail early.
@inline _node(k, m, byfield) = byfield ? reverse(fldmod1(k, m)) : fldmod1(k, 6)

function _chain_layout(cp, rows, m, byfield)
    for col in 1:(6m)
        j, c = _node(col, m, byfield)
        for p in cp[col]:(cp[col + 1] - 1)
            i, r = _node(rows[p], m, byfield)
            abs(j - i) <= 1 || return false
            r <= 3 && (j != i || !(c == r || c == r + 3)) && return false
        end
    end
    return true
end

function _chain_plan(cp, rows)
    n = length(cp) - 1
    n >= 12 && n % 6 == 0 || return nothing
    m = n ÷ 6
    byfield = _chain_layout(cp, rows, m, true)
    byfield || _chain_layout(cp, rows, m, false) || return nothing
    # Slots 1:18 store the 3×6 lower equations for each of the three bands.
    # Slots 19 and 20 store the two diagonal coefficients per coordinate.
    slots = zeros(Int, 20, 3, m)
    for col in 1:n
        j, c = _node(col, m, byfield)
        for p in cp[col]:(cp[col + 1] - 1)
            i, r = _node(rows[p], m, byfield)
            if r <= 3
                slots[c <= 3 ? 19 : 20, r, i] = p
            else
                slots[r - 3 + 3 * (c - 1), j - i + 2, i] = p
            end
        end
    end
    return _ChainPlan(byfield ? 1 : 6, byfield ? m : 1, slots)
end

struct _ChainFactors
    plan::_ChainPlan
    pinv::Vector{_Vec3}
    q::Vector{_Vec3}
    position::Matrix{_Mat3}
    lower::Vector{_Mat3}
    inverse::Vector{_Mat3}
    upper::Vector{_Mat3}
    work::Vector{_Vec3}
end

function _chain_factors(plan, TG)
    (plan === nothing || TG !== Float64) && return nothing
    n = size(plan.slots, 3)
    return _ChainFactors(
        plan, Vector{_Vec3}(undef, n), Vector{_Vec3}(undef, n),
        Matrix{_Mat3}(undef, 3, n), Vector{_Mat3}(undef, n), Vector{_Mat3}(undef, n),
        Vector{_Mat3}(undef, n), Vector{_Vec3}(undef, n)
    )
end

@inline _vsub(a, b) = map(-, a, b)
@inline _mv(A, v) = ntuple(i -> muladd(A[1][i], v[1], muladd(A[2][i], v[2], A[3][i] * v[3])), Val(3))
@inline _mm(A, B) = map(v -> _mv(A, v), B)
@inline _maxabs(A) = maximum(v -> maximum(abs, v), A)
@inline _cross(a, b) = (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])
@inline function _inverse3(A)
    # Scale before forming cofactors so a large, well-conditioned block
    # cannot overflow the determinant and silently return a zero inverse.
    s = inv(_maxabs(A))
    a, b, c = map(v -> map(x -> x * s, v), A)
    x, y, z = _cross(b, c), _cross(c, a), _cross(a, b)
    d = s / (a[1] * x[1] + a[2] * x[2] + a[3] * x[3])
    return ntuple(i -> (x[i] * d, y[i] * d, z[i] * d), Val(3))
end

# The determinant can lose accuracy through cancellation even when the
# full chain is well conditioned. The inverse acts on both sides in the
# block sweep, so test both products before committing to this pivot.
@inline function _near_identity(A)
    tol = 64eps(Float64)
    for j in 1:3, i in 1:3
        abs(A[j][i] - (j == i)) <= tol || return false
    end
    return true
end

@inline _entry(values, k, τ) = iszero(k) ? 0.0 : τ * (@inbounds values[k])

# For P*x + Q*v = a, substitute x = inv(P)*a - inv(P)*Q*v.
# Cache the position terms for subsequent right-hand sides.
@inline function _chain_band!(C, values, i, band, σ, τ)
    j = i + band - 2
    slots = C.plan.slots
    @inbounds begin
        R = ntuple(c -> ntuple(r -> _entry(values, slots[r + 3 * (c - 1), band, i], τ), Val(3)), Val(3))
        S = ntuple(c -> ntuple(r -> _entry(values, slots[r + 3 * (c + 2), band, i], τ) + (band == 2 && r == c ? σ : 0.0), Val(3)), Val(3))
        C.position[band, i] = map((v, d) -> map(x -> x * d, v), R, C.pinv[j])
        RQ = map((v, q) -> map(y -> y * q, v), R, C.q[j])
        return map(_vsub, S, RQ), max(_maxabs(S), _maxabs(RQ))
    end
end

@inline function _norminf3(A)
    return maximum(i -> abs(A[1][i]) + abs(A[2][i]) + abs(A[3][i]), 1:3)
end

function _chain_shift!(C, values, σ, τ)
    slots = C.plan.slots
    n = length(C.pinv)
    limit = inv(cbrt(eps(Float64)))
    # Bound growth across the two solves together. In particular the
    # position correction multiplies an already amplified velocity by q.
    qmax = posmax = lowermax = uppermax = 1.0
    @inbounds for i in 1:n
        d = ntuple(k -> σ + _entry(values, slots[19, k, i], τ), Val(3))
        e = ntuple(k -> _entry(values, slots[20, k, i], τ), Val(3))
        p = map(inv, d)
        maximum(abs, p) * max(maximum(abs, d), maximum(abs, e)) < limit || return false
        C.pinv[i] = p
        C.q[i] = map(*, p, e)
        qmax = max(qmax, maximum(abs, C.q[i]))
    end
    @inbounds for i in 1:n
        D, scale = _chain_band!(C, values, i, 2, σ, τ)
        posmax = max(posmax, _norminf3(C.position[2, i]))
        if i > 1
            L, _ = _chain_band!(C, values, i, 1, σ, τ)
            posmax = max(posmax, _norminf3(C.position[1, i]))
            C.lower[i] = _mm(L, C.inverse[i - 1])
            lowermax = max(lowermax, _norminf3(C.lower[i]))
            D = map(_vsub, D, _mm(L, C.upper[i - 1]))
        end
        # Reject nearly singular Schur complements and excessive growth.
        B = _inverse3(D)
        _maxabs(B) * max(scale, _maxabs(D)) < limit || return false
        _near_identity(_mm(D, B)) && _near_identity(_mm(B, D)) || return false
        C.inverse[i] = B
        if i < n
            U, _ = _chain_band!(C, values, i, 3, σ, τ)
            posmax = max(posmax, _norminf3(C.position[3, i]))
            C.upper[i] = _mm(B, U)
            uppermax = max(uppermax, _norminf3(C.upper[i]))
        end
        qmax * posmax * lowermax * uppermax < limit || return false
    end
    return true
end

@inline _get3(x, k, s) = @inbounds (x[k], x[k + s], x[k + 2s])
@inline function _put3!(x, k, s, v)
    @inbounds x[k], x[k + s], x[k + 2s] = v
    return nothing
end

function _chain_solve!(x, C)
    h, s = C.plan.step, C.plan.stride
    n = length(C.work)
    @inbounds for i in 1:n
        k = 1 + (i - 1) * h
        b = _vsub(_get3(x, k + 3s, s), _mv(C.position[2, i], _get3(x, k, s)))
        if i > 1
            b = _vsub(b, _mv(C.position[1, i], _get3(x, k - h, s)))
            b = _vsub(b, _mv(C.lower[i], C.work[i - 1]))
        end
        if i < n
            b = _vsub(b, _mv(C.position[3, i], _get3(x, k + h, s)))
        end
        C.work[i] = b
    end
    v = (0.0, 0.0, 0.0)
    @inbounds for i in n:-1:1
        k = 1 + (i - 1) * h
        y = _mv(C.inverse[i], C.work[i])
        v = i == n ? y : _vsub(y, _mv(C.upper[i], v))
        pos = _vsub(map(*, C.pinv[i], _get3(x, k, s)), map(*, C.q[i], v))
        _put3!(x, k, s, pos)
        _put3!(x, k + 3s, s, v)
    end
    return x
end
