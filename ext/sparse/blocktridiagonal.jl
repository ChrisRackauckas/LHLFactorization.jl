# Each cell has N local variables paired with N coupled variables. Eliminating
# the first group leaves a block-tridiagonal system with blocks of order N.
const _Vec{N} = NTuple{N, Float64}
const _Mat{N} = NTuple{N, _Vec{N}}

struct _ChainPlan
    step::Int
    stride::Int
    slots::Array{Int, 3}
    pair::Array{Int, 3}
end

@inline _node(k, m, d, byfield) = byfield ? reverse(fldmod1(k, m)) : fldmod1(k, 2d)

function _chain_layout(cp, rows, m, d, byfield)
    links = 0
    for col in 1:(2d * m)
        j, c = _node(col, m, d, byfield)
        for p in cp[col]:(cp[col + 1] - 1)
            i, r = _node(rows[p], m, d, byfield)
            abs(j - i) <= 1 || return false
            if r <= d
                j == i && (c == r || c == r + d) || return false
            elseif i != j
                links += 1
            end
        end
    end
    # Dense block updates are expensive when few variables cross a cell
    # boundary. Use diagonal neighbor blocks as the minimum average fill.
    return links >= 2d * (m - 1)
end

function _chain_plan(cp, rows)
    n = length(cp) - 1
    # As in the small-block solve, specialize only the small tuple widths.
    for d in 1:8
        m, rem = divrem(n, 2d)
        m >= 2 && rem == 0 || continue
        byfield = _chain_layout(cp, rows, m, d, true)
        byfield || _chain_layout(cp, rows, m, d, false) || continue
        slots = zeros(Int, 2d^2, 3, m)
        pair = zeros(Int, 2, d, m)
        for col in 1:n
            j, c = _node(col, m, d, byfield)
            for p in cp[col]:(cp[col + 1] - 1)
                i, r = _node(rows[p], m, d, byfield)
                if r <= d
                    pair[c <= d ? 1 : 2, r, i] = p
                else
                    slots[r - d + d * (c - 1), j - i + 2, i] = p
                end
            end
        end
        return _ChainPlan(byfield ? 1 : 2d, byfield ? m : 1, slots, pair)
    end
    return nothing
end

struct _ChainFactors{N}
    plan::_ChainPlan
    pinv::Vector{_Vec{N}}
    q::Vector{_Vec{N}}
    position::Matrix{_Mat{N}}
    lower::Vector{_Mat{N}}
    inverse::Vector{_Mat{N}}
    upper::Vector{_Mat{N}}
    work::Vector{_Vec{N}}
    scratch::Matrix{Float64}
end

function _chain_factors(plan, TG)
    (plan === nothing || TG !== Float64) && return nothing
    return _chain_factors(plan, Val(size(plan.pair, 2)))
end

function _chain_factors(plan, ::Val{N}) where {N}
    n = size(plan.slots, 3)
    return _ChainFactors{N}(
        plan, Vector{_Vec{N}}(undef, n), Vector{_Vec{N}}(undef, n),
        Matrix{_Mat{N}}(undef, 3, n), Vector{_Mat{N}}(undef, n), Vector{_Mat{N}}(undef, n),
        Vector{_Mat{N}}(undef, n), Vector{_Vec{N}}(undef, n), Matrix{Float64}(undef, N, 2N)
    )
end

@inline _vsub(a, b) = map(-, a, b)
@inline function _mv(A, v::NTuple{N, T}) where {N, T}
    return ntuple(Val(N)) do i
        y = A[N][i] * v[N]
        for j in (N - 1):-1:1
            y = muladd(A[j][i], v[j], y)
        end
        y
    end
end
@inline _mm(A, B) = map(v -> _mv(A, v), B)
@inline _maxabs(A) = maximum(v -> maximum(abs, v), A)
@inline _cross(a, b) = (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])
# Partially pivoted Gauss-Jordan on a preallocated augmented matrix.
function _inverse(A::_Mat{N}, W) where {N}
    @inbounds begin
        for j in 1:N, i in 1:N
            W[i, j] = A[j][i]
            W[i, j + N] = i == j
        end
        for k in 1:N
            p = k
            for i in (k + 1):N
                abs(W[i, k]) > abs(W[p, k]) && (p = i)
            end
            # Swap the pivot column too. Its lower entries are the multipliers.
            d = inv(W[p, k])
            for j in k:(2N)
                W[k, j], W[p, j] = W[p, j], W[k, j]
                W[k, j] *= d
            end
            for i in 1:N
                i == k && continue
                a = W[i, k]
                for j in (k + 1):2N
                    W[i, j] = muladd(-a, W[k, j], W[i, j])
                end
            end
        end
        return ntuple(j -> ntuple(i -> W[i, N + j], Val(N)), Val(N))
    end
end

@inline _inverse(A::_Mat{1}, W) = ((inv(A[1][1]),),)

@inline function _inverse(A::_Mat{3}, W)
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
    for j in eachindex(A), i in eachindex(A)
        abs(A[j][i] - (j == i)) <= tol || return false
    end
    return true
end

@inline _entry(values, k, τ) = iszero(k) ? 0.0 : τ * (@inbounds values[k])

# For P*x + Q*v = a, substitute x = inv(P)*a - inv(P)*Q*v.
# Cache the local elimination terms for subsequent right-hand sides.
@inline function _chain_band!(C::_ChainFactors{N}, values, i, band, σ, τ) where {N}
    j = i + band - 2
    slots = C.plan.slots
    @inbounds begin
        R = ntuple(c -> ntuple(r -> _entry(values, slots[r + N * (c - 1), band, i], τ), Val(N)), Val(N))
        S = ntuple(c -> ntuple(r -> _entry(values, slots[r + N * (c + N - 1), band, i], τ) + (band == 2 && r == c ? σ : 0.0), Val(N)), Val(N))
        C.position[band, i] = map((v, d) -> map(x -> x * d, v), R, C.pinv[j])
        RQ = map((v, q) -> map(y -> y * q, v), R, C.q[j])
        return map(_vsub, S, RQ), max(_maxabs(S), _maxabs(RQ))
    end
end

@inline function _chain_norminf(A)
    return maximum(i -> sum(col -> abs(col[i]), A), eachindex(A))
end

function _chain_shift!(C::_ChainFactors{N}, values, F) where {N}
    σ, τ = F.σ, F.τ
    slots = C.plan.pair
    n = length(C.pinv)
    limit = inv(cbrt(eps(Float64)))
    # Bound growth across the two solves together. In particular the
    # local correction multiplies an already amplified solution by q.
    qmax = posmax = lowermax = uppermax = 1.0
    @inbounds for i in 1:n
        d = ntuple(k -> σ + _entry(values, slots[1, k, i], τ), Val(N))
        e = ntuple(k -> _entry(values, slots[2, k, i], τ), Val(N))
        p = map(inv, d)
        maximum(abs, p) * max(maximum(abs, d), maximum(abs, e)) < limit || return false
        C.pinv[i] = p
        C.q[i] = map(*, p, e)
        qmax = max(qmax, maximum(abs, C.q[i]))
    end
    @inbounds for i in 1:n
        D, scale = _chain_band!(C, values, i, 2, σ, τ)
        posmax = max(posmax, _chain_norminf(C.position[2, i]))
        if i > 1
            L, _ = _chain_band!(C, values, i, 1, σ, τ)
            posmax = max(posmax, _chain_norminf(C.position[1, i]))
            C.lower[i] = _mm(L, C.inverse[i - 1])
            lowermax = max(lowermax, _chain_norminf(C.lower[i]))
            D = map(_vsub, D, _mm(L, C.upper[i - 1]))
        end
        # Reject nearly singular Schur complements and excessive growth.
        B = _inverse(D, C.scratch)
        _maxabs(B) * max(scale, _maxabs(D)) < limit || return false
        _near_identity(_mm(D, B)) && _near_identity(_mm(B, D)) || return false
        C.inverse[i] = B
        if i < n
            U, _ = _chain_band!(C, values, i, 3, σ, τ)
            posmax = max(posmax, _chain_norminf(C.position[3, i]))
            C.upper[i] = _mm(B, U)
            uppermax = max(uppermax, _chain_norminf(C.upper[i]))
        end
        qmax * posmax * lowermax * uppermax < limit || return false
    end
    return true
end

@inline _getvec(x, k, s, ::Val{N}) where {N} = ntuple(i -> @inbounds(x[k + (i - 1) * s]), Val(N))
@inline function _putvec!(x, k, s, v)
    @inbounds for i in eachindex(v)
        x[k + (i - 1) * s] = v[i]
    end
    return nothing
end

function _chain_solve!(x, C::_ChainFactors{N}) where {N}
    h, s = C.plan.step, C.plan.stride
    n = length(C.work)
    @inbounds for i in 1:n
        k = 1 + (i - 1) * h
        b = _vsub(_getvec(x, k + N * s, s, Val(N)), _mv(C.position[2, i], _getvec(x, k, s, Val(N))))
        if i > 1
            b = _vsub(b, _mv(C.position[1, i], _getvec(x, k - h, s, Val(N))))
            b = _vsub(b, _mv(C.lower[i], C.work[i - 1]))
        end
        if i < n
            b = _vsub(b, _mv(C.position[3, i], _getvec(x, k + h, s, Val(N))))
        end
        C.work[i] = b
    end
    v = ntuple(_ -> 0.0, Val(N))
    @inbounds for i in n:-1:1
        k = 1 + (i - 1) * h
        y = _mv(C.inverse[i], C.work[i])
        v = i == n ? y : _vsub(y, _mv(C.upper[i], v))
        pos = _vsub(map(*, C.pinv[i], _getvec(x, k, s, Val(N))), map(*, C.q[i], v))
        _putvec!(x, k, s, pos)
        _putvec!(x, k + N * s, s, v)
    end
    return x
end

function _chain_columns!(P, C::_ChainFactors, m)
    for j in 1:m
        _chain_solve!(view(P, :, j), C)
    end
    return nothing
end
