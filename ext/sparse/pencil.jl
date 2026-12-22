# For J = [D B; R S], D and B diagonal, put z = τ/σ and
# v = (I + zD) w / σ. Eliminating the first group leaves
# (I + z(S + D) + z²(SD - RB)) w = b₂ - τ R (σI + τD)⁻¹ b₁.
# Right multiplication by D or B scales columns. Both coefficients use
# the existing union pattern. They belong to the shared reduction.
mutable struct _QuadraticPencil
    linear::Vector{Float64}
    quadratic::Vector{Float64}
    norm1::Float64
    norm2::Float64
    degree_limit::Float64
end

function _pencil_reduce!(C, base, dg)
    L, A = C.direct.plan, C.pencil
    a = b = 0.0
    safe = true
    @inbounds for j in eachindex(L.kept)
        d = base[dg[L.removed[j]]]
        q = base[L.pair[j]]
        c1, c2 = abs(d), 0.0
        for k in L.colptr[j]:(L.colptr[j + 1] - 1)
            r, s = L.rslot[k], L.sslot[k]
            u = iszero(r) ? 0.0 : base[r]
            v = iszero(s) ? 0.0 : base[s]
            A.linear[k] = L.rowval[k] == j ? v + d : v
            vd, uq = v * d, u * q
            # A large z can magnify a product lost to underflow.
            safe &= iszero(v) || iszero(d) || abs(vd) >= floatmin(Float64)
            safe &= iszero(u) || iszero(q) || abs(uq) >= floatmin(Float64)
            A.quadratic[k] = vd - uq
            c1 += abs(v)
            c2 += abs(vd) + abs(uq)
        end
        a = max(a, c1)
        b = max(b, c2)
    end
    A.norm1, A.norm2 = a, safe ? b : Inf
    return nothing
end

# With E = z A₁ + z² A₂, the residual of the degree-k geometric
# polynomial is (-E)^(k+1) times the RHS. Use a conservative 1-norm
# bound and spend at most seventeen sparse products per right-hand side.
function _pencil_degree(A, z)
    t = abs(z)
    t >= floatmin(Float64) || return -1
    ρ = t * (A.norm1 + t * A.norm2)
    ρ <= 1 / 8 || return -1
    k = 0
    err = ρ
    while err > eps(Float64) / 4
        err *= ρ
        k += 1
        k > A.degree_limit && return -1
    end
    return k
end

# Horner evaluation of I - E + E² ... using the packed entries of -E.
function _pencil_solve!(C, b)
    x, work = C.iterate, C.work
    L = C.direct.plan
    y = b
    for _ in 1:C.degree
        copyto!(x, b)
        @inbounds for j in eachindex(y)
            v = y[j]
            for k in L.colptr[j]:(L.colptr[j + 1] - 1)
                x[L.rowval[k]] += C.values[k] * v
            end
        end
        y = x
        x, work = work, x
    end
    @inbounds for j in eachindex(b)
        b[j] = C.scale[j] * y[j]
    end
    return nothing
end
