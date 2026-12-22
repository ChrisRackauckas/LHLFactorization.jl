# A simultaneous row/column permutation gives [P Q; R S], with P and Q
# diagonal. The remaining graph need not be a chain. A single merge of the
# paired CSC columns maps R and S onto the union pattern of S - R/P * Q.
struct _SchurPlan
    removed::Vector{Int}
    kept::Vector{Int}
    pair::Vector{Int}
    colptr::Vector{Int}
    rowval::Vector{Int}
    rslot::Vector{Int}
    sslot::Vector{Int}
end

function _schur_pairs(cp, rows)
    n = length(cp) - 1
    iseven(n) || return nothing
    # Positive entries are the sole off-diagonal column of a row.
    partner = zeros(Int, n)
    for j in 1:n, k in cp[j]:(cp[j + 1] - 1)
        i = rows[k]
        i == j && continue
        partner[i] = iszero(partner[i]) ? j : -1
    end
    kept = findall(<(0), partner)
    length(kept) == n ÷ 2 || return nothing
    index = zeros(Int, n)
    index[kept] .= eachindex(kept)
    removed = zeros(Int, length(kept))
    for (i, col) in pairs(partner)
        col < 0 && continue
        col > 0 || return nothing
        j = index[col]
        iszero(j) && return nothing
        iszero(removed[j]) || return nothing
        removed[j] = i
    end
    return (; removed, kept, index)
end

function _schur_plan(cp, rows, pairing)
    (; removed, kept, index) = pairing
    n = length(cp) - 1
    pair = similar(kept)
    colptr = [1]
    rowval, rslot, sslot = Int[], Int[], Int[]
    for j in eachindex(kept)
        a, b = removed[j], kept[j]
        r, s = cp[a], cp[b]
        while r < cp[a + 1] || s < cp[b + 1]
            ir = r < cp[a + 1] ? rows[r] : n + 1
            is = s < cp[b + 1] ? rows[s] : n + 1
            i = min(ir, is)
            if i == a
                pair[j] = s
            else
                push!(rowval, index[i])
                push!(rslot, ir == i ? r : 0)
                push!(sslot, is == i ? s : 0)
            end
            r += ir == i
            s += is == i
        end
        push!(colptr, length(rowval) + 1)
    end
    return _SchurPlan(removed, kept, pair, colptr, rowval, rslot, sslot)
end

mutable struct _SchurFactors{T, K}
    plan::_SchurPlan
    lu::K
    values::Vector{T}
    multipliers::Vector{T}
    pinv::Vector{T}
    qscaled::Vector{T}
    rhs::Vector{T}
    active::Bool
    pencil::_QuadraticPencil
    degree::Int
    scale::Vector{T}
    iterate::Vector{T}
    work::Vector{T}
end

function _schur_factors(::Type{T}, sym, shared = nothing) where {T}
    plan = sym.schur
    isnothing(plan) && return nothing
    n = length(plan.kept)
    values = zeros(T, length(plan.rowval))
    lu = _new_lu(sym, plan.colptr, plan.rowval, values)
    a() = Vector{Float64}(undef, length(values))
    pencil = isnothing(shared) ? _QuadraticPencil(a(), a(), Inf, Inf) : shared.pencil
    return _SchurFactors(plan, lu, values, similar(values), zeros(T, n), zeros(T, n), zeros(T, n), false, pencil, -1, zeros(T, n), zeros(T, n), zeros(T, n))
end

# Eliminate each local row in its own column. Reject unsafe pivots and
# excessive growth before handing off to the sparse solver. The ordinary
# full-system LU remains available even when the reduced matrix is singular.
function _schur_shift!(C, base, sym, σ, τ, reuse)
    L = C.plan
    dg = sym.ludiag[1]
    limit = inv(cbrt(eps(Float64)))
    # A polynomial shift supplies no pivots for the next factorization.
    reuse &= C.degree < 0
    z = iszero(σ) ? zero(τ) : τ / σ
    degree = iszero(σ) || !isfinite(inv(σ)) ? -1 : _pencil_degree(C.pencil, z)
    C.degree = degree
    recovery = elimination = 1.0
    @inbounds for j in eachindex(L.kept)
        d = τ * base[dg[L.removed[j]]]
        p = σ + d
        q = τ * base[L.pair[j]]
        isfinite(p) && abs(p) > max(abs(σ), abs(d), abs(q)) / limit || return false
        # Normalize the local equation before back substitution. The
        # product q*y can overflow even though (q/p)*y is small.
        ip = inv(p)
        isfinite(ip) || return false
        C.pinv[j], C.qscaled[j] = ip, q * ip
        recovery = max(recovery, abs(C.qscaled[j]))
        if degree >= 0
            C.scale[j] = (1 + z * base[dg[L.removed[j]]]) / σ
            isfinite(C.scale[j]) || return false
        end
        scale = column = 0.0
        for k in L.colptr[j]:(L.colptr[j + 1] - 1)
            r, s = L.rslot[k], L.sslot[k]
            m = iszero(r) ? zero(p) : (τ * base[r]) * ip
            elimination = max(elimination, abs(m))
            C.multipliers[k] = m
            if degree >= 0
                C.values[k] = -z * (C.pencil.linear[k] + z * C.pencil.quadratic[k])
                continue
            end
            v = iszero(s) ? zero(p) : τ * base[s]
            v += L.rowval[k] == j ? σ : zero(p)
            correction = m * q
            scale = max(scale, abs(v), abs(correction))
            t = v - correction
            column = max(column, abs(t))
            isfinite(t) || return false
            C.values[k] = t
        end
        # A roundoff-sized column can hide a singular original system.
        degree >= 0 || column > 8eps(Float64) * scale || return false
        # Recovery amplifies errors made in the elimination, including
        # errors from reusing pivots on the reduced matrix.
        recovery * elimination < limit || return false
    end
    degree >= 0 && return true
    _, healthy = _factor_lu!(C.lu, C.values, reuse, sym.lurepivot)
    return healthy
end

function _schur_solve!(x, C)
    L = C.plan
    b = C.rhs
    @inbounds for i in eachindex(b)
        b[i] = x[L.kept[i]]
    end
    @inbounds for j in eachindex(b)
        v = x[L.removed[j]]
        for k in L.colptr[j]:(L.colptr[j + 1] - 1)
            b[L.rowval[k]] -= C.multipliers[k] * v
        end
    end
    if C.degree >= 0
        _pencil_solve!(C)
    else
        PureKLU.solve!(C.lu, b; check = false)
    end
    @inbounds for j in eachindex(b)
        i = L.removed[j]
        x[i] = C.pinv[j] * x[i] - C.qscaled[j] * b[j]
        x[L.kept[j]] = b[j]
    end
    return x
end
