mutable struct _SchurFactors{T}
    direct::PureKLU.SchurKLU{T}
    active::Bool
    pencil::_QuadraticPencil
    degree::Int
    values::Vector{T}
    scale::Vector{T}
    iterate::Vector{T}
    work::Vector{T}
end

function _schur_factors(::Type{T}, sym, shared = nothing) where {T}
    factors = Vector{Union{Nothing, _SchurFactors{T}}}(undef, sym.nlu)
    for k in eachindex(sym.kind)
        sym.kind[k] == KIND_LU || continue
        l = sym.kidx[k]
        factors[l] = _schur_workspace(T, sym, l, sym.est[k], isnothing(shared) ? nothing : shared[l])
    end
    return factors
end

function _schur_workspace(::Type{T}, sym, l, estimate, shared) where {T}
    plan = sym.schur[l]
    isnothing(plan) && return nothing
    n, nz = length(plan.kept), length(plan.rowval)
    direct = PureKLU.SchurKLU(
        plan, T; scale = sym.luscale, tol = sym.lutol,
        repivot = sym.lurepivot, fully_preallocated = sym.luprealloc < 0 ? nothing : sym.luprealloc > 0
    )
    pencil = if isnothing(shared)
        limit = _pencil_limit(direct, estimate, sym.solves_per_shift, sym.costs)
        _QuadraticPencil(zeros(nz), zeros(nz), Inf, Inf, limit)
    else
        shared.pencil
    end
    return _SchurFactors(direct, false, pencil, -1, zeros(T, nz), zeros(T, n), zeros(T, n), zeros(T, n))
end

function _schur_shift!(C, w, base, dg, σ, τ)
    z = iszero(σ) ? zero(τ) : τ / σ
    degree = iszero(σ) || !isfinite(inv(σ)) ? -1 : _pencil_degree(C.pencil, z)
    C.degree = degree
    PureKLU.schur_factor!(
        C.direct, w; factor = degree < 0, reuse_pivots = C.active,
        pivot_scale = abs(σ)
    ) || return false
    degree < 0 && return true
    L = C.direct.plan
    @inbounds for j in eachindex(L.kept)
        C.scale[j] = (1 + z * base[dg[L.removed[j]]]) / σ
        isfinite(C.scale[j]) || return false
    end
    @inbounds for k in eachindex(C.values)
        C.values[k] = -z * (C.pencil.linear[k] + z * C.pencil.quadratic[k])
    end
    return true
end

function _schur_solve!(x, C)
    C.degree < 0 && return ldiv!(C.direct, x)
    return PureKLU.schur_ldiv!(C.direct, x) do b
        _pencil_solve!(C, b)
    end
end

function _lu_solve!(F, l, x)
    C = F.schur[l]
    if !isnothing(C) && C.active
        if x isa AbstractVector
            _schur_solve!(x, C)
        else
            for b in eachcol(x)
                _schur_solve!(b, C)
            end
        end
    else
        PureKLU.solve!(F.lu[l], x; check = false)
    end
    return x
end
