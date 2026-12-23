# LHLFactorization.jl

LHLFactorization reduces a dense square matrix `J` to upper Hessenberg form once and reuses
that reduction for a whole family of shifted systems `(σI + τJ) x = b`. The reduction is
`O(n³)` and happens once; loading a new shift and solving a right-hand side are both
`O(n²)`. That is the trade an implicit ODE solver wants, where `γ` moves every step while
`J` is held for tens of steps.

## Solve shifted systems

```@example quickstart
using LHLFactorization, LinearAlgebra

J = randn(40, 40)
b = randn(40)
ws = lhl(J)                        # O(n³), once

for γ in (0.01, 0.02, 0.04)
    lhl_shift!(ws, 1.0, -γ)        # O(n²), per shift: builds I - γJ
    x = lhl_ldiv!(copy(b), ws)     # O(n²), per right-hand side
    @assert (I - γ * J) * x ≈ b
end
```

A workspace is reused for a new matrix with [`lhl!`](@ref) and for many right-hand sides
with [`lhl_ldiv!`](@ref). [`lhl_reduce!`](@ref) is the non-keyword reduction entry point,
and [`applyZ!`](@ref) / [`applyZinv!`](@ref) apply the similarity transformation itself.

## Backward error and refinement

The similarity `Z` is not orthogonal, so the raw solve's backward error carries a factor
`κ(Z)` that an LU does not have. One step of [`lhl_refine!`](@ref) buys it back for the
price of a matvec and a second `O(n²)` solve.

```@example quickstart
γ = 0.05
A = I - γ * J
lhl_shift!(ws, 1.0, -γ)
x = lhl_ldiv!(copy(b), ws)
lhl_refine!(x, A, b, ws, 1)
@assert A * x ≈ b
```

## Adjoint solves

The reduction already contains everything an adjoint solve needs: `W = Z G Z⁻¹` gives
`Wᴴ = Z⁻ᴴ Gᴴ Zᴴ`, so [`lhl_ldivH!`](@ref) solves `Wᴴ x = b` in the same three `O(n²)`
phases against the same reduction and the same shift LU — nothing is refactorized. That
is what a reverse-mode sweep through a stiff solve wants on its backward pass.
[`lhl_refineH!`](@ref) refines it (the residual is formed with a lazy `A'`), and
[`applyZH!`](@ref) / [`applyZinvH!`](@ref) apply the adjoint similarity on its own. On a
real reduction `Zᴴ = Zᵀ` stays real even under a complex shift; only the shifted half
conjugates.

```@example quickstart
lhl_shift!(ws, 1.0, -γ)
xh = lhl_ldivH!(copy(b), ws)
lhl_refineH!(xh, A, b, ws, 1)
@assert A' * xh ≈ b
```

## Complex shifts on a real reduction

A Radau-type implicit Runge–Kutta step needs one real and one complex shift against the
same real Jacobian. Passing `shift = Complex{T}` keeps the `O(n³)` reduction real and makes
only the `O(n²)` shifted half complex. An [`LHLShift`](@ref) is the shift-dependent half on
its own, so several shifts can be held against one reduction at the same time and passed
explicitly to the three-argument [`lhl_shift!`](@ref) and [`lhl_ldiv!`](@ref).

```@example quickstart
ws = lhl(J; shift = ComplexF64)        # real reduction, complex shifts
lhl_shift!(ws, 1.0, -0.05 + 0.02im)
z = lhl_ldiv!(ComplexF64.(b), ws)
@assert (I - (0.05 - 0.02im) * J) * z ≈ b

wr = lhl(J)                            # a real workspace ...
sh = LHLShift{ComplexF64}(wr)          # ... with an extra complex shift alongside it
lhl_shift!(wr, 1.0, -0.05)             # real shift, into wr.shift
lhl_shift!(sh, wr, 1.0, -0.05 + 0.02im)   # complex shift, into sh
xr = lhl_ldiv!(copy(b), wr)
xc = lhl_ldiv!(ComplexF64.(b), sh, wr)
@assert (I - 0.05 * J) * xr ≈ b
@assert (I - (0.05 - 0.02im) * J) * xc ≈ b
```

## Threading

The blocked reduction (on AVX2 x86-64 `n ≥ 500` for `Float64`, `n ≥ 512` for `ComplexF64`,
`n ≥ 1024` for `Float32` and `ComplexF32`; on AVX-512 `n ≥ 1280` / `1152` / `1920` / `1664`;
on aarch64 `n ≥ 500` / `768` / `576` / `1152`; other element types stay serial) runs on
[Polyester](https://github.com/JuliaSIMD/Polyester.jl) threads
when `thread = Val(true)` — the default — *and* Polyester is loaded. Polyester is a weak
dependency: `using Polyester` loads the `LHLFactorizationPolyesterExt` extension, and
without it (or without `julia -t N`) `Val(true)` silently runs the serial code. `Val(false)`
keeps it single-threaded.

```@example threading
using LHLFactorization, Polyester       # loads LHLFactorizationPolyesterExt

J = randn(600, 600)
ws = lhl(J; thread = Val(true))         # threaded when julia runs with -t N
serial = lhl(J; thread = Val(false))
@assert ws.factors == serial.factors    # bit-identical, whatever the thread count
```

The threaded reduction partitions its work independently of the thread count, so
`factors`, `Lp`, `Ht` and every solve are bit-identical with and without threads. Shifts
and solves are serial and work per right-hand side; nothing in the package reads or sets
the BLAS thread count. A workspace uses its own scratch buffers during a solve, so
concurrent solves need one workspace each.

See the [API reference](api.md) for the complete workspace lifecycle.

## Sparse chains of paired variables

With `SparseArrays` and `PureKLU` loaded, `lhl(J)` analyzes the stored pattern of a
sparse Jacobian. When `kernel = :auto` chooses a single sparse LU block, it also
checks for a chain of cells with `q` local variables followed by `q` coupled
variables, for `q` from 1 through 8. The entries may be ordered by cell or by
field. Each local equation can involve only its own variable and its partner in
the same cell. The remaining equations may couple to every variable in that cell
and either immediate neighbor. A chain with fewer than `2q` stored entries per
interface on average, counting both directions, skips block-tridiagonal
elimination. It can still qualify for sparse Schur elimination. The `probe`
keyword applies only to the ordinary full-block LU cost probe.

For example, the three positions in a mechanical chain pair with three velocities.
In a one-dimensional reaction–diffusion model, each locally bound species can
pair with its mobile concentration. Only the mobile species diffuse.

For a real `Float64` matrix and shift, eliminating the local variables leaves a
block-tridiagonal system with `q × q` blocks. For `m` cells the shifted factorization
costs `O(m q³)` and solving each right-hand side costs `O(m q²)`.
A small pivot or excessive growth sends that shift to PureKLU. The next shift
can use block elimination again. Query [`lhl_chain_active`](@ref) after each
shift to distinguish the two paths. Use `kernel = :lu` to force PureKLU throughout.
As with other sparse inputs, use `lhl!(F, J)` to refresh values on the same pattern
and call `lhl(J)` again if the stored pattern changes.

## Sparse Schur elimination on a mesh

The same local pairing works on a two-dimensional spring mesh. Each position
equation depends only on its own position and velocity. The velocity equations
can couple to any other nodes. A simultaneous permutation of equations and
variables preserves the pairing, so the input can use either field ordering,
node ordering or an arbitrary permutation.

For each irreducible sparse `Float64` block eligible for LU, `kernel = :auto`
looks for these pairs using stored indices, even when the initial Jacobian
values are zero. Each local row must have exactly one off-diagonal entry.
Its column identifies a distinct retained variable, and every retained
variable must have a partner. Each retained row must have at least two
stored off-diagonal entries. Extra stored zeros count as entries.
Automatic selection leaves directed cycles and similarly sparse graphs
on the ordinary path. In a strongly connected reduced graph with `n`
vertices and `n + r` off-diagonal entries, at most `r` vertices have
multiple successors. When `r² ≤ n`, even a dense matrix on those vertices
would have at most `n` entries. This estimate uses stored indices, so a
small number of extra links or explicit zeros does not force elimination.

When a dense reduction is also eligible, the cost model probes fill on the
reduced pattern with a diagonally dominant matrix and accounts for recovery
on each solve. This lets a sparse mesh and a graph with expensive fill
choose different kernels, even in the same block triangular system.

In paired order the shifted matrix has blocks `[P Q; R S]`, where `P` and
`Q` are diagonal. The solver uses
[`PureKLU.SchurKLU`](https://github.com/SciML/PureKLU.jl) to merge the column
patterns of `R` and `S` once per block. The direct solve factors
`S - R * inv(P) * Q` on this pattern and recovers the local variables.
The same elimination and recovery apply when LHL solves the retained
system with a quadratic pencil.
An unsafe local pivot, excessive growth across elimination and recovery,
a reduced row or column lost to cancellation or a failed reduced factorization
selects a fresh LU of that entire block for the shift. When full LU reuses a
pivot order it checks both the lower multipliers and reciprocal pivot growth
before accepting the refactorization. If the fresh pivots
cause excessive growth, the solver retries with strict partial pivoting
for this shift only. Other blocks keep their own factors. The next shift can retry
elimination. The first fallback allocates the full LU on demand unless
`lu_fully_preallocated = true`.

The existing chain solver takes priority on supported chains.
[`lhl_chain_active`](@ref) remains false for sparse Schur solves, so a caller
that skips refinement on a successful chain solve still refines on a mesh.
Use `kernel = :lu` to force full sparse LU for comparison.

### Small shifts on a paired graph

Write the unshifted Jacobian in paired order as `[D B; R S]`, with diagonal
`D` and `B`. For a shift `σI + τJ` with nonzero `σ`, set `z = τ/σ` and
write the retained variables as `v = (I + zD)w/σ`. Eliminating the local
variables gives the quadratic matrix polynomial

```math
[I + z(S + D) + z^2(SD - RB)]w = b_2 - τR(σI + τD)^{-1}b_1.
```

The two coefficient matrices share the reduced column pattern. The solver
computes them once per Jacobian, including when a sibling workspace refreshes
the values. Each workspace keeps its own shifted values and solve buffers.

Let `E = z(S + D) + z²(SD - RB)`. If a column-sum bound `ρ` on the 1-norm
of `E` is at most `1/8`, the solver can apply the geometric inverse polynomial
`I - E + E² - … + (-E)^k` without a numeric factorization. It chooses the
smallest degree with `ρ^(k+1) ≤ eps(Float64)/4`, at most 17 sparse products
per right-hand side. This bounds the relative truncation residual of the
reduced system in exact arithmetic. Rounding and recovery still contribute
to the error in the original system.

The solver compares the work of the polynomial with one refactorization
and `solves_per_shift` triangular solves. Each polynomial product visits
the reduced entries and copies a vector for each right-hand side. Reusing
the direct factors can cost less even at a small shift, especially when
there is little fill or there are many right-hand sides.

The comparison uses the factor counts and multiply-adds from the reduced
fill probe. Above `lhl_max`, the solver skips that probe. It estimates work
from the fill reported by the reduced matrix ordering, using the mean
factor column and row lengths. Without a fill estimate it prefers the direct
solve. In both cases the fixed per-column cost in the estimate is capped
at the numeric refactorization cost, so it cannot dominate when the
factors are very sparse. Crossing the ordinary LU threshold for an extra
stored link therefore does not by itself select the polynomial.

Larger shifts and unsafe coefficient scalings take the direct Schur path.
Both paths keep the pivot and growth checks, full LU fallback and the
caller's refinement policy described above.
