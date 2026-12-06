using LinearAlgebra: Diagonal
using Roots: Brent, find_zero
using TightBindingApproximation: eigvals

"""
    FillingMethod

Abstract type of the methods computing the filling of a quantum cluster theory system at a given chemical potential. Concrete methods:

1) [`ImaginaryAxisMethod`](@ref): zero-temperature imaginary-axis integral ([`expectation`](@ref)).
2) [`DensityOfStatesMethod`](@ref): real-axis density of states with Fermi-weighted trapezoid, valid at any temperature.
"""
abstract type FillingMethod end

"""
    ImaginaryAxisMethod <: FillingMethod

Zero-temperature filling by the imaginary-axis frequency integral of [`expectation`](@ref), with the chemical potential entering as a shift of the solver's frequency argument. The `atol`, `rtol` and `maxevals` fields control the quadrature, and the default Brillouin zone is constructed from `qct.lattice`.

Only valid for zero-temperature solvers (`β(qct)==Inf`): the finite-temperature counterpart of the imaginary-axis integral is the Matsubara sum rather than a Fermi-weighted patch, so a finite-temperature solver raises an `ArgumentError` pointing to [`DensityOfStatesMethod`](@ref).
"""
struct ImaginaryAxisMethod <: FillingMethod
    atol::Float64
    rtol::Float64
    maxevals::Int
end
function ImaginaryAxisMethod(; atol::Real=1e-6, rtol::Real=1e-6, maxevals::Integer=10^6)
    atol, rtol = Float64(atol), Float64(rtol)
    isfinite(atol) && atol>0 || error("ImaginaryAxisMethod error: atol must be finite and positive.")
    isfinite(rtol) && rtol>0 || error("ImaginaryAxisMethod error: rtol must be finite and positive.")
    maxevals>=1 || error("ImaginaryAxisMethod error: maxevals must be positive.")
    return ImaginaryAxisMethod(atol, rtol, Int(maxevals))
end

"""
    DensityOfStatesMethod <: FillingMethod

Filling at any temperature from the real-axis density of states. The per-site DOS is computed once on an energy window that is adaptively extended until the sum rule `∫DOS ≈ number of particle-sector orbitals per site` is met (the window adaptivity is part of the algorithm and cannot be supplied from outside), and the filling at `μ` is the Fermi-weighted trapezoid `∫DOS(ω)f((ω-μ)β)dω` with `f` the Fermi function (β=Inf reduces it to the occupied trapezoid with endpoint interpolation). For BdG systems only the annihilation sector of the Nambu space is included. The default Brillouin zone is constructed from `qct.unitcell`, consistent with the periodized spectral function. Parallel frequency slices are controlled by `ntasks` and require a solver supporting [`with_solver`](@ref).

When `window_init` is `nothing`, the initial window is estimated from the energy eigenvalues of [`TBA(qct)`](@ref) on the supplied Brillouin zone, with a degenerate range padded by `max(η, de)`. An explicitly supplied `window_init` always takes precedence. Window extensions use the actual grid spacing to preserve existing energy points and evaluate only newly added points.

The sum-rule check controls only the integrated DOS weight and does not guarantee filling accuracy. A warning is issued once per DOS construction when the actual grid spacing exceeds `η`; it does not alter the calculation. Quantitative calculations should refine the grid and check convergence, especially at finite temperature when the Fermi-function width `1/β` introduces another energy scale.
"""
struct DensityOfStatesMethod <: FillingMethod
    η::Float64                                              # Lorentzian broadening of the DOS
    de::Float64                                             # energy step of the uniform DOS grid
    window_init::Union{Nothing, Tuple{Float64, Float64}}    # initial energy window; `nothing` estimates it from the bare TBA
    window_extend::Float64                                  # fractional extension of the window per attempt
    window_max_tries::Int                                   # maximum number of sum-rule attempts
    sum_rule_tol::Float64                                   # relative tolerance of the sum-rule check
    ntasks::Int                                             # number of frequency-slice tasks of the DOS
end
function DensityOfStatesMethod(; η::Real=0.1, de::Real=0.02, window_init::Union{Nothing, Tuple{Real, Real}}=nothing, window_extend::Real=0.25, window_max_tries::Integer=4, sum_rule_tol::Real=0.02, ntasks::Integer=1)
    η, de = Float64(η), Float64(de)
    window_extend, sum_rule_tol = Float64(window_extend), Float64(sum_rule_tol)
    initial = isnothing(window_init) ? nothing : (Float64(window_init[1]), Float64(window_init[2]))
    isfinite(η) && η>0 || error("DensityOfStatesMethod error: η must be finite and positive.")
    isfinite(de) && de>0 || error("DensityOfStatesMethod error: de must be finite and positive.")
    !isnothing(initial) && (!all(isfinite, initial) || initial[1]>=initial[2]) && error("DensityOfStatesMethod error: window_init must be finite and increasing.")
    isfinite(window_extend) && window_extend>0 || error("DensityOfStatesMethod error: window_extend must be finite and positive.")
    window_max_tries>=1 || error("DensityOfStatesMethod error: window_max_tries must be positive.")
    isfinite(sum_rule_tol) && sum_rule_tol>0 || error("DensityOfStatesMethod error: sum_rule_tol must be finite and positive.")
    ntasks>=1 || error("DensityOfStatesMethod error: ntasks must be positive.")
    return DensityOfStatesMethod(η, de, initial, window_extend, Int(window_max_tries), sum_rule_tol, Int(ntasks))
end

# The single-particle number operator as a matrix in the Green's function representation: the basis is ordered by the quadraticization table of the perturbation, and for BdG the projector onto the particle (annihilation) sector of the Nambu space is used to avoid double counting.
function numbermatrix(qct::QCT)
    ops = operators(kind(qct.perturbation), qct.lattice, qct.perturbation.intercluster.system.hilbert, qct.perturbation.intercluster.quadraticization.table)
    return Diagonal(map(op->isannihilation(op.index.internal) ? 1.0 : 0.0, ops))
end

"""
    filling(qct::Union{QCT, Algorithm{<:QCT}}, μ::Real=0.0, method::FillingMethod=DensityOfStatesMethod(); brillouinzone=_default_brillouinzone(qct, method)) -> Float64

Compute the filling (particle number per lattice site, summed over spins and orbitals) of a quantum cluster theory system at the given chemical potential `μ`. The positional `method` selects the algorithm: [`DensityOfStatesMethod`](@ref) (default, valid at any temperature) or [`ImaginaryAxisMethod`](@ref) (zero-temperature reference). The default Brillouin zone is consistent with the selected method.

The chemical potential enters by shifting the frequency argument of the impurity solver's Green's function, so it is *additional* to any chemical potential term already present in the Hamiltonian, and changing it does not require re-diagonalization. For superconducting (BdG) systems, only the particle (annihilation) sector of the Nambu space is counted, so no double counting occurs; the frozen-eigenstate caveat of the imaginary-axis shift for BdG systems (see [`expectation`](@ref)) applies as well, in which case the chemical potential should be put in the Hamiltonian and the solver re-diagonalized by `update!`.
"""
@inline filling(qct::Algorithm{<:QCT}, args...; kwargs...) = filling(qct.frontend, args...; kwargs...)
function filling(qct::QCT, μ::Real=0.0, method::FillingMethod=DensityOfStatesMethod();
        brillouinzone::BrillouinZone=_default_brillouinzone(qct, method))
    return filling(qct, method, μ; brillouinzone)
end
# zero-temperature route: the imaginary-axis integral, requiring a zero-temperature solver (P7 of the design record)
function filling(qct::QCT, method::ImaginaryAxisMethod, μ::Real;
        brillouinzone::BrillouinZone=_default_brillouinzone(qct, method))
    isinf(β(qct)) || throw(ArgumentError("filling error: ImaginaryAxisMethod requires a zero-temperature solver (β=Inf); use `filling(qct, μ, DensityOfStatesMethod())` for finite temperatures."))
    return real(expectation(qct, numbermatrix(qct); brillouinzone, μ, method.atol, method.rtol, method.maxevals))::Float64
end
# any-temperature route: one adaptive-window DOS plus the Fermi-weighted trapezoid
function filling(qct::QCT, method::DensityOfStatesMethod, μ::Real;
        brillouinzone::BrillouinZone=_default_brillouinzone(qct, method))
    energies, dos = _dos_on_window_(qct, brillouinzone, method)
    return _grid_filling_(energies, dos, μ, β(qct))
end

# Trapezoid over a (non-uniform in general) sample grid.
function _trapezoid_(xs::AbstractVector, ys::AbstractVector)
    total = zero(promote_type(eltype(xs), eltype(ys)))
    @inbounds for i in 1:length(xs)-1
        total += (xs[i+1]-xs[i])*(ys[i+1]+ys[i])/2
    end
    return total
end

# Fermi-weighted filling on a DOS grid; β=Inf reduces to the occupied trapezoid with endpoint interpolation at μ.
function _grid_filling_(energies::AbstractVector{Float64}, dos::AbstractVector{Float64}, μ::Real, βₛ::Float64)
    if isinf(βₛ)
        μ <= first(energies) && return 0.0
        μ >= last(energies) && return _trapezoid_(energies, dos)
        index = clamp(searchsortedlast(energies, μ), 1, length(energies)-1)
        result = index==1 ? 0.0 : _trapezoid_(view(energies, 1:index), view(dos, 1:index))
        x = (μ-energies[index])/(energies[index+1]-energies[index])
        endpoint = dos[index]+x*(dos[index+1]-dos[index])
        result += (dos[index]+endpoint)*(μ-energies[index])/2
        return result
    else
        total = 0.0
        @inbounds for i in 1:length(energies)-1
            left = dos[i]*fermi(βₛ, energies[i]-μ)
            right = dos[i+1]*fermi(βₛ, energies[i+1]-μ)
            total += (energies[i+1]-energies[i])*(left+right)/2
        end
        return total
    end
end

# Estimate the initial energy window from the bare TBA on the same Brillouin zone, padding a degenerate range to make it nonempty.
function _initial_dos_window_(qct::QCT, brillouinzone::BrillouinZone, method::DensityOfStatesMethod)
    eigenvalues = eigvals(TBA(qct), brillouinzone)
    lo = mapreduce(minimum, min, eigenvalues)
    hi = mapreduce(maximum, max, eigenvalues)
    if lo==hi
        δ = max(method.η, method.de)
        return Float64(lo-δ), Float64(hi+δ)
    end
    return Float64(lo), Float64(hi)
end

# Evaluate the per-site DOS on an ordered set of energy points, with the Brillouin-zone mean and unitcell-site normalization.
function _dos_at_energies_(qct::QCT, brillouinzone::BrillouinZone, energies, method::DensityOfStatesMethod, orbitals)
    data = spectral(qct, brillouinzone, energies; η=method.η, orbitals, ntasks=method.ntasks)
    return dropdims(sum(view(data, :, :, 1); dims=2); dims=2)./(length(brillouinzone)*length(qct.unitcell))
end

# Compute the per-site DOS on an adaptively extended uniform window until the sum rule is met. For BdG, only the particle (annihilation) sector contributes to the filling. Existing points are reused; only newly added points are evaluated.
function _dos_on_window_(qct::QCT, brillouinzone::BrillouinZone, method::DensityOfStatesMethod)
    ops = operators(kind(qct.perturbation), qct.unitcell, qct.perturbation.intercluster.system.hilbert, qct.perturbation.intercluster.quadraticization.table)
    orbitals = findall(op->isannihilation(op.index.internal), ops)
    target = length(orbitals)/length(qct.unitcell)
    lo, hi = isnothing(method.window_init) ? _initial_dos_window_(qct, brillouinzone, method) : method.window_init
    count = max(2, ceil(Int, (hi-lo)/method.de)+1)
    grid = LinRange(lo, hi, count)
    dE = step(grid)
    dE>method.η && @warn "DOS resolution warning: dE/η = $(dE/method.η) > 1; DOS and filling may be under-resolved. Consider reducing de."
    energies = collect(Float64, grid)
    dos = _dos_at_energies_(qct, brillouinzone, energies, method, orbitals)
    weight = _trapezoid_(energies, dos)
    for attempt in 1:method.window_max_tries
        abs(weight-target) <= method.sum_rule_tol*target && return energies, dos
        attempt==method.window_max_tries && error("DOS sum-rule check failed after $(method.window_max_tries) attempts: weight=$weight, target=$target, window=($lo, $hi).")
        extension = max(2*method.de, method.window_extend*(hi-lo))
        n = ceil(Int, extension/dE)
        left = [lo-i*dE for i in n:-1:1]
        right = [hi+i*dE for i in 1:n]
        newdos = _dos_at_energies_(qct, brillouinzone, [left; right], method, orbitals)
        energies = [left; energies; right]
        dos = [newdos[1:n]; dos; newdos[n+1:end]]
        lo -= n*dE
        hi += n*dE
        weight = _trapezoid_(energies, dos)
    end
end

# Check that the target filling is strictly below the maximum filling representable by the current DOS.
function _check_representable_filling_(n::Real, energies::AbstractVector{Float64}, dos::AbstractVector{Float64})
    weight = _trapezoid_(energies, dos)
    n<weight || error("chemicalpotential error: target filling $n is not below the maximum representable filling $weight of the DOS on window ($(first(energies)), $(last(energies))).")
    return nothing
end

# Expand a span around `guess` until the residual changes sign or an exact root is reached at an endpoint.
function _expand_bracket_(f::Function, guess::Real, span::Real)
    lo, hi = guess-span, guess+span
    flo, fhi = f(lo), f(hi)
    for _ in 1:32
        (flo==0 || fhi==0 || flo<0<fhi) && return lo, hi, flo, fhi
        if flo > 0
            span *= 2
            lo = guess-span
            flo = f(lo)
        else
            span *= 2
            hi = guess+span
            fhi = f(hi)
        end
    end
    error("Failed to bracket the chemical potential: f($lo)=$flo, f($hi)=$fhi.")
end

# Normalize and validate the tolerances used by the Float64 root search.
function _root_tolerances_(xatol::Real, xrtol::Real)
    xatol, xrtol = Float64(xatol), Float64(xrtol)
    isfinite(xatol) && xatol>0 || error("chemicalpotential error: xatol must be finite and positive.")
    isfinite(xrtol) && xrtol>0 || error("chemicalpotential error: xrtol must be finite and positive.")
    return xatol, xrtol
end

# Bracket a sign change of the monotone filling residual by doubling a span around `guess`, then apply Brent's method with the requested absolute and relative tolerances.
function _bracketed_root_(f::Function, guess::Real, span::Real; xatol::Real=1e-6, xrtol::Real=1e-6)
    xatol, xrtol = _root_tolerances_(xatol, xrtol)
    lo, hi, flo, fhi = _expand_bracket_(f, guess, span)
    return _brent_bracket_(f, lo, hi, flo, fhi; xatol, xrtol)
end

# Use Brent's method on an already bracketed interval while preserving exact and degenerate endpoint behavior.
function _brent_bracket_(f::Function, lo::Real, hi::Real, flo::Real, fhi::Real; xatol::Real=1e-6, xrtol::Real=1e-6)
    xatol, xrtol = _root_tolerances_(xatol, xrtol)
    lo, hi = Float64(lo), Float64(hi)
    flo, fhi = Float64(flo), Float64(fhi)
    f64 = μ->Float64(f(μ))
    lo==hi && return lo, flo
    flo==0 && return lo, flo
    fhi==0 && return hi, fhi
    μ = find_zero(f64, (lo, hi), Brent(); xatol, xrtol)
    return μ, f64(μ)
end

# Sliding-average smoothing with the given half window.
function _smooth_(values::AbstractVector{Float64}, halfwindow::Int)
    n = length(values)
    out = similar(values)
    @inbounds for i in 1:n
        lo = max(1, i-halfwindow)
        hi = min(n, i+halfwindow)
        out[i] = sum(view(values, lo:hi))/(hi-lo+1)
    end
    return out
end

# Walk from index `i0` along `direction` to the nearest internal local maximum of the smoothed DOS (a plateau edge inclusive); reaching a global window boundary means no peak was found.
function _nearest_local_max_(smoothed::AbstractVector{Float64}, i0::Int, direction::Int)
    i, n = i0, length(smoothed)
    while true
        j = i+direction
        (j<1 || j>n) && return nothing
        smoothed[j] < smoothed[i] && return i
        i = j
    end
end

# Locate the spectral valley around the pinned μ₀: the smoothed local minimum within ±search_width and its two bounding local maxima.
# Negative DOS values from the spectral sum are numerical noise: a nonpositive edge level makes the contrast meaningless and is treated as no valley.
function _find_valley_(energies::AbstractVector{Float64}, values::AbstractVector{Float64}, μ₀::Real;
        search_width::Real, contrast_tol::Real)
    notfound = (found=false, Ev=NaN, Ec=NaN, floor_frac=NaN, contrast=NaN)
    peak = maximum(values)
    (isfinite(peak) && peak>0) || return notfound
    smoothed = _smooth_(values, 2)
    mask = findall(abs.(energies.-μ₀) .<= search_width)
    isempty(mask) && return notfound
    imin = mask[argmin(view(smoothed, mask))]
    ileft = _nearest_local_max_(smoothed, imin, -1)
    iright = _nearest_local_max_(smoothed, imin, +1)
    (isnothing(ileft) || isnothing(iright) || ileft==imin || iright==imin) && return notfound
    Ev, Ec = energies[ileft], energies[iright]
    floor_level = smoothed[imin]
    edge_level = min(smoothed[ileft], smoothed[iright])
    floor_frac = floor_level/peak
    contrast = edge_level>0 ? log10(edge_level/max(floor_level, eps(Float64))) : -Inf
    found = isfinite(floor_level) && floor_level>=0 && contrast>=contrast_tol
    return (found=found, Ev=Ev, Ec=Ec, floor_frac=floor_frac, contrast=contrast)
end

"""
    ChemicalPotentialInfo

Diagnostics of a [`chemicalpotential`](@ref) search, stored in the `info` field of the method instance and written once at the end of the call so no intermediate algorithm states are exposed. `status` is `:empty` before the first call, `:pinned` when no valley was found and the filling-pinned μ₀ is returned, `:valley` when the valley center passed the filling check, `:ambiguous_fill` when the valley center failed the filling check (the center is still returned; inspect `dev` to decide), and `:unreliable` when the valley passed but its width is comparable to the Lorentzian broadening (the `(η/Δ)²` floor of the DOS).
"""
struct ChemicalPotentialInfo
    status::Symbol      # :empty | :pinned | :valley | :ambiguous_fill | :unreliable
    mu0::Float64        # filling-pinned chemical potential
    filling0::Float64   # filling at mu0 (≈ the target)
    mu::Float64         # returned chemical potential
    filling::Float64    # filling at mu (recheck value)
    dev::Float64        # filling - target
    valley_left::Float64
    valley_right::Float64
    width::Float64
    floor_frac::Float64
    contrast::Float64
    eta::Float64        # Lorentzian broadening of the DOS behind the diagnostics
end
@inline _emptycpinfo_() = ChemicalPotentialInfo(:empty, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN)

"""
    ChemicalPotentialMethod

Abstract type of the methods searching the chemical potential at a given filling. Concrete methods:

1) [`FillingRootMethod`](@ref): bracketed root search on the filling.
2) [`ValleyCenteredMethod`](@ref): structure-first valley centering with a filling recheck.

Both store the diagnostics of their latest call in their mutable `info` field (a [`ChemicalPotentialInfo`](@ref), written once at the end). Construct an independent method instance for each concurrent task, and evaluate it inside [`with_solver`](@ref) so the solver's caches and workspace are task-private as well.
"""
abstract type ChemicalPotentialMethod end

"""
    FillingRootMethod <: ChemicalPotentialMethod

Search the chemical potential `μ` at which the filling is `n` by a bracketed root search using Brent's method on the monotone filling residual, with the filling computed by the embedded `filling` method (default [`DensityOfStatesMethod`](@ref), valid at any temperature; [`ImaginaryAxisMethod`](@ref) is the zero-temperature reference). The bracket is found automatically by interval doubling unless explicitly provided by `method.bracket`. The DOS route computes one density-of-states snapshot per search and reuses it at every root-search probe.
"""
mutable struct FillingRootMethod{F<:FillingMethod} <: ChemicalPotentialMethod
    filling::F
    bracket::Union{Nothing, Tuple{Float64, Float64}}
    info::ChemicalPotentialInfo
end
function FillingRootMethod(; filling::FillingMethod=DensityOfStatesMethod(), bracket::Union{Nothing, Tuple{Real, Real}}=nothing)
    selected = isnothing(bracket) ? nothing : (Float64(bracket[1]), Float64(bracket[2]))
    !isnothing(selected) && !all(isfinite, selected) && error("FillingRootMethod error: bracket endpoints must be finite.")
    return FillingRootMethod{typeof(filling)}(filling, selected, _emptycpinfo_())
end

"""
    ValleyCenteredMethod <: ChemicalPotentialMethod

Structure-first chemical potential: compute the DOS once on an adaptively validated energy window (embedded [`DensityOfStatesMethod`](@ref)), pin μ₀ by the filling root on that DOS, locate the spectral valley around μ₀ (smoothed local minimum within ±`search_width` bounded by its two nearest local maxima), and return its center, rechecked against the target filling with `fill_tol`. When no valley is found, falls back to μ₀ (`status=:pinned`); when the valley center fails the filling check, it is still returned with `status=:ambiguous_fill`; a valley whose width does not exceed `unreliable_ratio*η` is flagged `:unreliable` because the `(η/Δ)²` DOS floor blurs the gap. Diagnostics of the latest call are in `info`.
"""
mutable struct ValleyCenteredMethod{D<:DensityOfStatesMethod} <: ChemicalPotentialMethod
    dos::D
    fill_tol::Float64
    search_width::Float64
    contrast_tol::Float64
    unreliable_ratio::Float64
    info::ChemicalPotentialInfo
end
function ValleyCenteredMethod(; dos::DensityOfStatesMethod=DensityOfStatesMethod(), fill_tol::Real=0.02,
        search_width::Real=2.0, contrast_tol::Real=1.0, unreliable_ratio::Real=10.0)
    fill_tol, search_width = Float64(fill_tol), Float64(search_width)
    contrast_tol, unreliable_ratio = Float64(contrast_tol), Float64(unreliable_ratio)
    isfinite(fill_tol) && fill_tol>0 || error("ValleyCenteredMethod error: fill_tol must be finite and positive.")
    isfinite(search_width) && search_width>0 || error("ValleyCenteredMethod error: search_width must be finite and positive.")
    isfinite(contrast_tol) && contrast_tol>0 || error("ValleyCenteredMethod error: contrast_tol must be finite and positive.")
    isfinite(unreliable_ratio) && unreliable_ratio>0 || error("ValleyCenteredMethod error: unreliable_ratio must be finite and positive.")
    return ValleyCenteredMethod{typeof(dos)}(dos, fill_tol, search_width, contrast_tol, unreliable_ratio, _emptycpinfo_())
end

_default_brillouinzone(qct::QCT, ::ImaginaryAxisMethod) = BrillouinZone(qct.lattice, 100)
_default_brillouinzone(qct::QCT, ::DensityOfStatesMethod) = BrillouinZone(qct.unitcell, 100)
_default_brillouinzone(qct::QCT, method::FillingRootMethod) = _default_brillouinzone(qct, method.filling)
_default_brillouinzone(qct::QCT, ::ValleyCenteredMethod) = BrillouinZone(qct.unitcell, 100)

"""
    chemicalpotential(qct::Union{QCT, Algorithm{<:QCT}}, n::Real, method::ChemicalPotentialMethod=FillingRootMethod(); brillouinzone=_default_brillouinzone(qct, method), xatol=1e-6, xrtol=1e-6) -> Float64

Find the chemical potential `μ` at which the filling of a quantum cluster theory system is `n`. The positional `method` selects the algorithm ([`FillingRootMethod`](@ref) by default, [`ValleyCenteredMethod`](@ref) for the structure-first search); see the method docstrings for the algorithms and the `info` diagnostics. The default filling route is DOS, while [`ImaginaryAxisMethod`](@ref) remains available as an explicit zero-temperature reference.

The returned chemical potential is *additional* to any chemical potential term already present in the Hamiltonian (see [`filling`](@ref)). For a nonnegative spectrum, filling is non-decreasing in `μ`, and a bracket with a residual sign change is solved by Brent's method. DOS window adaptation and automatic bracket expansion are bounded by their iteration limits, so an error is reported if an adequate DOS or a valid bracket cannot be obtained. The DOS routes require `n` to be strictly below the integrated DOS weight and report an error before the root search otherwise. Numerical noise and a target too close to the attainable filling limits can also prevent convergence. When `n` lies on a gapped filling plateau, the chemical potential is not unique and the returned value depends on the method (the pinning plateau for [`FillingRootMethod`](@ref), the valley center for [`ValleyCenteredMethod`](@ref)). `xatol` and `xrtol` control the root search, and the default Brillouin zone is consistent with the selected filling method.
"""
@inline chemicalpotential(qct::Algorithm{<:QCT}, n::Real, method::ChemicalPotentialMethod=FillingRootMethod(); kwargs...) =
    chemicalpotential(qct.frontend, n, method; kwargs...)
# filling-root route: the legacy algorithm with a composable filling method and one DOS snapshot per search
function chemicalpotential(qct::QCT, n::Real, method::FillingRootMethod=FillingRootMethod();
        brillouinzone::BrillouinZone=_default_brillouinzone(qct, method), xatol::Real=1e-6, xrtol::Real=1e-6)
    n = Float64(n)
    nmax = tr(numbermatrix(qct))/length(qct.lattice)
    0<n<nmax || error("chemicalpotential error: target filling $n is out of the physical range (0, $nmax).")
    f = if method.filling isa DensityOfStatesMethod
        energies, dos = _dos_on_window_(qct, brillouinzone, method.filling)
        _check_representable_filling_(n, energies, dos)
        βₛ = β(qct)
        μ->_grid_filling_(energies, dos, μ, βₛ)-n
    else
        μ->filling(qct, method.filling, μ; brillouinzone)-n
    end
    selected = method.bracket
    if isnothing(selected)
        μ, residual = _bracketed_root_(f, 0.0, 1.0; xatol, xrtol)
    else
        lo, hi = selected
        flo, fhi = f(lo), f(hi)
        μ, residual = _brent_bracket_(f, lo, hi, flo, fhi; xatol, xrtol)
    end
    μ = Float64(μ)
    nμ = n+residual
    η = method.filling isa DensityOfStatesMethod ? method.filling.η : NaN
    method.info = ChemicalPotentialInfo(:pinned, μ, nμ, μ, nμ, nμ-n, NaN, NaN, NaN, NaN, NaN, η)
    return μ
end
# valley-centered route: structure-first with the filling recheck (see the type docstring)
function chemicalpotential(qct::QCT, n::Real, method::ValleyCenteredMethod;
        brillouinzone::BrillouinZone=_default_brillouinzone(qct, method), xatol::Real=1e-6, xrtol::Real=1e-6)
    n = Float64(n)
    nmax = tr(numbermatrix(qct))/length(qct.lattice)
    0<n<nmax || error("chemicalpotential error: target filling $n is out of the physical range (0, $nmax).")
    energies, dos = _dos_on_window_(qct, brillouinzone, method.dos)
    _check_representable_filling_(n, energies, dos)
    return _valley_centered_(energies, dos, n, β(qct), method; xatol, xrtol)
end
function _valley_centered_(energies::AbstractVector{Float64}, dos::AbstractVector{Float64}, n::Real, βₛ::Float64, method::ValleyCenteredMethod;
        xatol::Real=1e-6, xrtol::Real=1e-6)
    dE = energies[2]-energies[1]
    initial = (first(energies)+last(energies))/2
    span = max(20*dE, isinf(βₛ) ? 0.0 : 4/βₛ)
    μ₀, residual = _bracketed_root_(μ->_grid_filling_(energies, dos, μ, βₛ)-n, initial, span; xatol, xrtol)
    valley = _find_valley_(energies, dos, μ₀; search_width=method.search_width, contrast_tol=method.contrast_tol)
    if !valley.found
        method.info = ChemicalPotentialInfo(:pinned, μ₀, n+residual, μ₀, n+residual, residual, NaN, NaN, NaN, NaN, NaN, method.dos.η)
        return μ₀
    end
    μ = (valley.Ev+valley.Ec)/2
    nμ = _grid_filling_(energies, dos, μ, βₛ)
    dev = nμ-n
    status = abs(dev)>method.fill_tol ? :ambiguous_fill :
        (valley.Ec-valley.Ev<=method.unreliable_ratio*method.dos.η ? :unreliable : :valley)
    method.info = ChemicalPotentialInfo(status, μ₀, n+residual, μ, nμ, dev,
        valley.Ev, valley.Ec, valley.Ec-valley.Ev, valley.floor_frac, valley.contrast, method.dos.η)
    return μ
end
