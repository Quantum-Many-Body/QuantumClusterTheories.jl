module QuantumClusterTheoriesExactDiagonalizationExt

using ExactDiagonalization: Abelian, BandLanczosMethod, ED, GreenFunction, GreenFunctionKind, GreenFunctionMethod, ThermalExactMethod, ThermalSeedBandLanczosMethod, normalize, notimer, ntasks
using LinearAlgebra: eigen, inv!, lu!, norm
using QuantumLattices: AbstractLattice, Embedding, Hilbert, Lattice, Metric, Neighbors, OneOrMore, ZeroOrMore, OperatorGenerator, OperatorSet, QuantumOperator, StaticGenerator, Table, Term, bonds, isintracell, kind, minimumlengths, nneighbor, rank, rcoordinate, scalartype, valtype
using QuantumClusterTheories: qcttimer, Periodization, Perturbation, QCT, current_solver, operators, quadratic, with_solver
using TightBindingApproximation: Quadraticization, TBA, TBAKind, commutator
using TimerOutputs: TimerOutput
import QuantumClusterTheories: CPT, ImpuritySolver, SolverPool, VCA, new_solver, Ω, β
import QuantumLattices: Parameters, contenttocache, contenttofingerprint, derivative, derivative!, fingerprint, qlcsave, qlload, update!

"""
    Cache

Mutable cache for storing the retarded Green's function data at a given frequency.
"""
mutable struct Cache
    ω::ComplexF64
    const data::Matrix{ComplexF64}
end
@inline Cache(n::Integer, m::Integer) = Cache(ComplexF64(NaN, NaN), Matrix{ComplexF64}(undef, n, m))

"""
    EDSolver{E<:ED, O<:QuantumOperator, M<:GreenFunctionMethod, G<:GreenFunction} <: ImpuritySolver

Exact diagonalization based impurity solver computing the retarded Green's function with caching and a reusable workspace.

For concurrent evaluations, use [`with_solver`](@ref) to bind a borrowed solver of the same type to each task. Borrowed solvers share the model and Green's function poles but own independent caches and workspaces.
"""
mutable struct EDSolver{E<:ED, O<:QuantumOperator, M<:GreenFunctionMethod, G<:GreenFunction} <: ImpuritySolver
    const ed::E
    const operators::Vector{O}
    const method::M
    const timer::TimerOutput
    const pool::SolverPool{EDSolver{E, O, M, G}}
    Ω::Float64
    gf::G
    G::Cache
    G⁻¹::Cache
    ∂G::Cache
    workspace::Matrix{ComplexF64}
    function EDSolver(ed::ED, operators::AbstractVector{<:QuantumOperator}, method::GreenFunctionMethod, timer::TimerOutput, pool::SolverPool, Ω::Float64, gf::GreenFunction, G::Cache, G⁻¹::Cache, ∂G::Cache, workspace::Matrix{ComplexF64})
        return new{typeof(ed), eltype(operators), typeof(method), typeof(gf)}(ed, operators, method, timer, pool, Ω, gf, G, G⁻¹, ∂G, workspace)
    end
    function EDSolver(ed::ED, operators::AbstractVector{<:QuantumOperator}, method::GreenFunctionMethod; timer::TimerOutput=qcttimer)
        T = promote_type(scalartype(operators), scalartype(ed))
        S = EDSolver{typeof(ed), eltype(operators), typeof(method), GreenFunction{T, real(T)}}
        return new{typeof(ed), eltype(operators), typeof(method), GreenFunction{T, real(T)}}(ed, operators, method, timer, SolverPool{S}())
    end
end
@inline Parameters(solver::EDSolver) = Parameters(solver.ed)
@inline β(::GreenFunctionMethod) = Inf
@inline β(method::ThermalExactMethod) = method.β
@inline β(method::ThermalSeedBandLanczosMethod) = method.β
@inline β(solver::EDSolver) = β(solver.method)
@inline contenttocache(solver::EDSolver) = (Ω=solver.Ω, gf=solver.gf, samples=samples(solver.method))
@inline contenttofingerprint(solver::EDSolver) = (contenttofingerprint(solver.ed), solver.operators, contenttofingerprint(solver.method))
function set!(solver::EDSolver; ω::Number=1e-4im)
    @assert solver.pool.active==0 "Solver cannot be updated while parallel evaluations are active."
    empty!(solver.pool.idle)
    cached = try
        qlload(pathof(solver)*".qlc", fingerprint(solver; ndecimal=14))
    catch
        nothing
    end
    if isnothing(cached)
        solver.gf = GreenFunction(solver.operators, solver.ed, GreenFunctionKind(:retarded), solver.method; timer=ntasks(solver.method)>1 ? notimer : solver.timer, callback=info->(solver.Ω=info.Ω))
        qlcsave(solver; ndecimal=14)
    else
        solver.Ω = cached.Ω
        solver.gf = cached.gf
        samples!(solver.method, get(cached, :samples, nothing))
    end
    solver.workspace = Matrix{ComplexF64}(undef, size(solver.gf.L))
    solver.G = Cache(ω, solver.gf(ω; workspace=solver.workspace))
    solver.G⁻¹ = Cache(ω, inv(solver.G.data))
    solver.∂G = Cache(ω, derivative(solver.gf, ω; workspace=solver.workspace))
    return solver
end
@inline function update!(solver::EDSolver; parameters...)
    if length(parameters) > 0
        @assert solver.pool.active==0 "Solver cannot be updated while parallel evaluations are active."
        update!(solver.ed; parameters...)
        set!(solver)
    end
    return solver
end
@inline samples(::GreenFunctionMethod) = nothing
@inline samples(method::ThermalSeedBandLanczosMethod) = copy(method.samples)
@inline samples!(method::GreenFunctionMethod, ::Any) = method
@inline function samples!(method::ThermalSeedBandLanczosMethod, cached::Vector{<:GreenFunction})
    empty!(method.samples)
    append!(method.samples, cached)
    return method
end
function new_solver(solver::EDSolver)
    return EDSolver(
        solver.ed, solver.operators, solver.method, solver.timer, solver.pool, solver.Ω, solver.gf,
        Cache(size(solver.gf)...), Cache(size(solver.gf)...), Cache(size(solver.gf)...), Matrix{ComplexF64}(undef, size(solver.gf.L))
    )
end

"""
    (solver::EDSolver)(ω::Number) -> Matrix{ComplexF64}

Evaluate the retarded Green's function at frequency `ω` using cached results when available.

The returned matrix aliases the cache and is overwritten at a new frequency.
"""
@inline function (solver::EDSolver)(ω::Number)
    isdefined(solver, :gf) || set!(solver; ω=ω)
    current = current_solver(solver)
    current === solver || return current(ω)
    if !(ω≈solver.G.ω)
        solver.gf(solver.G.data, ω; workspace=solver.workspace)
        solver.G.ω = ω
    end
    return solver.G.data
end

"""
    inv(solver::EDSolver, ω::Number) -> Matrix{ComplexF64}

Return the inverse of the retarded Green's function at frequency `ω` using cached results when available.

The returned matrix aliases the cache and is overwritten at a new frequency.
"""
@inline function Base.inv(solver::EDSolver, ω::Number)
    isdefined(solver, :gf) || set!(solver; ω=ω)
    current = current_solver(solver)
    current === solver || return inv(current, ω)
    if !(ω≈solver.G⁻¹.ω)
        if ω≈solver.G.ω
            inv!(lu!(copyto!(solver.G⁻¹.data, solver.G.data)))
        else
            inv!(solver.G⁻¹.data, solver.gf, ω; workspace=solver.workspace)
        end
        solver.G⁻¹.ω = ω
    end
    return solver.G⁻¹.data
end

"""
    derivative(solver::EDSolver, ω::Number) -> Matrix{ComplexF64}

The frequency derivative of the retarded Green's function at frequency `ω`, `∂G[i,j]/∂ω = -Σₖ L[i,k]R[j,k]/(ω-E[k])²`, evaluated from the Lehmann pole representation using cached results when available.

The returned matrix aliases the cache and is overwritten at a new frequency.
"""
function derivative(solver::EDSolver, ω::Number)
    isdefined(solver, :gf) || set!(solver; ω=ω)
    current = current_solver(solver)
    current === solver || return derivative(current, ω)
    if !(ω≈solver.∂G.ω)
        derivative!(solver.∂G.data, solver.gf, ω; workspace=solver.workspace)
        solver.∂G.ω = ω
    end
    return solver.∂G.data
end

"""
    Ω(solver::EDSolver) -> Float64

Return the ground-state energy at zero temperature or the finite-temperature thermodynamic potential of the impurity Hamiltonian in its selected quantum-number sector.
"""
@inline Ω(solver::EDSolver) = solver.Ω

"""
    ImpuritySolver(
        ed::ED, operators::AbstractVector{<:QuantumOperator}, method::GreenFunctionMethod=BandLanczosMethod();
        timer::TimerOutput=qcttimer
    ) -> EDSolver
    ImpuritySolver(
        lattice::AbstractLattice, system::OperatorGenerator, quantumnumbers::OneOrMore{Abelian}, method=BandLanczosMethod(), dtype::Type{<:Number}=valtype(system);
        timer::TimerOutput=qcttimer
    ) -> EDSolver
    ImpuritySolver(
        lattice::AbstractLattice, hilbert::Hilbert, terms::OneOrMore{Term}, quantumnumbers::OneOrMore{Abelian}, method=BandLanczosMethod(), dtype::Type{<:Number}=valtype(terms);
        neighbors::Union{Int, Neighbors}=nneighbor(terms), periodic::Bool=false, timer::TimerOutput=qcttimer
    ) -> EDSolver

Construct an exact diagonalization based impurity solver from:
1) a pre-built `ED` and a list of operators;
2) a pre-built `OperatorGenerator`;
3) a lattice, Hilbert space, terms, and quantum numbers.

In the third method, `periodic=true` includes the boundary-wrapping bonds of the (cluster) lattice in the impurity Hamiltonian, i.e. the cluster is solved with periodic boundary conditions; the same terms must then be subtracted in the perturbation (see `Perturbation`).
"""
@inline function ImpuritySolver(ed::ED, operators::AbstractVector{<:QuantumOperator}, method::GreenFunctionMethod=BandLanczosMethod(); timer::TimerOutput=qcttimer)
    return EDSolver(ed, operators, method; timer)
end
@inline function ImpuritySolver(
    lattice::AbstractLattice, system::OperatorGenerator, quantumnumbers::OneOrMore{Abelian}, method=BandLanczosMethod(), dtype::Type{<:Number}=valtype(system);
    timer::TimerOutput=qcttimer
)
    ed = ED(lattice, system, quantumnumbers, dtype)
    ops = operators(TBAKind(typeof(quadratic(system.terms)), valtype(system.hilbert)), lattice, system.hilbert)
    return ImpuritySolver(ed, ops, method; timer)
end
@inline function ImpuritySolver(
    lattice::AbstractLattice, hilbert::Hilbert, terms::OneOrMore{Term}, quantumnumbers::OneOrMore{Abelian}, method=BandLanczosMethod(), dtype::Type{<:Number}=valtype(terms);
    neighbors::Union{Int, Neighbors}=nneighbor(terms), periodic::Bool=false, timer::TimerOutput=qcttimer
)
    bs = bonds(lattice, neighbors)
    system = OperatorGenerator(periodic ? bs : filter!(isintracell, bs), hilbert, normalize(terms))
    return ImpuritySolver(lattice, system, quantumnumbers, method, dtype; timer)
end

"""
    CPT(
        unitcell::AbstractLattice, lattice::AbstractLattice, hilbert::Hilbert, terms::OneOrMore{Term}, quantumnumbers::OneOrMore{Abelian},
        method=BandLanczosMethod(), dtype::Type{<:Number}=valtype(terms);
        neighbors::Union{Int, Neighbors}=nneighbor(terms), periodic::Bool=false, timer::TimerOutput=qcttimer
    ) -> CPT

Construct a cluster perturbation theory (CPT) frontend using exact diagonalization as the impurity solver.

`periodic=true` solves the cluster with periodic boundary conditions: the boundary-wrapping bonds are included in the impurity Hamiltonian and subtracted as a momentum-independent real-space matrix in the perturbation, so that the total Hamiltonian is unchanged.
"""
function CPT(
    unitcell::AbstractLattice, lattice::AbstractLattice, hilbert::Hilbert, terms::OneOrMore{Term}, quantumnumbers::OneOrMore{Abelian}, method=BandLanczosMethod(), dtype::Type{<:Number}=valtype(terms);
    neighbors::Union{Int, Neighbors}=nneighbor(terms), periodic::Bool=false, timer::TimerOutput=qcttimer
)
    solver = ImpuritySolver(lattice, hilbert, terms, quantumnumbers, method, dtype; neighbors, periodic, timer)
    pert = Perturbation(lattice, hilbert, terms; neighbors, periodic)
    periodization = Periodization(solver.operators, operators(kind(pert), unitcell, hilbert), unitcell.vectors)
    return QCT(unitcell, lattice, solver, pert, periodization)
end

"""
    CPT(
        unitcell::AbstractLattice, ops_unitcell::OperatorSet, lattice::AbstractLattice, hilbert::Hilbert, interactions::ZeroOrMore{Term}, quantumnumbers::OneOrMore{Abelian},
        method=BandLanczosMethod(), dtype::Type{<:Number}=scalartype(ops_unitcell);
        periodic::Bool=false, timer::TimerOutput=qcttimer
    ) -> CPT

Construct a CPT frontend from pre-computed unitcell operators and interaction terms.

Here, `operators` are rank-2 operators on the unitcell (e.g., from Wannier90) while `interactions` are rank-4 terms (e.g., `Hubbard`).
"""
function CPT(
    unitcell::AbstractLattice, ops_unitcell::OperatorSet, lattice::AbstractLattice, hilbert::Hilbert, interactions::ZeroOrMore{Term}, quantumnumbers::OneOrMore{Abelian},
    method=BandLanczosMethod(), dtype::Type{<:Number}=scalartype(ops_unitcell);
    periodic::Bool=false, timer::TimerOutput=qcttimer
)
    @assert all(==(4), map(rank, ZeroOrMore(interactions))) "CPT error: interactions must be rank-4 terms."
    intraoperators, interoperators, intrabonds, interbonds = embed(unitcell, ops_unitcell, lattice; periodic)
    solver = ImpuritySolver(lattice, OperatorGenerator(intraoperators, intrabonds, hilbert, interactions), quantumnumbers, method, dtype; timer)
    pert = Perturbation(TBA(lattice, OperatorGenerator(interoperators, interbonds, hilbert, ())); periodic)
    periodization = Periodization(solver.operators, operators(kind(pert), unitcell, hilbert), unitcell.vectors)
    bare = _bare_(kind(pert), unitcell, ops_unitcell, hilbert)
    return QCT(unitcell, bare, lattice, solver, pert, periodization)
end

"""
    VCA(
        unitcell::AbstractLattice, lattice::AbstractLattice, hilbert::Hilbert, terms::OneOrMore{Term}, weiss::OneOrMore{Term}, quantumnumbers::OneOrMore{Abelian},
        method=BandLanczosMethod(), dtype::Type{<:Number}=promote_type(valtype(terms), valtype(weiss));
        neighbors::Union{Int, Neighbors}=max(nneighbor(terms), nneighbor(weiss)), periodic::Bool=false, timer::TimerOutput=qcttimer
    ) -> VCA

Construct a Variational Cluster Approach (VCA) frontend using exact diagonalization as the impurity solver.

`periodic=true` solves the cluster with periodic boundary conditions: the boundary-wrapping bonds are included in the impurity Hamiltonian and subtracted as a momentum-independent real-space matrix in the perturbation, so that the total Hamiltonian is unchanged.
"""
function VCA(
    unitcell::AbstractLattice, lattice::AbstractLattice, hilbert::Hilbert, terms::OneOrMore{Term}, weiss::OneOrMore{Term}, quantumnumbers::OneOrMore{Abelian},
    method=BandLanczosMethod(), dtype::Type{<:Number}=promote_type(valtype(terms), valtype(weiss));
    neighbors::Union{Int, Neighbors}=max(nneighbor(terms), nneighbor(weiss)), periodic::Bool=false, timer::TimerOutput=qcttimer
)
    @assert all(==(2), map(rank, OneOrMore(weiss))) "VCA error: weiss must be rank-2 terms."
    solver = ImpuritySolver(lattice, hilbert, (OneOrMore(terms)..., OneOrMore(weiss)...), quantumnumbers, method, dtype; neighbors, periodic, timer)
    pert = Perturbation(lattice, hilbert, terms, weiss; neighbors, periodic)
    periodization = Periodization(solver.operators, operators(kind(pert), unitcell, hilbert), unitcell.vectors)
    return QCT(unitcell, lattice, solver, pert, periodization)
end

"""
    VCA(
        unitcell::AbstractLattice, ops_unitcell::OperatorSet, lattice::AbstractLattice, hilbert::Hilbert, interactions::ZeroOrMore{Term}, weiss::OneOrMore{Term}, quantumnumbers::OneOrMore{Abelian},
        method=BandLanczosMethod(), dtype::Type{<:Number}=promote_type(scalartype(eltype(ops_unitcell)), valtype(weiss));
        periodic::Bool=false, timer::TimerOutput=qcttimer
    ) -> VCA

Construct a VCA frontend from pre-computed unitcell operators, interaction terms, and Weiss field terms.

Here, `operators` are rank-2 operators on the unitcell while `interactions` and `weiss` are standard `Term`s.

`periodic=true` solves the cluster with periodic boundary conditions: the boundary-wrapping bonds are included in the impurity Hamiltonian and subtracted as a momentum-independent real-space matrix in the perturbation, so that the total Hamiltonian is unchanged.
"""
function VCA(
    unitcell::AbstractLattice, ops_unitcell::OperatorSet,
    lattice::AbstractLattice, hilbert::Hilbert,
    interactions::ZeroOrMore{Term}, weiss::OneOrMore{Term},
    quantumnumbers::OneOrMore{Abelian},
    method=BandLanczosMethod(), dtype::Type{<:Number}=promote_type(scalartype(eltype(ops_unitcell)), valtype(weiss));
    periodic::Bool=false, timer::TimerOutput=qcttimer
)
    @assert all(==(4), map(rank, ZeroOrMore(interactions))) "VCA error: interactions must be rank-4 terms."
    @assert all(==(2), map(rank, OneOrMore(weiss))) "VCA error: weiss must be rank-2 terms."
    intraoperators, interoperators, intrabonds, interbonds = embed(unitcell, ops_unitcell, lattice; periodic)
    solver = ImpuritySolver(lattice, OperatorGenerator(intraoperators, intrabonds, hilbert, (ZeroOrMore(interactions)..., OneOrMore(weiss)...)), quantumnumbers, method, dtype; timer)
    tba_weiss = TBA(lattice, OperatorGenerator(intrabonds, hilbert, weiss))
    tba_inter = TBA{typeof(kind(tba_weiss))}(lattice, OperatorGenerator(interoperators, interbonds, hilbert, ()))
    pert = Perturbation(tba_inter, tba_weiss; periodic)
    periodization = Periodization(solver.operators, operators(kind(pert), unitcell, hilbert), unitcell.vectors)
    bare = _bare_(kind(tba_weiss), unitcell, ops_unitcell, hilbert)
    return QCT(unitcell, bare, lattice, solver, pert, periodization)
end
function _bare_(::K, unitcell::AbstractLattice, ops_unitcell::OperatorSet, hilbert::Hilbert) where {K<:TBAKind}
    unit_hilbert = Hilbert([hilbert[site] for site in eachindex(unitcell)])
    quadraticization = Quadraticization{K}(Table(unit_hilbert, Metric(K(), unit_hilbert)))
    return TBA{K}(unitcell, StaticGenerator(ops_unitcell), quadraticization, commutator(K(), unit_hilbert))
end

"""
    embed(unitcell::AbstractLattice, ops_unitcell::OperatorSet, lattice::AbstractLattice; periodic::Bool=false)

Embed unitcell operators onto the lattice, returning intracluster and intercluster operator sets along with their respective bond subsets.

`periodic=true` assigns the boundary-wrapping (intercluster) bonds and their operators to both the intracluster part (so that the impurity solver sees a cluster with periodic boundary conditions) and the intercluster part (so that the perturbation can subtract them as a momentum-independent real-space matrix).

Returns `(intraoperators, interoperators, intrabonds, interbonds)`.
"""
function embed(unitcell::AbstractLattice, ops_unitcell::OperatorSet, lattice::AbstractLattice; periodic::Bool=false)
    initial = sort!(unique!(map(op->round(norm(rcoordinate(op)); digits=14), ops_unitcell)))
    len = maximum(initial)
    lengths = minimumlengths(unitcell, length(initial)-1)
    while lengths[end] <= len
        lengths = minimumlengths(unitcell, length(lengths))
    end
    neighbors = Neighbors(lengths)
    allbonds = bonds(lattice, neighbors)
    interbonds = filter(!isintracell, allbonds)
    intrabonds = periodic ? allbonds : filter(isintracell, allbonds)
    intraoperators = Embedding(unitcell, intrabonds, neighbors)(ops_unitcell)
    interoperators = Embedding(unitcell, interbonds, neighbors)(ops_unitcell)
    return intraoperators, interoperators, intrabonds, interbonds
end

"""
    ComposedEDSolver{E<:EDSolver} <: ImpuritySolver

Composed exact diagonalization solver for partitioned clusters, computing block-diagonal retarded Green's function with caching.
"""
mutable struct ComposedEDSolver{E<:EDSolver} <: ImpuritySolver
    const blocks::Vector{Int}
    const representatives::Vector{E}
    const permutation::Vector{Int}
    const pool::SolverPool{ComposedEDSolver{E}}
    G::Cache
    G⁻¹::Cache
    ∂G::Cache
    function ComposedEDSolver(blocks::AbstractVector{Int}, representatives::AbstractVector{<:EDSolver}, permutation::AbstractVector{Int}, pool::SolverPool, G::Cache, G⁻¹::Cache, ∂G::Cache)
        return new{eltype(representatives)}(blocks, representatives, permutation, pool, G, G⁻¹, ∂G)
    end
    function ComposedEDSolver(blocks::AbstractVector{Int}, representatives::AbstractVector{<:EDSolver}, permutation::AbstractVector{Int})
        S = ComposedEDSolver{eltype(representatives)}
        return new{eltype(representatives)}(blocks, representatives, permutation, SolverPool{S}())
    end
end
@inline Parameters(solver::ComposedEDSolver) = mapreduce(Parameters, merge, solver.representatives)
@inline function update!(solver::ComposedEDSolver; parameters...)
    if length(parameters) > 0
        @assert solver.pool.active==0 "Solver cannot be updated while parallel evaluations are active."
        for rep in solver.representatives
            update!(rep; parameters...)
        end
        empty!(solver.pool.idle)
        setG!(solver)
        setG⁻¹!(solver)
        set∂G!(solver)
    end
    return solver
end
@inline setG!(solver::ComposedEDSolver; ω::Number=1e-4im) = setcache!(solver, :G, [solver.representatives[block](ω) for block in solver.blocks], ω)
@inline setG⁻¹!(solver::ComposedEDSolver; ω::Number=1e-4im) = setcache!(solver, :G⁻¹, [inv(solver.representatives[block], ω) for block in solver.blocks], ω)
@inline set∂G!(solver::ComposedEDSolver; ω::Number=1e-4im) = setcache!(solver, :∂G, [derivative(solver.representatives[block], ω) for block in solver.blocks], ω)
# assemble the per-block matrices `ms` into the block-diagonal composed cache `field` at frequency `ω`, then permute
function setcache!(solver::ComposedEDSolver, field::Symbol, ms::Vector{<:AbstractMatrix}, ω::Number)
    if isdefined(solver, field)
        cache = getfield(solver, field)
        fill!(cache.data, 0)
    else
        cache = Cache(ω, zeros(ComplexF64, mapreduce(size, .+, ms)))
        setfield!(solver, field, cache)
    end
    cache.ω = ω
    row, col = 1, 1
    for block in solver.blocks
        m = ms[block]
        inc_row, inc_col = size(m)
        cache.data[row:row+inc_row-1, col:col+inc_col-1] = m
        row += inc_row
        col += inc_col
    end
    cache.data[:] = @view cache.data[solver.permutation, solver.permutation]
    return solver
end
function new_solver(solver::ComposedEDSolver)
    representatives = map(new_solver, solver.representatives)
    n = sum(block->size(solver.representatives[block].gf.L, 1), solver.blocks)
    return ComposedEDSolver(solver.blocks, representatives, solver.permutation, solver.pool, Cache(n, n), Cache(n, n), Cache(n, n))
end

"""
    (solver::ComposedEDSolver)(ω::Number) -> Matrix{ComplexF64}

Evaluate the block-diagonal retarded Green's function at frequency `ω` using cached results when available.
"""
@inline function (solver::ComposedEDSolver)(ω::Number)
    current = current_solver(solver)
    current === solver || return current(ω)
    (isdefined(solver, :G) && ω≈solver.G.ω) || setG!(solver; ω=ω)
    return solver.G.data
end

"""
    inv(solver::ComposedEDSolver, ω::Number) -> Matrix{ComplexF64}

Return the inverse of the block-diagonal retarded Green's function at frequency `ω` using cached results when available.
"""
function Base.inv(solver::ComposedEDSolver, ω::Number)
    current = current_solver(solver)
    current === solver || return inv(current, ω)
    (isdefined(solver, :G⁻¹) && ω≈solver.G⁻¹.ω) || setG⁻¹!(solver; ω=ω)
    return solver.G⁻¹.data
end

"""
    derivative(solver::ComposedEDSolver, ω::Number) -> Matrix{ComplexF64}

The frequency derivative of the block-diagonal retarded Green's function at frequency `ω` using cached results when available.
"""
function derivative(solver::ComposedEDSolver, ω::Number)
    current = current_solver(solver)
    current === solver || return derivative(current, ω)
    (isdefined(solver, :∂G) && ω≈solver.∂G.ω) || set∂G!(solver; ω=ω)
    return solver.∂G.data
end

"""
    Ω(solver::ComposedEDSolver) -> Float64

Return the grand potential of the composed exact diagonalization solver.
"""
function Ω(solver::ComposedEDSolver)
    result = 0.0
    for block in solver.blocks
        result += Ω(solver.representatives[block])
    end
    return result
end

"""
    ImpuritySolver(
        lattice::AbstractLattice, hilbert::Hilbert, terms::OneOrMore{Term}, partition::OneOrMore{Pair}, method=BandLanczosMethod(), dtype::Type{<:Number}=valtype(terms);
        neighbors::Union{Int, Neighbors}=nneighbor(terms), timer::TimerOutput=qcttimer
    ) -> ComposedEDSolver

Construct an exact diagonalization based impurity solver for a partitioned lattice, where `partition` maps cluster indices to tuples of site clusters and quantum numbers.
"""
function ImpuritySolver(
    lattice::AbstractLattice, hilbert::Hilbert, terms::OneOrMore{Term}, partition::OneOrMore{Pair}, method=BandLanczosMethod(), dtype::Type{<:Number}=valtype(terms);
    neighbors::Union{Int, Neighbors}=nneighbor(terms), timer::TimerOutput=qcttimer
)
    blocks = Int[]
    sites = Int[]
    for (block, (clusters, _)) in enumerate(OneOrMore(partition))
        for cluster in OneOrMore(clusters)
            push!(blocks, block)
            append!(sites, cluster)
        end
    end
    sites = sortperm(sites)
    neighbors = isa(neighbors, Int) ? Neighbors(lattice, neighbors) : neighbors
    representatives = [
        begin
            subsites = first(OneOrMore(clusters))
            sublattice = Lattice(map(site->lattice[site], subsites)...)
            subhilbert = Hilbert([hilbert[site] for site in subsites])
            ImpuritySolver(sublattice, subhilbert, terms, quantumnumbers, method, dtype; neighbors, timer)
        end
        for (clusters, quantumnumbers) in OneOrMore(partition)
    ]
    permutation = invperm(sortperm(
        operators(TBAKind(typeof(quadratic(terms)), valtype(hilbert)), lattice, hilbert);
        by=op->sites[op.index.site]
    ))
    return ComposedEDSolver(blocks, representatives, permutation)
end

"""
    CPT(
        unitcell::AbstractLattice, lattice::AbstractLattice, hilbert::Hilbert, terms::OneOrMore{Term}, partition::OneOrMore{Pair}, method=BandLanczosMethod(), dtype::Type{<:Number}=valtype(terms);
        neighbors::Union{Int, Neighbors}=nneighbor(terms), timer::TimerOutput=qcttimer
    ) -> CPT

Construct a cluster perturbation theory (CPT) frontend using exact diagonalization as the impurity solver with lattice partitioning.
"""
function CPT(
    unitcell::AbstractLattice, lattice::AbstractLattice, hilbert::Hilbert, terms::OneOrMore{Term}, partition::OneOrMore{Pair}, method=BandLanczosMethod(), dtype::Type{<:Number}=valtype(terms);
    neighbors::Union{Int, Neighbors}=nneighbor(terms), timer::TimerOutput=qcttimer
)
    solver = ImpuritySolver(lattice, hilbert, terms, partition, method, dtype; neighbors, timer)
    table = zeros(Int, length(lattice))
    num = 1
    for (clusters, _) in OneOrMore(partition)
        for cluster in OneOrMore(clusters)
            for site in cluster
                table[site] = num
            end
            num += 1
        end
    end
    pert = Perturbation(
        filter!(bonds(lattice, neighbors)) do bond
            isintracell(bond) || return true
            length(bond)==2 && return table[bond[1].site] ≠ table[bond[2].site]
            return false
        end,
        hilbert, terms
    )
    tbakind = kind(pert)
    opsₗ = operators(tbakind, lattice, hilbert)
    opsᵤ = operators(tbakind, unitcell, hilbert)
    periodization = Periodization(opsₗ, opsᵤ, unitcell.vectors)
    return QCT(unitcell, lattice, solver, pert, periodization)
end

"""
    VCA(
        unitcell::AbstractLattice, lattice::AbstractLattice, hilbert::Hilbert, terms::OneOrMore{Term}, weiss::OneOrMore{Term}, partition::OneOrMore{Pair},
        method=BandLanczosMethod(), dtype::Type{<:Number}=promote_type(valtype(terms), valtype(weiss));
        neighbors::Union{Int, Neighbors}=max(nneighbor(terms), nneighbor(weiss)), timer::TimerOutput=qcttimer
    ) -> VCA

Construct a Variational Cluster Approach (VCA) frontend using exact diagonalization as the impurity solver with lattice partitioning.

The rank-2 Weiss terms are added to the Hamiltonian of every sub-cluster; any Weiss operator coupling different sub-clusters is silently dropped, so each Weiss term must be confined within a single sub-cluster.
"""
function VCA(
    unitcell::AbstractLattice, lattice::AbstractLattice, hilbert::Hilbert, terms::OneOrMore{Term}, weiss::OneOrMore{Term}, partition::OneOrMore{Pair},
    method=BandLanczosMethod(), dtype::Type{<:Number}=promote_type(valtype(terms), valtype(weiss));
    neighbors::Union{Int, Neighbors}=max(nneighbor(terms), nneighbor(weiss)), timer::TimerOutput=qcttimer
)
    @assert all(==(2), map(rank, OneOrMore(weiss))) "VCA error: weiss must be rank-2 terms."
    solver = ImpuritySolver(lattice, hilbert, (OneOrMore(terms)..., OneOrMore(weiss)...), partition, method, dtype; neighbors, timer)
    table = zeros(Int, length(lattice))
    num = 1
    for (clusters, _) in OneOrMore(partition)
        for cluster in OneOrMore(clusters)
            for site in cluster
                table[site] = num
            end
            num += 1
        end
    end
    bonds₁ = filter!(bonds(lattice, neighbors)) do bond
        isintracell(bond) || return true
        length(bond)==2 && return table[bond[1].site] ≠ table[bond[2].site]
        return false
    end
    bonds₂ = filter!(bonds(lattice, neighbors)) do bond
        isintracell(bond) || return false
        length(bond)==2 && return table[bond[1].site] == table[bond[2].site]
        return true
    end
    pert = Perturbation(bonds₁, bonds₂, hilbert, terms, weiss)
    tbakind = kind(pert)
    opsₗ = operators(tbakind, lattice, hilbert)
    opsᵤ = operators(tbakind, unitcell, hilbert)
    periodization = Periodization(opsₗ, opsᵤ, unitcell.vectors)
    return QCT(unitcell, lattice, solver, pert, periodization)
end

end # module
