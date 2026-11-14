using LinearAlgebra: Diagonal, I, axpby!, dot, inv!, logabsdet, lu!, mul!, tr
using Roots: Brent, find_zero
using TimerOutputs: TimerOutput
using Optim: LBFGS, Options, optimize
using QuadGK: quadgk
using QuantumLattices: AbstractLattice, Algorithm, Assignment, Bond, BrillouinZone, CoordinatedIndex, Data, Fock, Generator, Hilbert, Index, LatticeModel, Metric, Neighbors, OneOrMore, ReciprocalSpace, Table, Term, ZeroAtLeast
using QuantumLattices: atol, bonds, derivative, expand, isannihilation, isintracell, issubordinate, nneighbor, rank, rcoordinate, rtol
using StaticArrays: SVector
using TightBindingApproximation: TBAKind

import QuantumLattices: Parameters, dimension, kind, matrix, options, run!, update!
import TightBindingApproximation: DensityOfStates, DensityOfStatesData, TBA
import TightBindingApproximation.Fitting: optimize!

"""
    const qcttimer

Default shared timer for all quantum cluster theory methods.
"""
const qcttimer = TimerOutput()

"""
    operators(tbakind::TBAKind{:TBA}, lattice::AbstractLattice, hilbert::Hilbert{<:Fock}, table::Table=Table(hilbert, Metric(tbakind, hilbert))) -> Vector{<:CoordinatedIndex}
    operators(tbakind::TBAKind{:BdG}, lattice::AbstractLattice, hilbert::Hilbert{<:Fock}, table::Table=Table(hilbert, Metric(tbakind, hilbert))) -> Vector{<:CoordinatedIndex}

Get the single-particle operators sorted by table index.
For TBA kind, returns only annihilation operators; for BdG kind, returns all operators.
"""
function operators(tbakind::TBAKind{:TBA}, lattice::AbstractLattice, hilbert::Hilbert{<:Fock}, table::Table=Table(hilbert, Metric(tbakind, hilbert)))
    result = [CoordinatedIndex(Index(site, fockindex), coordinate, zero(coordinate)) for (site, coordinate) in enumerate(lattice) for fockindex in hilbert[site] if isannihilation(fockindex)]
    return sort!(result; by=index->table[index])
end
function operators(tbakind::TBAKind{:BdG}, lattice::AbstractLattice, hilbert::Hilbert{<:Fock}, table::Table=Table(hilbert, Metric(tbakind, hilbert)))
    result = [CoordinatedIndex(Index(site, fockindex), coordinate, zero(coordinate)) for (site, coordinate) in enumerate(lattice) for fockindex in hilbert[site]]
    return sort!(result; by=index->table[index])
end

"""
    quadratic(terms::ZeroAtLeast{Term}) -> Tuple

Extract the quadratic (rank-2) terms from a collection of terms.
"""
@generated quadratic(terms::ZeroAtLeast{Term}) = Expr(:tuple, [:(terms[$i]) for (i, T) in enumerate(fieldtypes(terms)) if rank(T)==2]...)

"""
    ImpuritySolver <: LatticeModel

Abstract type for impurity solvers used in quantum cluster theory calculations.
Subtypes must implement the call syntax `solver(ω)` to return the solver's response function at frequency `ω`.
"""
abstract type ImpuritySolver <: LatticeModel end
@inline Base.valtype(::Type{<:ImpuritySolver}) = Matrix{ComplexF64}

"""
    β(solver::ImpuritySolver) -> Float64

Return the inverse temperature associated with `solver`. `Inf` denotes zero temperature and is returned by default. Concrete finite-temperature solvers should override this generic function to return their inverse temperature.

Temperature is a construction-time property of the solver. To work at a different temperature, construct a new solver; `update!` does not change it.
"""
@inline β(solver::ImpuritySolver) = Inf

"""
    inv(solver::ImpuritySolver, ω::Number) -> Matrix{ComplexF64}

Get the inverse of the retarded Green's function at frequency `ω`
"""
@inline Base.inv(solver::ImpuritySolver, ω::Number) = inv(solver(ω))

"""
    SolverPool{S<:ImpuritySolver}

A pool of borrowed solvers of the same concrete type `S` for concurrent evaluations. The `idle` vector contains solvers available for borrowing, `active` counts solvers currently checked out, and `lock` synchronizes changes to the pool.

A solver supporting [`with_solver`](@ref) owns a `SolverPool` and implements [`new_solver`](@ref). Pool creation is cheap; borrowed solvers and their evaluation caches are created lazily. Pools are intended for tasks within one Julia process and should not be serialized for distributed execution.
"""
mutable struct SolverPool{S<:ImpuritySolver}
    const idle::Vector{S}
    const lock::ReentrantLock
    active::Int
end
@inline SolverPool{S}() where {S<:ImpuritySolver} = SolverPool(S[], ReentrantLock(), 0)

"""
    new_solver(solver::ImpuritySolver) -> typeof(solver)

Construct a new solver of the same concrete type for use in a [`SolverPool`](@ref). Implementations should share immutable model data and already-constructed Green's function data while creating independent evaluation caches and workspaces. This is not a deep copy or a fresh model construction.

Concrete impurity solvers supporting [`with_solver`](@ref) must implement this interface.
"""
function new_solver(solver::ImpuritySolver)
    error("Solver pooling is not supported by $(typeof(solver)); implement new_solver for this solver type.")
end

"""
    current_solver(solver::ImpuritySolver) -> typeof(solver)

Return the solver borrowed by the current task for `solver`, or return `solver` itself when no borrowed solver is bound. This is how the ordinary `solver(ω)`, `inv(solver, ω)` and `derivative(solver, ω)` interfaces transparently use task-private caches within [`with_solver`](@ref).

A binding belongs to the task that created it and must not be inherited by another task. Use [`with_solver`](@ref) explicitly in each spawned task.
"""
@inline function current_solver(solver::ImpuritySolver)
    lease = get(task_local_storage(), solver, nothing)
    isnothing(lease) && return solver
    lease.owner === current_task() || error("A borrowed solver cannot be inherited by another task; use with_solver in the child task.")
    return lease.solver::typeof(solver)
end

"""
    with_solver(f, solver::ImpuritySolver)

Evaluate `f` with a solver borrowed from `solver.pool` and bound to the current task. Within the scope, calls to `solver(ω)`, `inv(solver, ω)` and `derivative(solver, ω)` use the borrowed solver's caches and workspace. Without a borrowed solver, these calls use the original solver directly.

The scope may cover a whole frequency slice, so cached matrices and workspaces are reused throughout the slice. Cached matrices returned inside the scope must not be used after it exits. Nested scopes in the same task reuse the same borrowed solver. Each spawned task must enter its own scope.

Concrete solvers supporting this interface own a [`SolverPool`](@ref) and implement [`new_solver`](@ref).
"""
function with_solver(f, solver::ImpuritySolver)
    storage = task_local_storage()
    previous = get(storage, solver, nothing)
    if !isnothing(previous) && previous.owner===current_task()
        return f()
    end
    pool = solver.pool
    borrowed = lock(pool.lock) do
        if pool.active==0 && isempty(pool.idle)
            solver(1e-4im)
        end
        borrowed = isempty(pool.idle) ? new_solver(solver) : pop!(pool.idle)
        pool.active += 1
        return borrowed
    end
    storage[solver] = (owner=current_task(), solver=borrowed)
    try
        return f()
    finally
        if isnothing(previous)
            delete!(storage, solver)
        else
            storage[solver] = previous
        end
        lock(pool.lock) do
            push!(pool.idle, borrowed)
            pool.active -= 1
        end
    end
end

"""
    Perturbation

Abstract type for perturbations in quantum cluster theory.
Subtypes must implement `kind`, `update!`, and the call syntax `perturbation(k)` returning the perturbation matrix at momentum `k`.
"""
abstract type Perturbation end
@inline kind(perturbation::Perturbation) = kind(typeof(perturbation))

"""
    CPTPerturbation{V<:TBA} <: Perturbation

CPT (cluster perturbation theory) perturbation containing the intercluster quadratic terms of a system.

When `periodic` is `true`, the intercluster terms are also subtracted as a momentum-independent real-space matrix, so that the same terms can be included in the impurity solver as periodic boundary conditions of the cluster without changing the total Hamiltonian.
"""
struct CPTPerturbation{V<:TBA} <: Perturbation
    intercluster::V
    periodic::Bool
end
@inline CPTPerturbation(intercluster::TBA) = CPTPerturbation(intercluster, false)
@inline kind(::Type{<:CPTPerturbation{V}}) where {V<:TBA} = kind(V)
@inline update!(perturbation::CPTPerturbation; parameters...) = (update!(perturbation.intercluster; parameters...); perturbation)
@inline function (perturbation::CPTPerturbation)(k::Union{AbstractVector{<:Number}, Nothing}=nothing)
    return perturbation.periodic ? matrix(perturbation.intercluster, k)-matrix(perturbation.intercluster) : matrix(perturbation.intercluster, k)
end

"""
    Perturbation(intercluster::TBA; periodic::Bool=false) -> CPTPerturbation
    Perturbation(lattice::AbstractLattice, hilbert::Hilbert, terms::OneOrMore{Term}; neighbors::Union{Int, Neighbors}=nneighbor(terms), periodic::Bool=false) -> CPTPerturbation
    Perturbation(bonds::AbstractVector{<:Bond}, hilbert::Hilbert, terms::OneOrMore{Term}; periodic::Bool=false) -> CPTPerturbation

Construct a CPT perturbation from a pre-built `TBA`, or from a lattice/hilbert/terms, or from bonds/hilbert/terms.

`periodic=true` indicates that the intercluster terms are also present in the impurity solver as periodic boundary conditions of the cluster, so that they are subtracted as a momentum-independent real-space matrix.
"""
@inline Perturbation(intercluster::TBA; periodic::Bool=false) = CPTPerturbation(intercluster, periodic)
@inline function Perturbation(lattice::AbstractLattice, hilbert::Hilbert, terms::OneOrMore{Term}; neighbors::Union{Int, Neighbors}=nneighbor(terms), periodic::Bool=false)
    return Perturbation(filter!(!isintracell, bonds(lattice, neighbors)), hilbert, terms; periodic)
end
function Perturbation(bonds::AbstractVector{<:Bond}, hilbert::Hilbert, terms::OneOrMore{Term}; periodic::Bool=false)
    return CPTPerturbation(TBA(Generator(bonds, hilbert, quadratic(OneOrMore(terms)); half=false)), periodic)
end

"""
    VCAPerturbation{V<:TBA, W<:TBA} <: Perturbation

VCA (Variational Cluster Approach) perturbation containing both intercluster quadratic terms and Weiss field terms of a system.

When `periodic` is `true`, the intercluster terms are also subtracted as a momentum-independent real-space matrix (like the Weiss terms), so that they can be included in the impurity solver as periodic boundary conditions of the cluster without changing the total Hamiltonian.
"""
struct VCAPerturbation{V<:TBA, W<:TBA} <: Perturbation
    intercluster::V
    weiss::W
    periodic::Bool
    function VCAPerturbation(intercluster::TBA, weiss::TBA, periodic::Bool=false)
        @assert kind(intercluster)==kind(weiss) "VCAPerturbation error: mismatched TBAKind for intercluster and weiss subsystem."
        new{typeof(intercluster), typeof(weiss)}(intercluster, weiss, periodic)
    end
end
@inline kind(::Type{<:VCAPerturbation{V}}) where {V<:TBA} = kind(V)
@inline function update!(perturbation::VCAPerturbation; parameters...)
    update!(perturbation.intercluster; parameters...)
    update!(perturbation.weiss; parameters...)
    return perturbation
end
@inline function (perturbation::VCAPerturbation)(k::Union{AbstractVector{<:Number}, Nothing}=nothing)
    result = matrix(perturbation.intercluster, k) - matrix(perturbation.weiss)
    perturbation.periodic && (result -= matrix(perturbation.intercluster))
    return result
end

"""
    Perturbation(intercluster::TBA, weiss::TBA; periodic::Bool=false) -> VCAPerturbation
    Perturbation(
        lattice::AbstractLattice, hilbert::Hilbert, terms::OneOrMore{Term}, weiss::OneOrMore{Term};
        neighbors::Union{Int, Neighbors}=max(nneighbor(terms), nneighbor(weiss)), periodic::Bool=false
    ) -> VCAPerturbation
    Perturbation(
        bonds₁::AbstractVector{<:Bond}, bonds₂::AbstractVector{<:Bond}, hilbert::Hilbert, terms::OneOrMore{Term}, weiss::OneOrMore{Term};
        periodic::Bool=false
    ) -> VCAPerturbation

Construct a VCA perturbation from pre-built `TBA` objects, or from lattice/hilbert/terms/weiss terms, or from separated bonds.

`periodic=true` indicates that the intercluster terms are also present in the impurity solver as periodic boundary conditions of the cluster, so that they are subtracted as a momentum-independent real-space matrix.
"""
@inline Perturbation(intercluster::TBA, weiss::TBA; periodic::Bool=false) = VCAPerturbation(intercluster, weiss, periodic)
@inline function Perturbation(
    lattice::AbstractLattice, hilbert::Hilbert, terms::OneOrMore{Term}, weiss::OneOrMore{Term};
    neighbors::Union{Int, Neighbors}=max(nneighbor(terms), nneighbor(weiss)), periodic::Bool=false
)
    bonds₀ = bonds(lattice, neighbors)
    bonds₁, bonds₂ = eltype(bonds₀)[], eltype(bonds₀)[]
    for bond in bonds₀
        isintracell(bond) ? push!(bonds₂, bond) : push!(bonds₁, bond)
    end
    return Perturbation(bonds₁, bonds₂, hilbert, terms, weiss; periodic)
end
function Perturbation(bonds₁::AbstractVector{<:Bond}, bonds₂::AbstractVector{<:Bond}, hilbert::Hilbert, terms::OneOrMore{Term}, weiss::OneOrMore{Term}; periodic::Bool=false)
    terms = quadratic(OneOrMore(terms))
    weiss = quadratic(OneOrMore(weiss))
    kind = TBAKind(typeof((terms..., weiss...)), valtype(hilbert))
    H = Generator(bonds₁, hilbert, terms; half=false)
    W = Generator(bonds₂, hilbert, weiss; half=false)
    return VCAPerturbation(TBA{typeof(kind)}(H), TBA{typeof(kind)}(W), periodic)
end

"""
    Periodization{N}

Structure for crystallographic periodization in quantum cluster theory.
Stores the coordinates of lattice operators and groups them by equivalence under lattice translations.
"""
struct Periodization{N}
    coordinates::Vector{SVector{N, Float64}}
    groups::Vector{Vector{Int}}
end

"""
    Periodization(
        ops_lattice::AbstractVector{<:CoordinatedIndex}, ops_unitcell::AbstractVector{<:CoordinatedIndex}, vectors::AbstractVector{<:AbstractVector{<:Number}};
        atol=atol, rtol=rtol
    ) -> Periodization

Construct a `Periodization` object by grouping lattice operators into translation-equivalent sets.
"""
function Periodization(ops_lattice::AbstractVector{<:CoordinatedIndex}, ops_unitcell::AbstractVector{<:CoordinatedIndex}, vectors::AbstractVector{<:AbstractVector{<:Number}}; atol=atol, rtol=rtol)
    coordinates = map(rcoordinate, ops_lattice)
    groups = Vector{Int}[]
    for op_unitcell in ops_unitcell
        group = Int[]
        for (i, op_lattice) in enumerate(ops_lattice)
            op_unitcell.index.internal == op_lattice.index.internal && issubordinate(rcoordinate(op_unitcell)-rcoordinate(op_lattice), vectors; atol, rtol) && push!(group, i)
        end
        push!(groups, group)
    end
    return Periodization(coordinates, groups)
end

"""
    (periodization::Periodization)(data::AbstractMatrix{<:Number}, k::AbstractVector{<:Number}) -> Matrix{ComplexF64}

Apply crystallographic periodization to data at a given crystal momentum `k`.
"""
function (periodization::Periodization)(data::AbstractMatrix{<:Number}, k::AbstractVector{<:Number})
    result = zeros(ComplexF64, length(periodization.groups), length(periodization.groups))
    for (i, groupᵢ) in enumerate(periodization.groups), (j, groupⱼ) in enumerate(periodization.groups)
        for m in groupᵢ, n in groupⱼ
            result[i, j] += data[m, n] * exp(1im*dot(k, periodization.coordinates[n]-periodization.coordinates[m]))
        end
    end
    L = count(periodization)
    for index in eachindex(result)
        result[index] /= L
    end
    return result
end

"""
    count(periodization::Periodization) -> Int

Return the number of unit cells in the cluster (i.e., the ratio of cluster size to unitcell size).
"""
@inline Base.count(periodization::Periodization) = length(periodization.coordinates)÷length(periodization.groups)

"""
    matrix(periodization::Periodization, k::AbstractVector{<:Number}) -> Matrix{ComplexF64}

The periodization as a linear map `U` such that the periodized data is `U*data*U'`.

Precomputing the map shares the momentum-dependent phase factors across repeated evaluations at the same momentum (e.g., over a frequency grid), turning each evaluation into two small matrix multiplications instead of recomputing the phases per call.
"""
function matrix(periodization::Periodization, k::AbstractVector{<:Number})
    L = count(periodization)
    result = zeros(ComplexF64, length(periodization.groups), length(periodization.coordinates))
    for (i, group) in enumerate(periodization.groups), m in group
        result[i, m] = exp(-1im*dot(k, periodization.coordinates[m]))/sqrt(L)
    end
    return result
end

"""
    QCT{U<:AbstractLattice, B<:TBA, L<:AbstractLattice, I<:ImpuritySolver, V<:Perturbation, P<:Periodization} <: LatticeModel

Quantum cluster theory frontend that combines an impurity solver, a bare tight-binding model, perturbation, and crystallographic periodization to compute the Green's function of a system.
"""
struct QCT{U<:AbstractLattice, B<:TBA, L<:AbstractLattice, I<:ImpuritySolver, V<:Perturbation, P<:Periodization} <: LatticeModel
    unitcell::U
    bare::B
    lattice::L
    solver::I
    perturbation::V
    periodization::P
end
@inline Parameters(qct::QCT) = Parameters(qct.solver)
@inline function update!(qct::QCT; parameters...)
    update!(qct.bare; parameters...)
    update!(qct.solver; parameters...)
    update!(qct.perturbation; parameters...)
    return qct
end

"""
    QCT(unitcell::AbstractLattice, lattice::AbstractLattice, solver::ImpuritySolver, perturbation::Perturbation, periodization::Periodization)

Construct a quantum cluster theory frontend from a unitcell, a lattice, an impurity solver, a perturbation, and a periodization. The bare tight-binding system is constructed from the intercluster quadratic terms of the perturbation.
"""
@inline function QCT(unitcell::AbstractLattice, lattice::AbstractLattice, solver::ImpuritySolver, perturbation::Perturbation, periodization::Periodization)
    intercluster = perturbation.intercluster
    isempty(intercluster.system.terms) && error("QCT error: the bare tight-binding system is not supplied explicitly.")
    hilbert = intercluster.system.hilbert
    bare = TBA{typeof(kind(intercluster))}(unitcell, Hilbert([hilbert[site] for site in eachindex(unitcell)]), intercluster.system.terms)
    return QCT(unitcell, bare, lattice, solver, perturbation, periodization)
end

"""
    β(qct::Union{QCT, Algorithm{<:QCT}}) -> Float64

Return the inverse temperature of the impurity solver used by the quantum cluster theory frontend or algorithm. The temperature remains a construction-time property of the underlying solver.
"""
@inline β(qct::Algorithm{<:QCT}) = β(qct.frontend)
@inline β(qct::QCT) = β(qct.solver)

"""
    dimension(qct::Union{QCT, Algorithm{<:QCT}}) -> Int

Get the dimension of the single-particle basis of the periodized Green's function.
"""
@inline dimension(qct::Algorithm{<:QCT}) = dimension(qct.frontend)
@inline dimension(qct::QCT) = length(operators(kind(qct.perturbation), qct.unitcell, qct.perturbation.intercluster.system.hilbert, qct.perturbation.intercluster.quadraticization.table))

"""
    CPT{U<:AbstractLattice, B<:TBA, L<:AbstractLattice, I<:ImpuritySolver, V<:CPTPerturbation, P<:Periodization}

Alias for [`QCT`](@ref) with `V<:CPTPerturbation`, representing cluster perturbation theory.
"""
const CPT{U<:AbstractLattice, B<:TBA, L<:AbstractLattice, I<:ImpuritySolver, V<:CPTPerturbation, P<:Periodization} = QCT{U, B, L, I, V, P}

"""
    VCA{U<:AbstractLattice, B<:TBA, L<:AbstractLattice, I<:ImpuritySolver, V<:VCAPerturbation, P<:Periodization}

Alias for [`QCT`](@ref) with `V<:VCAPerturbation`, representing the Variational Cluster Approach (VCA).
"""
const VCA{U<:AbstractLattice, B<:TBA, L<:AbstractLattice, I<:ImpuritySolver, V<:VCAPerturbation, P<:Periodization} = QCT{U, B, L, I, V, P}

"""
    (qct::Union{QCT, Algorithm{<:QCT}})(ω::Number, k::Union{AbstractVector{<:Number}, Nothing}=nothing; periodization::Bool=true)

Evaluate the Green's function at frequency `ω` and momentum `k` by use of quantum cluster theory.
When `k` is `nothing`, no periodization is performed even if `periodization=true`.
"""
@inline (qct::Algorithm{<:QCT})(ω::Number, k::Union{AbstractVector{<:Number}, Nothing}=nothing; periodization::Bool=true) = (qct.frontend)(ω, k; periodization)
function (qct::QCT)(ω::Number, k::Union{AbstractVector{<:Number}, Nothing}=nothing; periodization::Bool=true)
    G⁻¹, V = inv(qct.solver, ω), qct.perturbation(k)
    result = inv(G⁻¹-V)
    !isnothing(k) && periodization && (result = qct.periodization(result, k))
    return result
end

"""
    TBA(qct::Union{QCT, Algorithm{<:QCT}}) -> TBA

Return the bare tight-binding system on the unitcell of a quantum cluster theory, constructed from the original physical quadratic terms or operators when the frontend is built. Its Bloch Hamiltonian is the bare band structure `h₀(k)`, and its velocity vertices (`velocity`) enter e.g. the `Conductivity` task.

The Weiss fields of VCA frontend are excluded.
"""
@inline TBA(qct::Algorithm{<:QCT}) = TBA(qct.frontend)
@inline TBA(qct::QCT) = qct.bare

"""
    Ω(qct::Algorithm{<:QCT}; kwargs...) -> Float64
    Ω(
        qct::QCT;
        brillouinzone::BrillouinZone=BrillouinZone(qct.lattice, 100), μ::Real=0.0, atol::Real=1e-6, rtol::Real=1e-6, maxevals::Int=10^6
    ) -> Float64

Compute the grand potential per unit cell of the quantum cluster theory system.

For `Algorithm{<:VCA}`, this delegates to the second method.
"""
@inline Ω(qct::Algorithm{<:QCT}; kwargs...) = Ω(qct.frontend; kwargs...)
function Ω(qct::QCT; brillouinzone::BrillouinZone=BrillouinZone(qct.lattice, 100), μ::Real=0.0, atol::Real=1e-6, rtol::Real=1e-6, maxevals::Int=10^6)
    Vs = [qct.perturbation(k) for k in brillouinzone]
    buffer = Matrix{ComplexF64}(undef, size(first(Vs)))
    function f(ω::Real)
        result = 0.0
        G = qct.solver(1im*ω+μ)
        for V in Vs
            # in-place equivalent of `result -= log(abs(det(I-V*G)))`
            copyto!(buffer, I)
            mul!(buffer, V, G, -1, true)
            result -= logabsdet(lu!(buffer))[1]
        end
        return result / length(brillouinzone) / π
    end
    part₁ = quadgk(f, 0, Inf; atol, rtol, maxevals)[1]
    part₂ = real(mapreduce(tr, +, Vs)) / length(brillouinzone) / 2
    result = (Ω(qct.solver) + (part₁ + part₂)/factor(kind(qct.perturbation))) / count(qct.periodization)
    return result::Float64
end
@inline factor(::TBAKind{:TBA}) = 1
@inline factor(::TBAKind{:BdG}) = 2

"""
    expectation(qct::Algorithm{<:QCT}, m::Union{AbstractMatrix{<:Number}, Function, Symbol}; kwargs...) -> ComplexF64
    expectation(
        qct::QCT, m::Union{AbstractMatrix{<:Number}, Function, Symbol};
        brillouinzone::BrillouinZone=BrillouinZone(qct.lattice, 100), μ::Real=0.0, p::Real=1.0, atol::Real=1e-6, rtol::Real=1e-6, maxevals::Int=10^6
    ) -> ComplexF64

Compute the expectation value of an operator `m` (matrix, or function of `k`, or the symbol specifies the Weiss term in VCA) over the quantum cluster theory system by integrating over the Brillouin zone and frequency.

For `Algorithm{<:QCT}`, this delegates to the second method.
"""
@inline expectation(qct::Algorithm{<:QCT}, m::Union{AbstractMatrix{<:Number}, Function, Symbol}; kwargs...) = expectation(qct.frontend, m; kwargs...)
function expectation(qct::VCA, m::Symbol; kwargs...)
    weiss = update!(deepcopy(qct.perturbation.weiss); m=>1)
    selected = TBA{typeof(kind(weiss))}(Generator(expand(weiss.system, m)), weiss.quadraticization, weiss.commutator)
    f(k::AbstractVector{<:Number}) = matrix(selected, k).H.data
    return expectation(qct, f; kwargs...)
end
function expectation(
    qct::QCT, m::Union{AbstractMatrix{<:Number}, Function};
    brillouinzone::BrillouinZone=BrillouinZone(qct.lattice, 100), μ::Real=0.0, p::Real=1.0, atol::Real=1e-6, rtol::Real=1e-6, maxevals::Int=10^6
)
    Vs = [qct.perturbation(k) for k in brillouinzone]
    Ss = [_matrix_(m, k) for k in brillouinzone]
    Ts = [tr(S) for S in Ss]
    buffer = Matrix{ComplexF64}(undef, size(first(Vs)))
    function f(ω::Real)
        result = Complex(0.0)
        G⁻¹ = inv(qct.solver, 1im*ω+μ)
        for (V, S, T) in zip(Vs, Ss, Ts)
            # in-place equivalent of `result += tr(S*inv(G⁻¹-V)) - T/(1im*ω-p)`
            copyto!(buffer, G⁻¹)
            axpby!(-1, V, 1, buffer)
            result += trprod(S, inv!(lu!(buffer))) - T/(1im*ω-p)
        end
        return result / length(brillouinzone) / 2π
    end
    result = (quadgk(f, -Inf, 0; atol, rtol, maxevals)[1] + quadgk(f, 0, Inf; atol, rtol, maxevals)[1]) / length(qct.lattice)
    return result
end
@inline _matrix_(m::AbstractMatrix{<:Number}, ::AbstractVector{<:Number}) = m
@inline _matrix_(m::Function, k::AbstractVector{<:Number}) = m(k)::AbstractMatrix{<:Number}
# Compute `tr(A*B)` without forming the product matrix
@inline function trprod(A::AbstractMatrix, B::AbstractMatrix)
    n = size(A, 1)
    @assert n==size(A, 2)==size(B, 1)==size(B, 2)
    s = zero(promote_type(eltype(A), eltype(B)))
    @inbounds for j in 1:n, i in 1:n
        s += A[i, j]*B[j, i]
    end
    return s
end

"""
    filling(qct::Algorithm{<:QCT}; kwargs...) -> Float64
    filling(
        qct::QCT;
        brillouinzone::BrillouinZone=BrillouinZone(qct.lattice, 100), μ::Real=0.0, atol::Real=1e-6, rtol::Real=1e-6, maxevals::Int=10^6
    ) -> Float64

Compute the filling (particle number per lattice site, summed over spins and orbitals) of a quantum cluster theory system at the given chemical potential `μ`. For superconducting (BdG) systems, only the particle (annihilation) sector of the Nambu space is counted, so no double counting occurs.

The chemical potential enters by shifting the frequency argument of the impurity solver's Green's function, so it is *additional* to any chemical potential term already present in the Hamiltonian, and changing it does not require re-diagonalization.

Within the fixed quantum-number sector of the impurity solver, this shift is exact for normal systems: the particle number is a good quantum number, so `-μN` is a constant of each sector and only translates the excitation energies without touching the eigenstates. For superconducting (BdG) systems, however, the particle number fluctuates, and the shift amounts to a frozen-eigenstate approximation: the quasiparticle energies are translated while the condensate is kept fixed, although the true eigenstate would readjust with `μ`. In this case, the chemical potential should be put in the Hamiltonian (e.g. an `Onsite(:μ, ...)` term) and the impurity solver re-diagonalized by `update!` instead.
"""
@inline filling(qct::Algorithm{<:QCT}; kwargs...) = filling(qct.frontend; kwargs...)
function filling(qct::QCT; brillouinzone::BrillouinZone=BrillouinZone(qct.lattice, 100), μ::Real=0.0, atol::Real=1e-6, rtol::Real=1e-6, maxevals::Int=10^6)
    return real(expectation(qct, numbermatrix(qct); brillouinzone, μ, atol, rtol, maxevals))::Float64
end
# The single-particle number operator as a matrix in the Green's function representation: the basis is ordered by the quadraticization table of the perturbation, and for BdG the projector onto the particle (annihilation) sector of the Nambu space is used to avoid double counting.
function numbermatrix(qct::QCT)
    ops = operators(kind(qct.perturbation), qct.lattice, qct.perturbation.intercluster.system.hilbert, qct.perturbation.intercluster.quadraticization.table)
    return Diagonal(map(op->isannihilation(op.index.internal) ? 1.0 : 0.0, ops))
end

"""
    chemicalpotential(qct::Algorithm{<:QCT}, n::Real; kwargs...) -> Float64
    chemicalpotential(
        qct::QCT, n::Real;
        bracket::Union{Nothing, Tuple{Real, Real}}=nothing, xatol::Real=1e-6, xrtol::Real=1e-6,
        brillouinzone::BrillouinZone=BrillouinZone(qct.lattice, 100), atol::Real=1e-6, rtol::Real=1e-6, maxevals::Int=10^6
    ) -> Float64

Find the chemical potential `μ` at which the filling of a quantum cluster theory system is `n`, by a bracketed root search (Brent's method) on the monotone function `filling(qct; μ)-n`.

The returned chemical potential is *additional* to any chemical potential term already present in the Hamiltonian (see [`filling`](@ref)). Since the filling is monotone non-decreasing in `μ`, the search is globally convergent; when `n` sits on a gapped plateau, a value within the plateau is returned, which is physically correct as the chemical potential is not uniquely determined inside a gap. The frozen-eigenstate caveat of [`filling`](@ref) for BdG systems applies to the returned value as well. The bracket is found automatically by interval doubling unless explicitly provided. `xatol` and `xrtol` control the tolerance on `μ`, while the remaining keywords are passed to [`filling`](@ref).
"""
@inline chemicalpotential(qct::Algorithm{<:QCT}, n::Real; kwargs...) = chemicalpotential(qct.frontend, n; kwargs...)
function chemicalpotential(
    qct::QCT, n::Real;
    bracket::Union{Nothing, Tuple{Real, Real}}=nothing, xatol::Real=1e-6, xrtol::Real=1e-6,
    brillouinzone::BrillouinZone=BrillouinZone(qct.lattice, 100), atol::Real=1e-6, rtol::Real=1e-6, maxevals::Int=10^6
)
    nmax = tr(numbermatrix(qct))/length(qct.lattice)
    0<n<nmax || error("chemicalpotential error: target filling $n is out of the physical range (0, $nmax).")
    f(μ::Real) = filling(qct; μ=μ, brillouinzone, atol, rtol, maxevals)-n
    (lo, hi) = isnothing(bracket) ? _bracket_(f) : bracket
    lo==hi && return float(lo)
    return find_zero(f, (float(lo), float(hi)), Brent(); xatol=xatol, xrtol=xrtol)::Float64
end
# Bracket a sign change of the monotone non-decreasing function `f` by doubling an initial symmetric interval.
# A degenerate bracket `(μ, μ)` is returned when `f(μ)==0` is hit at an endpoint, which the caller handles.
function _bracket_(f::Function)
    lo, hi = -1.0, 1.0
    flo, fhi = f(lo), f(hi)
    for _ in 1:32
        flo==0 && return (lo, lo)
        fhi==0 && return (hi, hi)
        flo<0<fhi && return (lo, hi)
        if flo>0
            lo *= 2
            flo = f(lo)
        else
            hi *= 2
            fhi = f(hi)
        end
    end
    error("chemicalpotential error: failed to bracket the target filling automatically; please provide an explicit `bracket`.")
end

"""
    optimize!(vca::Algorithm{<:VCA}; kwargs...)
    optimize!(
        vca::VCA;
        verbose=false, method=LBFGS(), options=Options(x_abstol=1e-4, x_reltol=1e-4, f_abstol=2e-6, f_reltol=2e-6),
        Ω_options=(brillouinzone=BrillouinZone(vca.lattice, 100), μ=0.0, atol=1e-6, rtol=1e-6, maxevals=10^6)
    )

Optimize the variational cluster approximation to find the stationary point of the grand potential.

For `Algorithm{<:VCA}`, this delegates to the second method.
For `VCA`, the parameters are optimized using the specified method.
"""
@inline optimize!(vca::Algorithm{<:VCA}; kwargs...) = optimize!(vca.frontend; kwargs...)
function optimize!(
    vca::VCA;
    verbose=false, method=LBFGS(), options=Options(x_abstol=1e-4, x_reltol=1e-4, f_abstol=2e-6, f_reltol=2e-6),
    Ω_options=(brillouinzone=BrillouinZone(vca.lattice, 100), μ=0.0, atol=1e-6, rtol=1e-6, maxevals=10^6)
    )
    params = Parameters(vca.perturbation.weiss)
    function f(v::Vector{<:Number})
        parameters = Parameters{keys(params)}(v...)
        update!(vca; parameters...)
        verbose && println(parameters)
        return Ω(vca; Ω_options...)
    end
    op = optimize(f, collect(map(real, values(params))), method, options)
    parameters = Parameters{keys(params)}(op.minimizer...)
    update!(vca; parameters...)
    return vca, op
end

"""
    spectral(qct::Union{QCT, Algorithm{<:QCT}}, reciprocalspace::ReciprocalSpace, energies; η=0.1, orbitals=(:,), ntasks=1) -> Array{Float64, 3}

Compute the spectral function of a quantum cluster theory on a reciprocal space and one or more energies. The returned array has shape `(length(energies), length(reciprocalspace), length(orbitals))` and entries

    values[i, j, g] = -(1/π) Im Tr[P₍g₎ G(ωᵢ+iη,kⱼ)],

where `G(ω,k) = U(k) inv(G⁻¹(ω+iη)-V(k)) U(k)'` is the periodized Green's function and `P₍g₎` projects onto the `g`-th orbital group. Each orbital group is specified by `:` or a vector of generalized-orbital positions; multiple groups are supplied as a tuple.

The option `ntasks` controls frequency-slice parallelism. Each spawned task borrows one solver for its entire frequency slice, reusing its cached matrices and workspace at every frequency in that slice. Parallel evaluation requires a solver that supports task-private evaluation through [`SolverPool`](@ref), [`new_solver`](@ref) and [`current_solver`](@ref). A single energy is always evaluated serially.

[`DynamicalSpectra`](@ref) applies an optional rescaling to these values, while [`DensityOfStates`](@ref) sums them over the Brillouin zone and bins them in energy.
"""
@inline spectral(qct::Algorithm{<:QCT}, args...; kwargs...) = spectral(qct.frontend, args...; kwargs...)
function spectral(qct::QCT, reciprocalspace::ReciprocalSpace, energies::Union{Real, AbstractVector{<:Real}}; η::Real=0.1, orbitals=(:,), ntasks::Integer=1)
    η>0 || error("spectral error: η must be positive.")
    @assert ntasks>=1 "spectral error: ntasks must be positive."
    norbital = dimension(qct)
    specifications = orbitals isa Tuple ? orbitals : (orbitals,)
    groups = map(specifications) do indices
        positions = indices isa Colon ? collect(1:norbital) : collect(indices)
        (isempty(positions) || !all(p->1<=p<=norbital, positions)) && error("spectral error: set of generalized orbitals $indices is empty or out of the range 1:$norbital.")
        return positions
    end
    Vs = [qct.perturbation(k) for k in reciprocalspace]
    Us = [matrix(qct.periodization, k) for k in reciprocalspace]
    result = zeros(length(energies), length(reciprocalspace), length(groups))
    function run_slice(indices)
        buffer = Matrix{ComplexF64}(undef, size(first(Vs)))
        T = Matrix{ComplexF64}(undef, (norbital, size(first(Vs), 2)))
        for i in indices
            G⁻¹ = inv(qct.solver, energies[i]+1im*η)
            for (j, (V, U)) in enumerate(zip(Vs, Us))
                # T = U*G̃ with G̃ = inv(G⁻¹-V): only the diagonal of G = U*G̃*U' is needed, so the full matrix is never formed explicitly
                copyto!(buffer, G⁻¹)
                axpby!(-1, V, 1, buffer)
                mul!(T, U, inv!(lu!(buffer)))
                for (g, rows) in enumerate(groups)
                    s = zero(ComplexF64)
                    @inbounds for r in rows, n in axes(T, 2)
                        s += conj(U[r, n])*T[r, n]
                    end
                    result[i, j, g] = -imag(s)/π
                end
            end
        end
    end
    if ntasks == 1 || length(energies) == 1
        run_slice(1:length(energies))
    else
        @sync for indices in Iterators.partition(1:length(energies), cld(length(energies), ntasks))
            Threads.@spawn begin
                with_solver(qct.solver) do
                    run_slice(indices)
                end
            end
        end
    end
    return result
end

"""
    DynamicalSpectra{R<:ReciprocalSpace, E<:Union{Float64, Vector{Float64}}, L<:Tuple{Vararg{Union{Colon, AbstractVector{Int}}}}, F<:Function}

Dynamical spectra: the spectral function on a reciprocal space, optionally projected onto sets of generalized orbitals.
"""
struct DynamicalSpectra{R<:ReciprocalSpace, E<:Union{Float64, Vector{Float64}}, L<:Tuple{Vararg{Union{Colon, AbstractVector{Int}}}}, F<:Function}
    reciprocalspace::R
    energies::E
    η::Float64
    orbitals::L
    rescale::F
end
@inline options(::Type{<:Assignment{<:DynamicalSpectra}}) = (ntasks="number of frequency-slice tasks",)

"""
    DynamicalSpectra(reciprocalspace::ReciprocalSpace, energies::AbstractVector{<:Real}, orbitals::Union{Colon, AbstractVector{Int}}...=:; η::Real=0.1, rescale::Function=identity)
    DynamicalSpectra(reciprocalspace::ReciprocalSpace, energy::Real, orbitals::Union{Colon, AbstractVector{Int}}...=:; η::Real=0.1, rescale::Function=identity)

Construct a dynamical-spectra task. The computed values are

    values[i, j, g] = rescale(-(1/π) Im Tr[P₍g₎ G(ωᵢ+iη, kⱼ)]),

where `G(ω,k) = U(k) inv(G⁻¹(ω+iη)-V(k)) U(k)'` is the periodized Green's function and `P₍g₎` the projector onto the `g`-th set of generalized orbitals. Each `orbitals` specifies one set of generalized orbitals, i.e., the integer positions in the single-particle basis of the periodized Green's function, and `:` selects all of them.

With a single `energy` (the second constructor), the result is the spectral surface at that energy, in particular the Fermi surface of an interacting system when `energy=μ`, which can be visualized as heatmaps on a two-dimensional Brillouin/reciprocal zone.

The values are computed by [`spectral`](@ref). The run-time option `ntasks=1` controls frequency-slice parallelism and is registered for this task type. Parallel evaluation requires a solver that supports task-private evaluation through [`SolverPool`](@ref), [`new_solver`](@ref) and [`current_solver`](@ref); a single energy is evaluated serially.
"""
function DynamicalSpectra(reciprocalspace::ReciprocalSpace, energies::AbstractVector{<:Real}, orbitals::Union{Colon, AbstractVector{Int}}...=:; η::Real=0.1, rescale::Function=identity)
    η>0 || error("DynamicalSpectra error: η must be positive.")
    return DynamicalSpectra(reciprocalspace, collect(Float64, energies), convert(Float64, η), orbitals, rescale)
end
function DynamicalSpectra(reciprocalspace::ReciprocalSpace, energy::Real, orbitals::Union{Colon, AbstractVector{Int}}...=:; η::Real=0.1, rescale::Function=identity)
    η>0 || error("DynamicalSpectra error: η must be positive.")
    return DynamicalSpectra(reciprocalspace, convert(Float64, energy), convert(Float64, η), orbitals, rescale)
end

"""
    DynamicalSpectraData{R<:ReciprocalSpace, E<:Union{Float64, Vector{Float64}}} <: Data

Data of dynamical spectra computed from quantum cluster theory, including:

1) `reciprocalspace::R`: reciprocal space on which the spectra are computed.
2) `energies::E`: energy sample point(s).
3) `values::Array{Float64, 3}`: spectral function A(ω,k) = -(1/π) Im Tr[P₍g₎ G(ω+iη, k)] with shape `(length(energies), length(reciprocalspace), ngroups)` (one slice per set of generalized orbitals).
"""
struct DynamicalSpectraData{R<:ReciprocalSpace, E<:Union{Float64, Vector{Float64}}} <: Data
    reciprocalspace::R
    energies::E
    values::Array{Float64, 3}
end
function run!(qct::Algorithm{<:QCT}, ds::Assignment{<:DynamicalSpectra}; ntasks::Integer=1)
    task = ds.task
    result = spectral(qct, task.reciprocalspace, task.energies; η=task.η, orbitals=task.orbitals, ntasks=ntasks)
    map!(task.rescale, result, result)
    return DynamicalSpectraData(task.reciprocalspace, task.energies, result)
end

"""
    InteractingDensityOfStates{B<:BrillouinZone, E<:AbstractVector{<:AbstractFloat}, L<:Tuple{Vararg{Union{Colon, AbstractVector{Int}}}}} <: DensityOfStates

Density-of-states task for quantum cluster theories, using an explicit energy grid and Lorentzian broadening. The shared `DensityOfStatesData` representation is used for the computed result.
"""
struct InteractingDensityOfStates{B<:BrillouinZone, E<:AbstractVector{<:AbstractFloat}, L<:Tuple{Vararg{Union{Colon, AbstractVector{Int}}}}} <: DensityOfStates
    brillouinzone::B
    energies::E
    η::Float64
    orbitals::L
end
@inline options(::Type{<:Assignment{<:InteractingDensityOfStates}}) = (ntasks="number of frequency-slice tasks",)

"""
    DensityOfStates(brillouinzone::BrillouinZone, energies::AbstractVector{<:AbstractFloat}, orbitals::Union{Colon, AbstractVector{Int}}...; η::Real=0.1)

Construct an [`InteractingDensityOfStates`](@ref) with an explicit, strictly increasing and uniform energy grid and Lorentzian broadening `η`. This positional method is distinct from the `TightBindingApproximation` constructor, whose second positional argument selects bands as `:` or `AbstractVector{Int}`.

Each `orbitals` specifies one set of generalized orbitals, i.e., the integer positions in the single-particle basis of the periodized Green's function, and `:` selects all of them. One column of the resulting `values` is computed per set; with no `orbitals` given, a single all-orbital set is assumed. The result uses the shared `DensityOfStatesData` representation.

The spectral values are computed by [`spectral`](@ref), then summed over the Brillouin zone and multiplied by `dE/Nₖ`, so each column sums approximately to the number of selected generalized orbitals up to Lorentzian tails outside the energy window.

The run-time option `ntasks=1` controls frequency-slice parallelism and is registered for this task type. Parallel evaluation requires a solver that supports task-private evaluation through [`SolverPool`](@ref), [`new_solver`](@ref) and [`current_solver`](@ref).
"""
function DensityOfStates(brillouinzone::BrillouinZone, energies::AbstractVector{<:AbstractFloat}, orbitals::Union{Colon, AbstractVector{Int}}...=:; η::Real=0.1)
    length(energies)>=2 || error("DensityOfStates error: at least two energy sample points are required.")
    issorted(energies) && first(energies)<last(energies) || error("DensityOfStates error: energies must be strictly increasing.")
    if !(energies isa AbstractRange)
        Δ = diff(energies)
        all(δ->isapprox(δ, first(Δ); rtol=1e-6), Δ) || error("DensityOfStates error: only uniform energy grids are supported.")
    end
    η>0 || error("DensityOfStates error: η must be positive.")
    return InteractingDensityOfStates(brillouinzone, collect(Float64, energies), convert(Float64, η), orbitals)
end
function run!(qct::Algorithm{<:QCT}, dos::Assignment{<:InteractingDensityOfStates}; ntasks::Integer=1, options...)
    task = dos.task
    values = spectral(qct, task.brillouinzone, task.energies; η=task.η, orbitals=task.orbitals, ntasks=ntasks)
    dE = (last(task.energies)-first(task.energies))/(length(task.energies)-1)
    result = dropdims(sum(values; dims=2); dims=2).*(dE/length(task.brillouinzone))
    return DensityOfStatesData(task.energies, result)
end
