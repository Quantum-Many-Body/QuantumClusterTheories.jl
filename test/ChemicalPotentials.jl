using ExactDiagonalization
using QuantumClusterTheories
using QuantumLattices
using TightBindingApproximation

import QuantumClusterTheories: _bracketed_root_, _find_valley_, _grid_filling_, _smooth_, _trapezoid_

const unitcell = Lattice([0.0, 0.0]; vectors=[[1.0, 0.0], [0.0, 1.0]])
const lattice = Lattice(unitcell, (2, 2), ('P', 'P'))
const hilbert = Hilbert(site=>Fock{:f}(1, 2) for site in eachindex(lattice))
const quantumnumber = ℕ(length(lattice)) ⊠ 𝕊ᶻ(0)
const bz = BrillouinZone(unitcell, 20)
const thermal_bz = BrillouinZone(unitcell, 8)

const cpt₀ = Algorithm(:FreeSquare, CPT(unitcell, lattice, hilbert, Hopping(:t, -1.0, 1), quantumnumber, BandLanczosMethod()))
const cpt₁ = Algorithm(:Hubbard4, CPT(unitcell, lattice, hilbert, (Hopping(:t, -1.0, 1), Hubbard(:U, 4.0)), quantumnumber, BandLanczosMethod()))
const cptᵦ = Algorithm(:Hubbard4Thermal, CPT(unitcell, lattice, hilbert, (Hopping(:t, -1.0, 1), Hubbard(:U, 4.0)), quantumnumber, ThermalSeedBandLanczosMethod(β=2.0, cutoff=1e-3, nrandom=6, maxdim₁=100, maxdim₂=100, seed=UInt64(1234))))
const cpt_exact = Algorithm(:Hubbard4ThermalExact, CPT(unitcell, lattice, hilbert, (Hopping(:t, -1.0, 1), Hubbard(:U, 4.0)), quantumnumber, ThermalExactMethod(β=2.0)))

const bdg_terms = (
    Hopping(:t, -1.0, 1),
    Onsite(:μ, 0.0),
    Pairing(:Δ, 0.2, 1, 𝕔𝕔(:, :, real(1im*σʸ)); amplitude=bond::Bond -> real(exp(2im*azimuth(rcoordinate(bond))))),
)
const cpt_bdg = Algorithm(:FreeBdGChemicalPotential, CPT(unitcell, lattice, hilbert, bdg_terms, 𝕊ᶻ(0), BandLanczosMethod()))
const bdg_bz = BrillouinZone(unitcell, 8)

const multicell = Lattice([0.0, 0.0], [0.0, √3/3]; vectors=[[1.0, 0.0], [0.5, √3/2]])
const multicell_hilbert = Hilbert(Fock{:f}(1, 2), length(multicell))
const multicell_terms = (
    Hopping(:t, Complex(-1.0), 1),
    Hopping(:t′, Complex(-0.2), 2; amplitude=bond::Bond->1im*cos(3*azimuth(rcoordinate(bond)))*(-1)^(bond[1].site%2)),
    Onsite(:μ, 0.0),
)
const cpt_multicell = Algorithm(:TwoSiteUnitCellChemicalPotential, CPT(multicell, multicell, multicell_hilbert, multicell_terms, ℕ(length(multicell)) ⊠ 𝕊ᶻ(0), BandLanczosMethod()))
const multicell_bz = BrillouinZone(multicell, 8)

mutable struct CountingSolver{S<:ImpuritySolver} <: ImpuritySolver
    solver::S
    evaluations::Int
    energies::Vector{Float64}
end
CountingSolver(solver::S, evaluations::Int) where {S<:ImpuritySolver} = CountingSolver{S}(solver, evaluations, Float64[])
@inline Base.inv(solver::CountingSolver, ω::Number) = (solver.evaluations += 1; push!(solver.energies, real(ω)); inv(solver.solver, ω))

@testset "β protocol" begin
    @test QuantumClusterTheories.β(cpt₀.frontend.solver) == Inf
    @test QuantumClusterTheories.β(cptᵦ.frontend.solver) == 2.0
    @test QuantumClusterTheories.β(cpt_exact.frontend.solver) == 2.0
    @test QuantumClusterTheories.β(cpt₀.frontend) == Inf
    @test QuantumClusterTheories.β(cpt₀) == Inf
    @test QuantumClusterTheories.β(cptᵦ.frontend) == 2.0
    @test QuantumClusterTheories.β(cptᵦ) == 2.0
    @test QuantumClusterTheories.β(BandLanczosMethod()) == Inf
    @test QuantumClusterTheories.β(ExactMethod()) == Inf
    @test QuantumClusterTheories.β(ThermalExactMethod(β=2.0)) == 2.0
    @test QuantumClusterTheories.β(ThermalSeedBandLanczosMethod(β=2.0)) == 2.0
    @test !isdefined(ExactDiagonalization, :β)
end

@testset "ChemicalPotentialInfo field names" begin
    info = FillingRootMethod().info
    for field in (:μ₀, :filling₀, :μ, :η)
        @test hasproperty(info, field)
    end
    for field in (:mu0, :filling0, :mu, :eta)
        @test !hasproperty(info, field)
    end
end

@testset "ImaginaryAxisMethod" begin
    method = ImaginaryAxisMethod(atol=1e-5, rtol=2e-5, maxevals=100)
    @test method.atol == 1e-5
    @test method.rtol == 2e-5
    @test method.maxevals == 100
    @test filling(cpt₀, 0.3, method; brillouinzone=bz) ≈ 1.155 atol=1e-3
    @test_throws ArgumentError filling(cptᵦ, 0.0, ImaginaryAxisMethod())
    @test_throws MethodError filling(cpt₀; method=ImaginaryAxisMethod())
end

@testset "DensityOfStatesMethod" begin
    @test DensityOfStatesMethod().window_init === nothing
    @test QuantumClusterTheories._default_brillouinzone(cpt₀.frontend, ImaginaryAxisMethod()).reciprocals == reciprocals(cpt₀.frontend.lattice)
    @test QuantumClusterTheories._default_brillouinzone(cpt₀.frontend, DensityOfStatesMethod()).reciprocals == reciprocals(cpt₀.frontend.unitcell)
    root = FillingRootMethod(filling=DensityOfStatesMethod())
    @test QuantumClusterTheories._default_brillouinzone(cpt₀.frontend, root).reciprocals == reciprocals(cpt₀.frontend.unitcell)
    @test filling(cpt₀, 0.3; brillouinzone=bz) == filling(cpt₀, 0.3, DensityOfStatesMethod(); brillouinzone=bz)

    automatic = DensityOfStatesMethod(; η=0.02, de=0.01, sum_rule_tol=0.005)
    operators = expand(OperatorGenerator(bonds(unitcell, 1), Hilbert(Fock{:f}(1, 2), length(unitcell)), Hopping(:t, -1.0, 1)))
    cpt_operator = Algorithm(:OperatorBasedWindow, CPT(unitcell, operators, lattice, hilbert, (), quantumnumber))
    @test filling(cpt_operator, 0.3, automatic; brillouinzone=bz) ≈ filling(cpt_operator, 0.3, ImaginaryAxisMethod(); brillouinzone=bz) atol=2e-2

    frontend = cpt_operator.frontend
    counting = CountingSolver(frontend.solver, 0)
    qct = QCT(frontend.unitcell, TBA(frontend), frontend.lattice, counting, frontend.perturbation, frontend.periodization)
    energies, dos = QuantumClusterTheories._dos_on_window_(qct, bz, automatic)
    @test length(energies) == counting.evaluations
    @test length(unique(energies)) == length(energies)
    @test all(diff(energies) .> 0)

    flat = Algorithm(:FlatWindow, CPT(unitcell, lattice, hilbert, Onsite(:μ, 0.0), quantumnumber, BandLanczosMethod()))
    lo, hi = QuantumClusterTheories._initial_dos_window_(flat.frontend, bz, automatic)
    @test isfinite(lo) && isfinite(hi) && lo < hi

    method = DensityOfStatesMethod(; η=0.02, de=0.01, window_init=(-5.0, 5.0))
    @test filling(cpt₀, 0.3, method; brillouinzone=bz) ≈ filling(cpt₀, 0.3, ImaginaryAxisMethod(); brillouinzone=bz) atol=2e-2
    fine = DensityOfStatesMethod(; η=0.02, de=0.002, window_init=(-5.0, 5.0))
    @test filling(cpt₀, 0.3, method; brillouinzone=bz) ≈ filling(cpt₀, 0.3, fine; brillouinzone=bz) atol=5e-3

    methodᵦ = DensityOfStatesMethod(; η=0.1, de=0.05, window_init=(-15.0, 15.0), window_max_tries=5)
    fillings = [filling(cptᵦ, μ, methodᵦ; brillouinzone=bz) for μ in (-2.0, -1.0, 0.0, 1.0, 2.0)]
    @test issorted(fillings)
    @test all(0 .< fillings .< 2)
    @test_throws ErrorException DensityOfStatesMethod(; η=0.0)

    exact_method = DensityOfStatesMethod(; η=0.1, de=0.1, window_init=(-15.0, 15.0), window_max_tries=5)
    @test filling(cpt_exact, 0.0, exact_method; brillouinzone=thermal_bz) ≈ filling(cptᵦ, 0.0, methodᵦ; brillouinzone=thermal_bz) atol=0.15

    projected = DensityOfStatesMethod(; η=0.05, de=0.02, window_init=(-6.0, 6.0))
    @test filling(cpt_bdg, 0.0, projected; brillouinzone=bdg_bz) ≈ filling(cpt_bdg, 0.0, ImaginaryAxisMethod(maxevals=100); brillouinzone=bdg_bz) atol=3e-2
    normalized = DensityOfStatesMethod(; η=0.05, de=0.02, window_init=(-4.0, 4.0))
    @test filling(cpt_multicell, 0.0, normalized; brillouinzone=multicell_bz) ≈ filling(cpt_multicell, 0.0, ImaginaryAxisMethod(maxevals=200); brillouinzone=multicell_bz) atol=3e-2
end

@testset "FillingRootMethod" begin
    @test !isdefined(QuantumClusterTheories, :_bracket_)
    @test isdefined(QuantumClusterTheories, :Brent)
    @test !isdefined(QuantumClusterTheories, :_bisect_bracket_)
    method = FillingRootMethod()
    @test method.filling isa DensityOfStatesMethod
    μ = chemicalpotential(cpt₀, 0.7, method; brillouinzone=bz)
    @test μ ≈ -0.72654 atol=2e-2
    @test method.info.status == :pinned
    @test method.info.μ == μ
    @test chemicalpotential(cpt₀, 0.7; brillouinzone=bz) ≈ μ atol=2e-2
    μ₂ = chemicalpotential(cpt₀, 0.7, FillingRootMethod(filling=ImaginaryAxisMethod(), bracket=(-2.0, 2.0)); brillouinzone=bz)
    @test μ₂ ≈ μ atol=2e-2
    @test_throws MethodError chemicalpotential(cpt₀, 0.7; bracket=(-2.0, 2.0))

    degenerate = FillingRootMethod(filling=ImaginaryAxisMethod(), bracket=(0.3, 0.3))
    μdegenerate = chemicalpotential(cpt₀, 0.7, degenerate; brillouinzone=bz)
    actual = filling(cpt₀, μdegenerate, ImaginaryAxisMethod(); brillouinzone=bz)
    @test degenerate.info.filling ≈ actual
    @test degenerate.info.dev ≈ actual-0.7

    frontend = cpt₀.frontend
    counting = CountingSolver(frontend.solver, 0)
    qct = QCT(frontend.unitcell, TBA(frontend), frontend.lattice, counting, frontend.perturbation, frontend.periodization)
    dos = DensityOfStatesMethod(; η=0.02, de=0.05, window_init=(-5.0, 5.0))
    @test_logs (:warn, r"dE/η") chemicalpotential(qct, 0.7, FillingRootMethod(filling=dos); brillouinzone=bz)
    @test counting.evaluations == 201

    @test_throws ArgumentError chemicalpotential(cptᵦ, 1.0, FillingRootMethod(filling=ImaginaryAxisMethod()))
    methodᵦ = FillingRootMethod(; filling=DensityOfStatesMethod(; η=0.1, de=0.05, window_init=(-15.0, 15.0), window_max_tries=5))
    μᵦ = chemicalpotential(cptᵦ, 1.0, methodᵦ; brillouinzone=bz)
    @test isfinite(μᵦ)
    @test methodᵦ.info.status == :pinned
end

@testset "ValleyCenteredMethod: synthetic DOS" begin
    energies = collect(-10.0:0.05:10.0)
    values = ones(length(energies))
    @test _find_valley_(energies, values, 0.0; search_width=2.0, contrast_tol=1.0).found == false

    gapped = exp.(-(energies .+ 2.0).^2) .+ exp.(-(energies .- 2.0).^2) .+ 1e-8
    valley = _find_valley_(energies, gapped, 0.0; search_width=2.0, contrast_tol=1.0)
    @test valley.found == true
    @test abs((valley.Ev+valley.Ec)/2) < 0.2
    @test valley.Ev < 0.0 < valley.Ec

    negative = exp.(-(energies .+ 2.0).^2) .+ exp.(-(energies .- 2.0).^2) .- 0.3
    valley = _find_valley_(energies, negative, 0.0; search_width=2.0, contrast_tol=1.0)
    @test valley.found == false
    @test isfinite(valley.contrast) || isnan(valley.contrast) || valley.contrast == -Inf

    weighted = gapped .+ 0.1
    n₁ = _grid_filling_(energies, weighted, 0.0, Inf)
    n₂ = _grid_filling_(energies, weighted, 0.0, 10.0)
    @test n₁ > 0.0
    @test n₁ ≈ n₂ atol=1e-12
    @test issorted([_grid_filling_(energies, weighted, μ, Inf) for μ in (-3.0, 0.0, 3.0)])
    root, residual = _bracketed_root_(μ->_grid_filling_(energies, weighted, μ, Inf)-1.0, 0.0, 1.0)
    @test abs(residual) < 1e-3
    @test _grid_filling_(energies, weighted, root, Inf) ≈ 1.0 atol=1e-3

    grid = [0.0, 1.0, 2.0]
    dos = ones(3)
    weights = dos .* QuantumClusterTheories.fermi.(2.0, grid .- 0.25)
    @test _grid_filling_(grid, dos, 0.25, 2.0) ≈ _trapezoid_(grid, weights) atol=1e-14

    target = _grid_filling_(energies, gapped, 0.0, Inf)
    method = ValleyCenteredMethod(dos=DensityOfStatesMethod(η=0.001))
    QuantumClusterTheories._valley_centered_(energies, gapped, target, Inf, method)
    @test method.info.status == :valley

    method = ValleyCenteredMethod(dos=DensityOfStatesMethod(η=2.0))
    QuantumClusterTheories._valley_centered_(energies, gapped, target, Inf, method)
    @test method.info.status == :unreliable

    target = _grid_filling_(energies, gapped, -1.0, Inf)
    method = ValleyCenteredMethod(dos=DensityOfStatesMethod(η=0.001))
    QuantumClusterTheories._valley_centered_(energies, gapped, target, Inf, method)
    @test method.info.status == :ambiguous_fill

    method = ValleyCenteredMethod(dos=DensityOfStatesMethod(η=0.001))
    target = _grid_filling_(energies, values, 0.0, Inf)
    QuantumClusterTheories._valley_centered_(energies, values, target, Inf, method)
    @test method.info.status == :pinned
end

@testset "ValleyCenteredMethod: end to end" begin
    method₀ = ValleyCenteredMethod()
    @test method₀.info.status == :empty
    method = ValleyCenteredMethod(; dos=DensityOfStatesMethod(; η=0.1, de=0.02, window_init=(-15.0, 15.0), window_max_tries=5))
    μ = chemicalpotential(cpt₁, 1.0, method; brillouinzone=bz)
    @test isfinite(μ)
    @test method.info.status in (:valley, :ambiguous_fill, :unreliable)
    @test method.info.valley_left < method.info.valley_right
    @test method.info.μ == μ
    @test abs(method.info.dev) <= 0.1
    @test filling(cpt₁, μ, ImaginaryAxisMethod(); brillouinzone=bz) ≈ 1.0 atol=5e-2

    methods = [ValleyCenteredMethod(; dos=DensityOfStatesMethod(; η=0.1, de=0.05, window_init=(-15.0, 15.0), window_max_tries=5)) for _ in 1:2]
    μs = fetch.([Threads.@spawn(with_solver(cptᵦ.frontend.solver) do
        chemicalpotential(cptᵦ, 1.0, m; brillouinzone=bz)
    end) for m in methods])
    @test μs[1] ≈ μs[2] atol=1e-6
    @test methods[1].info.μ == μs[1]
    @test methods[2].info.μ == μs[2]
    @test methods[1].info.status in (:valley, :ambiguous_fill, :unreliable, :pinned)
end

@testset "ChemicalPotentials: review regressions" begin
    @testset "DOS resolution warning" begin
        coarse = DensityOfStatesMethod(; η=0.1, de=0.2, window_init=(-5.0, 5.0), sum_rule_tol=1.0)
        result = @test_logs (:warn, r"dE/η") filling(cpt₀, 0.3, coarse; brillouinzone=bz)
        @test isfinite(result)

        boundary = DensityOfStatesMethod(; η=0.1, de=0.1, window_init=(-5.0, 5.0), sum_rule_tol=1.0)
        @test_nowarn filling(cpt₀, 0.3, boundary; brillouinzone=bz)

        rounded = DensityOfStatesMethod(; η=0.1, de=0.11, window_init=(0.0, 1.0), sum_rule_tol=1.0)
        @test_nowarn filling(cpt₀, 0.3, rounded; brillouinzone=bz)
    end

    @testset "DOS maximum representable filling" begin
        limited = DensityOfStatesMethod(; η=0.1, de=0.02, window_init=(-0.1, 0.1), window_max_tries=1, sum_rule_tol=1.0)
        methods = (FillingRootMethod(filling=limited), ValleyCenteredMethod(dos=limited))
        for method in methods
            exception = try
                chemicalpotential(cpt₀, 1.99, method; brillouinzone=bz)
                nothing
            catch err
                err
            end
            @test exception isa ErrorException
            @test occursin("maximum representable filling", sprint(showerror, exception))
        end
    end

    @testset "Valley window boundaries" begin
        boundary_energies = collect(0.0:0.1:10.0)
        boundary_dos = (boundary_energies .- 2.0).^2 .+ 0.01
        valley = _find_valley_(boundary_energies, boundary_dos, 2.0; search_width=0.5, contrast_tol=1.0)
        @test !valley.found
        @test isnan(valley.Ev) && isnan(valley.Ec)

        target = _grid_filling_(boundary_energies, boundary_dos, 2.0, Inf)
        method = ValleyCenteredMethod(dos=DensityOfStatesMethod(η=0.1), search_width=0.5)
        μ = QuantumClusterTheories._valley_centered_(boundary_energies, boundary_dos, target, Inf, method)
        @test μ ≈ 2.0 atol=1e-6
        @test method.info.status == :pinned
        @test method.info.μ == method.info.μ₀
        @test isnan(method.info.valley_left) && isnan(method.info.valley_right)
    end

    @testset "Public API diagnostics and numeric parameters" begin
        exception = try
            filling(cptᵦ, 0.0, ImaginaryAxisMethod())
            nothing
        catch err
            err
        end
        @test exception isa ArgumentError
        @test occursin("filling(qct, μ, DensityOfStatesMethod())", sprint(showerror, exception))

        bigmethod = FillingRootMethod(filling=ImaginaryAxisMethod(), bracket=(BigFloat(-2), BigFloat(2)))
        μbig = try
            chemicalpotential(cpt₀, BigFloat("0.7"), bigmethod; brillouinzone=bz, xatol=BigFloat("1e-8"), xrtol=BigFloat("1e-8"))
        catch err
            err
        end
        @test μbig isa Float64
        if μbig isa Float64
            @test μbig ≈ -0.72654 atol=2e-2
        end

        constructors = (
            ()->ImaginaryAxisMethod(atol=Inf),
            ()->ImaginaryAxisMethod(rtol=Inf),
            ()->DensityOfStatesMethod(η=Inf),
            ()->DensityOfStatesMethod(de=Inf),
            ()->DensityOfStatesMethod(window_extend=Inf),
            ()->DensityOfStatesMethod(sum_rule_tol=Inf),
            ()->DensityOfStatesMethod(window_init=(-Inf, 1.0)),
            ()->DensityOfStatesMethod(window_init=(NaN, 1.0)),
            ()->ValleyCenteredMethod(fill_tol=Inf),
            ()->ValleyCenteredMethod(search_width=Inf),
            ()->ValleyCenteredMethod(contrast_tol=Inf),
            ()->ValleyCenteredMethod(unreliable_ratio=Inf),
            ()->FillingRootMethod(bracket=(NaN, 1.0)),
            ()->FillingRootMethod(bracket=(-Inf, 1.0)),
        )
        for constructor in constructors
            @test_throws ErrorException constructor()
        end
        for (name, value) in ((:xatol, Inf), (:xrtol, Inf))
            exception = try
                if name === :xatol
                    QuantumClusterTheories._bracketed_root_(μ->μ-0.2, 0.0, 1.0; xatol=value)
                else
                    QuantumClusterTheories._bracketed_root_(μ->μ-0.2, 0.0, 1.0; xrtol=value)
                end
                nothing
            catch err
                err
            end
            @test exception isa ErrorException
        end
    end
end

@testset "ChemicalPotentials: additional coverage" begin
    @testset "Non-divisible multi-round window extension" begin
        frontend = cpt₀.frontend
        recording = CountingSolver(frontend.solver, 0)
        qct = QCT(frontend.unitcell, TBA(frontend), frontend.lattice, recording, frontend.perturbation, frontend.periodization)
        method = DensityOfStatesMethod(; η=0.02, de=0.3, window_init=(-1.0, 1.0), window_extend=0.24, window_max_tries=4, sum_rule_tol=1e-14)
        result = @test_logs (:warn, r"dE/η") try
            QuantumClusterTheories._dos_on_window_(qct, bz, method)
        catch err
            err
        end
        @test result isa ErrorException
        @test recording.evaluations == 34
        ordered = sort(recording.energies)
        @test length(unique(ordered)) == 34
        @test first(ordered) ≈ -33/7
        @test last(ordered) ≈ 33/7
        @test all(isapprox.(diff(ordered), 2/7))
    end

    @testset "Independent finite-temperature reference" begin
        grid = collect(0.0:0.001:2.0)
        dos = ones(length(grid))
        βₛ, μ = 2.0, 0.25
        primitive(E) = -log1p(exp(-βₛ*(E-μ)))/βₛ
        reference = primitive(2.0)-primitive(0.0)
        @test _grid_filling_(grid, dos, μ, βₛ) ≈ reference atol=1e-6
    end

    @testset "Internal plateau peaks" begin
        smoothed = [0.1, 0.5, 1.0, 1.0, 0.4, 0.01, 0.4, 1.0, 1.0, 0.5, 0.1]
        @test QuantumClusterTheories._nearest_local_max_(smoothed, 6, -1) == 3
        @test QuantumClusterTheories._nearest_local_max_(smoothed, 6, +1) == 9
        @test QuantumClusterTheories._nearest_local_max_(smoothed, 1, -1) === nothing
        @test QuantumClusterTheories._nearest_local_max_(smoothed, length(smoothed), +1) === nothing
    end

    @testset "BdG automatic window and root" begin
        automatic = DensityOfStatesMethod(; η=0.05, de=0.02)
        lo, hi = QuantumClusterTheories._initial_dos_window_(cpt_bdg.frontend, bdg_bz, automatic)
        @test isfinite(lo) && isfinite(hi) && lo < hi

        explicit = DensityOfStatesMethod(; η=0.05, de=0.02, window_init=(-6.0, 6.0))
        @test filling(cpt_bdg, 0.2, automatic; brillouinzone=bdg_bz) ≈ filling(cpt_bdg, 0.2, explicit; brillouinzone=bdg_bz) atol=1e-2

        method = FillingRootMethod(filling=automatic)
        μ = chemicalpotential(cpt_bdg, 1.0, method; brillouinzone=bdg_bz)
        @test isfinite(μ)
        @test abs(method.info.dev) < 1e-8
        @test filling(cpt_bdg, μ, explicit; brillouinzone=bdg_bz) ≈ 1.0 atol=1e-2
    end
end
