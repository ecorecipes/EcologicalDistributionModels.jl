@testset "EnvironmentalGrid, OccurrenceDataset, and FeatureSpec" begin
    xs = collect(0.5:1.0:9.5)
    ys = collect(0.5:1.0:7.5)
    ny, nx = length(ys), length(xs)
    temp = [15.0 - 0.5 * ys[i] + 0.2 * xs[j] for i in 1:ny, j in 1:nx]
    rain = [800.0 + 25.0 * xs[j] - 10.0 * ys[i] for i in 1:ny, j in 1:nx]
    mask = trues(ny, nx)
    mask[1, 1] = false
    mask[ny, nx] = false

    g = EnvironmentalGrid(xs, ys, (; temp, rain); mask, crs="EPSG:4326")
    @test g isa EcologicalInterfaces.AbstractSpatialDomain
    @test EcologicalInterfaces.spatial_crs(g) == "EPSG:4326"
    ext = EcologicalInterfaces.spatial_extent(g)
    @test ext.xmin ≈ 0.0 && ext.xmax ≈ 10.0 && ext.ymin ≈ 0.0 && ext.ymax ≈ 8.0
    res = EcologicalInterfaces.spatial_resolution(g)
    @test res.dx ≈ 1.0 && res.dy ≈ 1.0
    @test EcologicalInterfaces.spatial_orientation(g) === :south_up
    pred_ori = SpatialPrediction(g,
                                 [mask[i, j] ? temp[i, j] : NaN for i in 1:ny, j in 1:nx])
    @test EcologicalInterfaces.spatial_orientation(pred_ori) === :south_up
    @test g == EnvironmentalGrid(xs, ys, (; temp, rain); mask, crs="EPSG:4326")
    @test hash(g) == hash(EnvironmentalGrid(xs, ys, (; temp, rain); mask, crs="EPSG:4326"))

    # Exact bilinear & nearest extraction on linear fields
    pts = [2.5 3.5; 4.25 5.75; 0.2 0.2]
    cov_near = extract_covariates(g, pts[1:2, :]; method=:nearest)
    cov_bil = extract_covariates(g, pts[1:2, :]; method=:bilinear)
    @test cov_near[1, 1] ≈ temp[4, 3]
    @test cov_near[1, 2] ≈ rain[4, 3]
    # Bilinear interpolation is exact on affine functions inside cell-centre hull
    @test cov_bil[2, 1] ≈ 15.0 - 0.5 * 5.75 + 0.2 * 4.25 atol=1e-12
    @test cov_bil[2, 2] ≈ 800.0 + 25.0 * 4.25 - 10.0 * 5.75 atol=1e-12
    # Masked cell nearest gives NaN
    @test isnan(extract_covariates(g, [0.5 0.5]; method=:nearest)[1, 1])
    # Out-of-bounds handling
    @test_throws SpatialDomainError extract_covariates(g, [-1.0 2.0])
    @test isnan(extract_covariates(g, [-1.0 2.0]; oob=:nan)[1, 1])

    # Background quadrature exact cell areas
    quad = background_quadrature(g)
    @test length(quad.weights) == ny * nx - 2
    @test all(≈(1.0), quad.weights)
    @test sum(quad.weights) ≈ Float64(ny * nx - 2)

    # Tables.jl interface
    tbl = grid_to_table(g)
    @test Tables.istable(typeof(g))
    @test length(tbl.x) == ny * nx - 2
    @test sum(tbl.area) ≈ Float64(ny * nx - 2)

    # Restrict & coarsen
    sub = restrict_grid(g, (2.0, 6.0), (2.0, 5.0))
    @test length(sub.xs) == 4 && length(sub.ys) == 3
    @test EcologicalInterfaces.spatial_orientation(sub) === :south_up
    @test_throws SpatialDomainError restrict_grid(g, (20.0, 30.0), (0.0, 5.0))

    coarse = coarsen_grid(g, 2)
    @test size(coarse.mask) == (4, 5)
    @test coarse.xs ≈ [1.0, 3.0, 5.0, 7.0, 9.0]
    @test coarse.ys ≈ [1.0, 3.0, 5.0, 7.0]
    @test EcologicalInterfaces.spatial_orientation(coarse) === :south_up
    @test coarsen_grid(g, 1) == g
    @test_throws SpatialDomainError coarsen_grid(g, 0)

    # OccurrenceDataset all 4 kinds & spatial_thin
    rng = Xoshiro(11)
    coords = hcat(rand(rng, 25) .* 9.0 .+ 0.5, rand(rng, 25) .* 7.0 .+ 0.5)
    X_pts = extract_covariates(g, coords; method=:bilinear)
    # Replace any NaN from corner mask
    valid_rows = [all(isfinite, view(X_pts, i, :)) for i in 1:25]
    coords_v = coords[valid_rows, :]
    X_v = X_pts[valid_rows, :]
    nv = size(X_v, 1)

    ds_po = OccurrenceDataset(:presence_only, coords_v, X_v; covariate_names=[:temp, :rain])
    ds_pa = OccurrenceDataset(:presence_absence, coords_v, X_v;
                              response=Float64.(rand(rng, Bool, nv)),
                              covariate_names=[:temp, :rain])
    ds_ab = OccurrenceDataset(:abundance, coords_v, X_v;
                              response=Float64.(rand(rng, 0:5, nv)),
                              covariate_names=[:temp, :rain])
    ds_cm = OccurrenceDataset(:community, coords_v, X_v;
                              response=Float64.(rand(rng, 0:3, nv, 4)),
                              covariate_names=[:temp, :rain],
                              species_names=[:sp1, :sp2, :sp3, :sp4])
    @test ds_po.kind === :presence_only
    @test ds_pa.kind === :presence_absence
    @test ds_ab.kind === :abundance
    @test ds_cm.kind === :community
    @test_throws ArgumentError OccurrenceDataset(:presence_only, coords_v, X_v;
                                                 response=ones(nv))

    kept = spatial_thin(coords_v, 1.5; rng=Xoshiro(7))
    @test !isempty(kept)
    for a in 1:(length(kept) - 1), b in (a + 1):length(kept)
        d = hypot(coords_v[kept[a], 1] - coords_v[kept[b], 1],
                  coords_v[kept[a], 2] - coords_v[kept[b], 2])
        @test d >= 1.5 - 1e-12
    end

    # FeatureSpec: linear, quadratic, product, hinge with frozen training stats
    X_tr = hcat(collect(range(-2.0, 2.0; length=50)), collect(range(10.0, 30.0; length=50)))
    spec = build_feature_spec(X_tr; covariate_names=[:t, :p],
                              classes=[:linear, :quadratic, :product, :hinge],
                              n_hinges=3, standardize=true)
    Φ_tr = transform_features(spec, X_tr)
    @test size(Φ_tr, 2) == 2 + 2 + 1 + 6
    @test length(feature_names(spec)) == size(Φ_tr, 2)
    # Training columns standardised to mean 0, population SD 1
    @test maximum(abs.(vec(mean(Φ_tr; dims=1)))) < 1e-12
    @test maximum(abs.(vec(std(Φ_tr; dims=1, corrected=false)) .- 1.0)) < 1e-12
    # Out-of-sample future warming (+2.0 in t) shifts standardised linear feature by +2 / std(t)
    X_fut = copy(X_tr)
    X_fut[:, 1] .+= 2.0
    Φ_fut = transform_features(spec, X_fut)
    @test Φ_fut[:, 1] .- Φ_tr[:, 1] ≈ fill(2.0 / spec.scales[1], 50) atol=1e-12
    @test_throws ExtrapolationError transform_features(spec, X_tr[:, 1:1])

    # Plain-text show contains no emojis and runs cleanly
    s_grid = sprint(show, MIME("text/plain"), g)
    @test occursin("EnvironmentalGrid", s_grid)
end
