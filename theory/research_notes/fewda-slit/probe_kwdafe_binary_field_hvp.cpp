// Compare analytic fourth partials and the difference fallback behind one Functional.
#include "finite_rank_kernel.hpp"
#include "fmsa_bulk_model.hpp"
#include "cdft/external.hpp"
#include "cdft/functional.hpp"
#include "cdft/grid.hpp"
#include "cdft/solver.hpp"
#include "cdft/spectrum_tables3d.hpp"
#include "cdft/tail_convolution.hpp"
#include "cdft/tail_convolution3d.hpp"
#include "cdft/weights.hpp"
#include "cdft/weights3d.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using Density = std::array<double, 2>;

#include "piece_difference.inc"

class ToggleFourth final : public cdft::FmsaBulkModel {
public:
    struct FaceTrace {
        int axis;
        Density query;
        double value;
    };

    using cdft::FmsaBulkModel::FmsaBulkModel;
    bool analytic = true;
    bool capture = false;
    mutable std::vector<Density> queries;
    std::vector<FaceTrace> traces;
    mutable int trace_hits = 0;

    bool beta_f_tail_fourth_piece(const double* s, double* out) const override {
        if (capture) queries.push_back({s[0],s[1]});
        if (!analytic || !FmsaBulkModel::beta_f_tail_fourth_piece(s, out)) return false;
        for (const auto& trace : traces)
            if (std::abs(s[0]-trace.query[0]) < 1e-14 && std::abs(s[1]-trace.query[1]) < 1e-14) {
                out[15*trace.axis] = trace.value;
                ++trace_hits;
            }
        return true;
    }
};

class PlanarField final : public cdft::ExternalPotential {
public:
    PlanarField(const cdft::Grid1DPlanar& grid, cdft::Field potential)
        : grid_(grid), potential_(std::move(potential)) {}

    double beta_v(int species, cdft::Vec3 r) const override {
        const int cell = static_cast<int>(std::floor(r.z/grid_.dz()));
        assert(0 <= cell && cell < grid_.n());
        return potential_[grid_.index(cell,species)];
    }

private:
    const cdft::Grid1DPlanar& grid_;
    cdft::Field potential_;
};

class SpatialField final : public cdft::ExternalPotential {
public:
    SpatialField(const cdft::Grid3D& grid, const cdft::Field& potential)
        : grid_(grid), potential_(potential) {}

    double beta_v(int species, cdft::Vec3 point) const override {
        const int ix = static_cast<int>(point.x/grid_.dx());
        const int iy = static_cast<int>(point.y/grid_.dy());
        const int iz = static_cast<int>(point.z/grid_.dz());
        return potential_[grid_.index(grid_.cell(ix,iy,iz),species)];
    }

private:
    const cdft::Grid3D& grid_;
    const cdft::Field& potential_;
};

std::vector<double> geometric_weights(double radius, double dz) {
    const int half = static_cast<int>(std::ceil(radius/dz + .5));
    std::vector<double> w(2*half + 1);
    const auto primitive = [](double z) {
        const double t = std::clamp(z, -1., 1.);
        return .75*t*(1.-t*t/3.);
    };
    for (int k = -half; k <= half; ++k)
        w[k+half] = primitive((k+.5)*dz/radius)-primitive((k-.5)*dz/radius);
    const double total = std::accumulate(w.begin(), w.end(), 0.);
    for (double& entry : w) entry /= total;
    return w;
}

cdft::Field smooth(const cdft::Grid1DPlanar& grid, const cdft::Field& rho, const std::vector<double>& w) {
    const int half = static_cast<int>(w.size()/2), n = grid.n();
    auto result = grid.make_field(2, 0.);
    for (int k = 0; k < n; ++k)
        for (int j = -half; j <= half; ++j)
            for (int a = 0; a < 2; ++a)
                result[grid.index(k,a)] += w[j+half] * rho[grid.index((k+j+n)%n,a)];
    return result;
}

double max_difference(const cdft::Field& a, const cdft::Field& b) {
    assert(a.size() == b.size());
    double out = 0.;
    for (std::size_t i = 0; i < a.size(); ++i) {
        assert(std::isfinite(a[i]) && std::isfinite(b[i]));
        out = std::max(out, std::abs(a[i]-b[i]));
    }
    return out;
}

int count_second_species(int i) {
    return (i&1)+((i>>1)&1)+((i>>2)&1)+((i>>3)&1);
}

cdft::Field predicted_difference(const cdft::Functional& f, ToggleFourth& model,
                                 const cdft::Grid1DPlanar& grid, const cdft::Field& rho,
                                 const cdft::Field& ds, const std::vector<double>& w,
                                 const Density& low, const Density& high) {
    model.analytic = true;
    assert(model.queries.size() == static_cast<std::size_t>(grid.n()));
    auto local = grid.make_field(2,0.);
    auto nS = local;
    f.refree_shape_apply(rho,nS);
    constexpr std::array<int,5> counts {1,4,6,4,1};
    for (int k = 0; k < grid.n(); ++k) {
        const auto& s = model.queries[k];
        std::array<double,16> analytic{}, raw{};
        std::vector<double> center(8), plus(8), minus(8), d;
        assert(model.beta_f_tail_fourth_piece(s.data(),analytic.data()));
        assert(model.beta_f_tail_third_piece(s.data(),center.data()));
        for (int a = 0; a < 2; ++a) {
            const double eps = 1e-4*std::max(std::abs(s[a]),1e-3);
            auto sp = s, sm = s;
            sp[a] += eps; sm[a] -= eps;
            assert(low[a] < sm[a] && sp[a] < high[a]);
            assert(model.beta_f_tail_third_piece(sp.data(),plus.data()));
            assert(model.beta_f_tail_third_piece(sm.data(),minus.data()));
            piece_difference(center,plus,minus,eps,d);
            for (int j = 0; j < 8; ++j) raw[2*j+a] = d[j];
        }
        std::array<double,5> grouped{};
        for (int i = 0; i < 16; ++i) grouped[count_second_species(i)] += raw[i];
        for (int i = 0; i < 5; ++i) grouped[i] /= counts[i];

        for (int a = 0; a < 2; ++a)
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j)
                    for (int l = 0; l < 2; ++l) {
                        const double delta = analytic[8*a+4*i+2*j+l]-grouped[a+i+j+l];
                        const double u0 = rho[grid.index(k,i)]-s[i];
                        const double uS = nS[grid.index(k,j)]-s[j];
                        local[grid.index(k,a)] += .5*delta*u0*uS*ds[grid.index(k,l)];
                    }
    }
    return smooth(grid,local,w);
}

void compare_newton(const cdft::Functional& f, ToggleFourth& model, const cdft::Field& initial,
                    const cdft::Field* manufactured, std::string_view name) {
    for (const double tolerance : {1e-8,1e-10}) {
        cdft::SolveOptions options;
        options.kind = cdft::SolverKind::kNewton;
        options.max_iterations = 40;
        options.tolerance = tolerance;
        auto analytic = initial, fallback = initial;
        cdft::Field* fields[]{&analytic,&fallback};
        for (int j = 0; j < 2; ++j) {
            model.analytic = j == 0;
            const auto start = std::chrono::steady_clock::now();
            const auto result = cdft::solve(f,*fields[j],options);
            const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now()-start;
            const double actual = f.residual(*fields[j]);
            assert(std::abs(actual-result.residual) < 1e-12);
            const auto report = f.tail_table_report(*fields[j]);
            assert(report.applies && report.outside == 0 && f.in_domain(*fields[j]));
            std::cout << "  " << name << ' ' << (j == 0 ? "analytic" : "fallback")
                      << " tol " << tolerance << " residual " << actual << " converged " << result.converged
                      << " outer " << result.iterations << " inner " << result.newton_inner
                      << " backtracks " << result.newton_backtracks
                      << " min_damping " << result.min_damping << " seconds " << elapsed.count();
            if (manufactured)
                std::cout << " target_error " << max_difference(*fields[j],*manufactured);
            std::cout << std::endl;
            assert(result.converged && actual <= tolerance);
            assert(result.newton_inner > 0);
            if (manufactured) assert(max_difference(*fields[j],*manufactured) < 1e-8);
        }
        const double profile_gap = max_difference(analytic,fallback);
        std::cout << "  " << name << " tol " << tolerance << " final_profile_gap " << profile_gap
                  << " energy_gap " << std::abs(f.value(analytic)-f.value(fallback)) << std::endl;
        assert(profile_gap < 1e-8);
    }
}

void compare_spatial_hvp(const cdft::Functional& f, ToggleFourth& model, const cdft::Field& state) {
    auto direction = state;
    for (std::size_t q = 0; q < direction.size(); ++q)
        direction[q] *= std::sin(.41*q+.3)+.3*std::cos(.17*q);
    cdft::Field analytic, fallback;
    model.analytic = true;
    f.hessian_vector(state,direction,analytic);
    model.analytic = false;
    f.hessian_vector(state,direction,fallback);

    double analytic_error = std::numeric_limits<double>::infinity();
    double fallback_error = analytic_error;
    for (double h : {2e-5,7e-6,2e-6}) {
        auto plus = state, minus = state;
        for (std::size_t q = 0; q < state.size(); ++q) {
            plus[q] += h*direction[q];
            minus[q] -= h*direction[q];
        }
        assert(f.in_domain(plus) && f.in_domain(minus));
        cdft::Field gp, gm;
        f.value_and_gradient(plus,gp);
        f.value_and_gradient(minus,gm);
        for (std::size_t q = 0; q < state.size(); ++q) gp[q] = (gp[q]-gm[q])/(2.*h);
        analytic_error = std::min(analytic_error,max_difference(analytic,gp));
        fallback_error = std::min(fallback_error,max_difference(fallback,gp));
    }
    const double gap = max_difference(analytic,fallback);
    std::cout << "  3D Hessian path_gap " << gap << " analytic_gradient_fd " << analytic_error
              << " fallback_gradient_fd " << fallback_error << std::endl;
    assert(gap < 5e-6 && analytic_error < 3e-5 && fallback_error < 3e-5);
}

void test_spatial_newton(const Density& reservoir, int nodes) {
    const double total = reservoir[0]+reservoir[1];
    const FMSA_YK_dp input({1.0,1.00536193}, {1.0,1.59527027}, {reservoir[0]/total,reservoir[1]/total},
                           total,2.11587838,2,{}, {},InputType::kLJ);
    ToggleFourth model(input);
    model.set_table_nodes(nodes);
    model.set_tail_hermite(true);
    const std::vector<double> diameters{model.hs_diameter(0),model.hs_diameter(1)};
    const cdft::Grid3D grid(10,8,12,.55,.625,.5);
    constexpr double cutoff = 2.4;
    const auto mount = [&](const cdft::ExternalPotential& external) {
        cdft::Functional::Backends b;
        b.weights = std::make_unique<cdft::FmtWeights3D>(grid,diameters);
        b.tail = std::make_unique<cdft::TailConvolution3D>(grid,model,cutoff);
        if (!cdft::make_finite_rank_rung(grid,input,cutoff,b.wda_tables,b.separable_weights,b.wda_rho_nodes))
            throw std::runtime_error("failed to build symmetric 3D finite-rank channels");
        b.refree_spectral = cdft::make_refree_spectral(grid);
        b.refree_shape = cdft::make_sstar_shape_3d(grid,input,model,cutoff,b.wda_tables,*b.separable_weights);
        assert(b.refree_shape);
        return std::make_unique<cdft::Functional>(grid,model,external,cdft::FmtFlavour::kWB1,std::move(b),
                  cdft::Boundary::Kind::kPeriodic,200.,
                  cdft::TailTreatment::kModelSmth_ModelAllRho_dSmthSet,cdft::TailWeight::kSphere);
    };

    for (const bool masked : {false,true}) {
        auto target = grid.make_field(2), start = target, potential = target;
        const double two_pi = 2.*std::acos(-1.);
        std::array<int,2> excluded{};
        for (int cell = 0; cell < grid.n(); ++cell) {
            const int ix = cell/(grid.ny()*grid.nz());
            const int iy = (cell/grid.nz())%grid.ny();
            const int iz = cell%grid.nz();
            const auto r = grid.position(cell);
            const double x = two_pi*r.x/grid.lx(), y = two_pi*r.y/grid.ly(), z = two_pi*r.z/grid.lz();
            for (int a = 0; a < 2; ++a) {
                const auto q = grid.index(cell,a);
                const double obstacle = std::cos(x)+std::cos(y)+std::cos(z);
                const bool porous = (ix+iy+iz)%2 == 0;
                if (masked && porous && obstacle > .30+.32*a) {
                    potential[q] = 300.;
                    ++excluded[a];
                    continue;
                }
                const double wave = .19*std::sin(x+2.*z+.2*a)+.14*std::cos(y-z+.31*a)
                                    +.12*std::sin(x+y+z+.7*a);
                target[q] = reservoir[a]*(1.+wave);
                start[q] = target[q]*(.84+.07*std::cos(2.*x+y-2.*z+.4*a));
            }
        }
        assert(!masked || (excluded[0] > excluded[1] && excluded[1] > 0));
        const SpatialField obstacle(grid,potential);
        const auto base = mount(obstacle);
        cdft::Field gradient;
        assert(base->in_domain(target));
        base->value_and_gradient(target,gradient);
        for (int cell = 0; cell < grid.n(); ++cell)
            for (int a = 0; a < 2; ++a)
                if (base->active(cell,a)) potential[grid.index(cell,a)] = -gradient[grid.index(cell,a)];
        const SpatialField imposed(grid,potential);
        const auto fixture = mount(imposed);
        assert(fixture->residual(target) < 1e-12);
        assert(fixture->in_domain(start) && fixture->tail_table_report(start).outside == 0);
        std::cout << "3D S_* reservoir " << reservoir[0] << ' ' << reservoir[1] << " nodes " << nodes
                  << " excluded " << excluded[0] << ' ' << excluded[1] << std::endl;
        compare_spatial_hvp(*fixture,model,start);
        compare_newton(*fixture,model,start,&target,masked ? "manufactured-obstacle" : "manufactured-3d");
    }
}

cdft::Field scaled_hessian(const cdft::Functional& f, const cdft::Field& state, const cdft::Field& scale) {
    const std::size_t n = state.size();
    cdft::Field column(n,0.), answer, matrix(n*n);
    for (std::size_t j = 0; j < n; ++j) {
        column[j] = scale[j];
        f.hessian_vector(state,column,answer);
        column[j] = 0.;
        for (std::size_t i = 0; i < n; ++i)
            matrix[i*n+j] = scale[i]*answer[i];
    }
    return matrix;
}

// Quadratic extrapolation of the raw Hessian towards the face.
cdft::Field extrapolated_hessian(const cdft::Functional& f, const cdft::Grid1DPlanar& grid,
                                const cdft::Field& at_face, const cdft::Field& scale, int axis, double offset) {
    cdft::Field extrapolated(at_face.size()*at_face.size(),0.);
    for (std::size_t m = 0; m < 3; ++m) {
        constexpr std::array<double,3> coeff{1./3.,-2.,8./3.};
        auto state = at_face;
        for (int k = 0; k < grid.n(); ++k)
            state[grid.index(k,axis)] += offset/(1 << m);
        assert(f.in_domain(state) && f.tail_table_report(state).outside == 0);
        const auto native = scaled_hessian(f,state,scale);
        for (std::size_t i = 0; i < native.size(); ++i)
            extrapolated[i] += coeff[m]*native[i];
    }
    return extrapolated;
}

void print_list(const cdft::Field& values) {
    std::cout << '[';
    for (std::size_t i = 0; i < values.size(); ++i)
        std::cout << (i ? "," : "") << values[i];
    std::cout << ']';
}

cdft::Field smoothing_row(const cdft::Grid1DPlanar& grid, const std::vector<double>& w, int cell, int axis) {
    auto row = grid.make_field(2);
    const int half = static_cast<int>(w.size()/2);
    for (int j = -half; j <= half; ++j)
        row[grid.index(cdft::wrap_index(cell+j,grid.n()),axis)] += w[j+half];
    return row;
}

double normal_trace(ToggleFourth& model, const Density& query, int axis, double step, double transverse = 0.) {
    const auto fourth = [&](double factor) {
        auto point = query;
        point[axis] += factor*step;
        point[1-axis] += factor*transverse;
        std::array<double,16> t{};
        if (!model.beta_f_tail_fourth_piece(point.data(),t.data()))
            throw std::runtime_error("missing selected-piece fourth derivative");
        return t[15*axis];
    };
    return (fourth(1.)-6.*fourth(.5)+8.*fourth(.25))/3.;
}

cdft::Field face_wave(const cdft::Grid1DPlanar& grid, int axis) {
    const double two_pi = 2.*std::acos(-1.);
    auto rho = grid.make_field(2);
    for (int k = 0; k < grid.n(); ++k) {
        const double x = two_pi*k/grid.n();
        rho[grid.index(k,axis)] = .021*std::cos(7*x+.17)+.010*std::sin(11*x+.37);
        rho[grid.index(k,1-axis)] = .035*std::cos(5*x-.33)+.019*std::sin(4*x+.29);
    }
    return rho;
}

void test_face_stability(const cdft::Functional& f, ToggleFourth& model,
                         const cdft::Grid1DPlanar& grid, const std::vector<double>& w,
                         const Density& low, const Density& high, int axis, int nodes) {
    Density step;
    for (int a = 0; a < 2; ++a) step[a] = (high[a]-low[a])/(nodes-1);
    const double face = low[axis]+(nodes/2)*step[axis];
    const int other = 1-axis;
    const double offset = std::min(step[axis]*2e-4,5e-7);
    auto rho = face_wave(grid,axis);
    const auto wave = smooth(grid,rho,w);
    Density shift;
    shift[axis] = face-wave[grid.index(0,axis)];
    shift[other] = low[other]+.68*(high[other]-low[other])-wave[grid.index(0,other)];
    for (int k = 0; k < grid.n(); ++k)
        for (int a = 0; a < 2; ++a) rho[grid.index(k,a)] += shift[a];
    assert(*std::min_element(rho.begin(),rho.end()) > 0. && f.in_domain(rho));

    model.capture = true;
    cdft::Field work;
    f.hessian_vector(rho,rho,work);
    model.capture = false;
    assert(model.queries.size() == static_cast<std::size_t>(grid.n()));
    const Density s = model.queries.front();
    assert(std::abs(s[axis]-face) < 1e-14);
    double neighbor = std::numeric_limits<double>::infinity();
    for (int k = 0; k < grid.n(); ++k)
        for (int a = 0; a < 2; ++a) {
            if (k == 0 && a == axis) continue;
            const double x = (model.queries[k][a]-low[a])/step[a];
            neighbor = std::min(neighbor,std::abs(x-std::round(x))*step[a]);
        }
    assert(neighbor > offset);

    auto face_query = s;
    face_query[axis] = face;
    const double left_fourth = normal_trace(model,face_query,axis,-offset);
    const double right_fourth = normal_trace(model,face_query,axis,offset);
    const double derivative_jump = right_fourth-left_fourth;
    cdft::Field routed;
    f.refree_shape_apply(rho,routed);
    const auto q = grid.index(0,axis);
    const double coefficient = .5*(rho[q]-s[axis])*(routed[q]-s[axis])*derivative_jump;
    auto normal = smoothing_row(grid,w,0,axis);
    auto scale = rho;
    for (double& x : scale) x = std::sqrt(x);
    for (std::size_t i = 0; i < normal.size(); ++i) normal[i] *= scale[i];
    const auto raw_left = extrapolated_hessian(f,grid,rho,scale,axis,-offset);
    const auto raw_right = extrapolated_hessian(f,grid,rho,scale,axis,offset);
    const auto common_state_trace = [&](double value) {
        model.traces = {{axis,face_query,value}};
        model.trace_hits = 0;
        auto matrix = scaled_hessian(f,rho,scale);
        // The engine reads f4 only if either smoothed direction is nonzero.
        assert(model.trace_hits == 2*std::count_if(normal.begin(),normal.end(),[](double x) { return x != 0.; }));
        model.traces.clear();
        return matrix;
    };
    const auto left = common_state_trace(left_fourth);
    const auto right = common_state_trace(right_fourth);
    double raw_remainder = 0.;
    for (std::size_t i = 0; i < left.size(); ++i)
        raw_remainder = std::max(raw_remainder,std::abs((raw_right[i]-raw_left[i])-(right[i]-left[i])));
    std::cout << std::setprecision(17) << "{\"nodes\":" << nodes << ",\"axis\":" << axis
              << ",\"separation\":" << neighbor << ",\"offset\":" << offset
              << ",\"fourth_jump\":" << derivative_jump << ",\"coefficient\":" << coefficient
              << ",\"raw_remainder\":" << raw_remainder
              << ",\"normal\":";
    print_list(normal);
    std::cout << ",\"left\":";
    print_list(left);
    std::cout << ",\"right\":";
    print_list(right);
    std::cout << "}\n";
}

void test_simultaneous_faces(const cdft::Functional& f, ToggleFourth& model,
                             const cdft::Grid1DPlanar& grid, const std::vector<double>& w,
                             const Density& low, const Density& high, int narrow, int nodes) {
    const int broad = 1-narrow;
    constexpr std::array<int,3> cells{0,1,0};
    const std::array<int,3> axes{narrow,narrow,broad};
    Density step, knots;
    for (int a = 0; a < 2; ++a) {
        step[a] = (high[a]-low[a])/(nodes-1);
        knots[a] = low[a]+(a == narrow ? nodes/2 : 2*(nodes-1)/3)*step[a];
    }
    auto rho = face_wave(grid,narrow);
    std::array<cdft::Field,3> normal;
    for (std::size_t j = 0; j < cells.size(); ++j)
        normal[j] = smoothing_row(grid,w,cells[j],axes[j]);
    auto difference = normal[0];
    for (std::size_t q = 0; q < difference.size(); ++q) difference[q] -= normal[1][q];
    const auto dot = [](const cdft::Field& a, const cdft::Field& b) {
        return std::inner_product(a.begin(),a.end(),b.begin(),0.);
    };
    // Project out the difference between the neighboring smoothed values.
    const double alpha = dot(difference,rho)/dot(difference,difference);
    for (std::size_t q = 0; q < rho.size(); ++q) rho[q] -= alpha*difference[q];
    const Density shift = [&] {
        Density delta{};
        delta[narrow] = knots[narrow]-dot(normal[0],rho);
        delta[broad] = knots[broad]-dot(normal[2],rho);
        return delta;
    }();
    for (int k = 0; k < grid.n(); ++k)
        for (int a = 0; a < 2; ++a) rho[grid.index(k,a)] += shift[a];
    assert(*std::min_element(rho.begin(),rho.end()) > 0. && f.in_domain(rho));
    assert(f.tail_table_report(rho).outside == 0);

    model.capture = true;
    cdft::Field work;
    f.hessian_vector(rho,rho,work);
    model.capture = false;
    assert(model.queries.size() == static_cast<std::size_t>(grid.n()));
    double neighbor = std::numeric_limits<double>::infinity();
    for (int k = 0; k < grid.n(); ++k)
        for (int a = 0; a < 2; ++a) {
            if (k == 0 || (k == 1 && a == narrow)) continue;
            const double x = (model.queries[k][a]-low[a])/step[a];
            neighbor = std::min(neighbor,std::abs(x-std::round(x))*step[a]);
        }
    assert(neighbor > 3e-8);

    cdft::Field routed;
    f.refree_shape_apply(rho,routed);
    auto scale = rho;
    for (double& x : scale) x = std::sqrt(x);
    std::array<ToggleFourth::FaceTrace,3> left{}, right{};
    cdft::Field coefficient(cells.size()), jumps(cells.size());
    long expected_hits = 0;
    double corner_residual = 0.;
    for (std::size_t j = 0; j < cells.size(); ++j) {
        const int cell = cells[j], axis = axes[j];
        const auto s = model.queries[cell];
        assert(std::abs(s[axis]-knots[axis]) < 1e-14);
        auto query = s;
        query[axis] = knots[axis];
        if (cell == 0) query[1-axis] = knots[1-axis];
        const double h = std::min(step[axis]*2e-4,5e-7);
        const double low_trace = normal_trace(model,query,axis,-h);
        const double high_trace = normal_trace(model,query,axis,h);
        if (cell == 0)
            for (double tangent : {-h,h}) {
                corner_residual = std::max(corner_residual,std::abs(low_trace-normal_trace(model,query,axis,-h,tangent)));
                corner_residual = std::max(corner_residual,std::abs(high_trace-normal_trace(model,query,axis,h,tangent)));
            }
        left[j] = {axis,query,low_trace};
        right[j] = {axis,query,high_trace};
        jumps[j] = high_trace-low_trace;
        const auto q = grid.index(cell,axis);
        coefficient[j] = .5*(rho[q]-s[axis])*(routed[q]-s[axis])*jumps[j];
        for (std::size_t i = 0; i < rho.size(); ++i) normal[j][i] *= scale[i];
        expected_hits += 2*std::count_if(normal[j].begin(),normal[j].end(),[](double x) { return x != 0.; });
    }

    std::cout << std::setprecision(17) << "{\"nodes\":" << nodes << ",\"axis\":" << narrow
              << ",\"separation\":" << neighbor << ",\"corner_residual\":" << corner_residual
              << ",\"coefficients\":";
    print_list(coefficient);
    std::cout << ",\"jumps\":";
    print_list(jumps);
    std::cout << ",\"density\":";
    print_list(rho);
    std::cout << ",\"normals\":[";
    for (std::size_t j = 0; j < cells.size(); ++j) {
        if (j) std::cout << ',';
        print_list(normal[j]);
    }
    std::cout << "],\"corners\":[";
    for (int bits = 0; bits < 8; ++bits) {
        for (std::size_t j = 0; j < cells.size(); ++j)
            model.traces.push_back((bits & (1 << j)) ? right[j] : left[j]);
        model.trace_hits = 0;
        const auto matrix = scaled_hessian(f,rho,scale);
        assert(model.trace_hits == expected_hits);
        model.traces.clear();
        if (bits) std::cout << ',';
        print_list(matrix);
    }
    std::cout << "]}\n";
}

void test(const Density& reservoir, int narrow, int nodes, int repeat, std::string_view mode) {
    const double total = reservoir[0]+reservoir[1];
    const FMSA_YK_dp input({1.0,1.00536193}, {1.0,1.59527027}, {reservoir[0]/total,reservoir[1]/total},
                           total,2.11587838,2,{}, {},InputType::kLJ);
    ToggleFourth model(input);
    model.set_table_nodes(nodes);
    model.set_tail_hermite(true);
    Density low, high;
    assert(model.tail_table_box(low.data(), high.data()));
    const std::vector<double> diameters{model.hs_diameter(0), model.hs_diameter(1)};
    cdft::Grid1DPlanar grid(64, .125);
    cdft::NoExternal external;
    constexpr double cutoff = 4.;
    const auto mount = [&](const cdft::ExternalPotential& ext) {
        cdft::Functional::Backends b;
        b.weights = std::make_unique<cdft::FmtWeights>(grid, diameters);
        b.tail = std::make_unique<cdft::TailConvolution>(grid, model, cutoff);
        cdft::make_finite_rank_rung_1d(grid, input, cutoff, b.wda_tables, b.separable_weights, b.wda_rho_nodes);
        if (mode == "--face-stability" || mode == "--simultaneous-faces")
            b.refree_shape = cdft::make_sstar_shape_1d(grid,input,model,cutoff,b.wda_tables,*b.separable_weights);
        return std::make_unique<cdft::Functional>(grid, model, ext, cdft::FmtFlavour::kWB1, std::move(b),
                      cdft::Boundary::Kind::kPeriodic, 200.,
                      cdft::TailTreatment::kModelSmth_ModelAllRho_dSmthSet, cdft::TailWeight::kSphere);
    };
    const auto base = mount(external);
    const auto& f = *base;
    const auto w = geometric_weights(.25*(diameters[0]+diameters[1]), grid.dz());
    if (mode == "--face-stability") {
        test_face_stability(f,model,grid,w,low,high,narrow,nodes);
        return;
    }
    if (mode == "--simultaneous-faces") {
        test_simultaneous_faces(f,model,grid,w,low,high,narrow,nodes);
        return;
    }
    auto rho = grid.make_field(2,0.), direction = rho;
    const double twopi = 2*std::acos(-1.);
    const int broad = 1-narrow;
    for (int k = 0; k < grid.n(); ++k) {
        const double angle = twopi*k/grid.n();
        rho[grid.index(k,narrow)] = .027*std::cos(8*angle);
        rho[grid.index(k,broad)] = .16*std::cos(5*angle+.37);
        direction[grid.index(k,narrow)] = .08*(1.+.2*std::sin(8*angle+.1));
        direction[grid.index(k,broad)] = .14*(1.+.2*std::cos(5*angle-.2));
    }
    const auto wave = smooth(grid,rho,w);
    Density step;
    for (int a = 0; a < 2; ++a) step[a] = (high[a]-low[a])/(nodes-1);
    const double knot = low[narrow]+(nodes/2)*step[narrow];
    const double desired = knot+.25e-4*std::max(std::abs(knot),.001);
    Density shift;
    shift[narrow] = desired-wave[grid.index(0,narrow)];
    shift[broad] = low[broad]+.85*(high[broad]-low[broad])-wave[grid.index(0,broad)];
    for (int k = 0; k < grid.n(); ++k)
        for (int a = 0; a < 2; ++a) rho[grid.index(k,a)] += shift[a];
    assert(*std::min_element(rho.begin(),rho.end()) > 0. && f.in_domain(rho));
    const auto s = smooth(grid,rho,w), ds = smooth(grid,direction,w);
    const auto report = f.tail_table_report(rho);
    assert(report.applies && report.outside == 0);
    if (mode == "--newton") {
        std::cout << "Newton reservoir " << reservoir[0] << ' ' << reservoir[1] << " nodes " << nodes << std::endl;
        const auto solve_manufactured = [&](const cdft::Field& target, std::string_view name) {
            cdft::Field potential;
            f.value_and_gradient(target,potential);
            for (double& value : potential) value = -value;
            const PlanarField target_field(grid,std::move(potential));
            const auto targeted = mount(target_field);
            assert(targeted->residual(target) < 1e-12);
            auto start = target;
            for (int k = 0; k < grid.n(); ++k)
                for (int a = 0; a < 2; ++a)
                    start[grid.index(k,a)] *= .82+.07*std::sin(twopi*(3*k+a)/grid.n()+.2);
            assert(targeted->in_domain(start) && targeted->tail_table_report(start).outside == 0);
            const auto first = smooth(grid,start,w), last = smooth(grid,target,w);
            std::array<int,2> different_cell{};
            for (int k = 0; k < grid.n(); ++k)
                for (int a = 0; a < 2; ++a) {
                    const auto q = grid.index(k,a);
                    if (std::floor((first[q]-low[a])/step[a]) != std::floor((last[q]-low[a])/step[a]))
                        ++different_cell[a];
                }
            std::cout << "  " << name << " endpoint_cell_changes " << different_cell[0]
                      << ' ' << different_cell[1] << std::endl;
            if (name == "manufactured-periodic") assert(different_cell[narrow] > 0);
            compare_newton(*targeted,model,start,&target,name);
        };
        solve_manufactured(rho,"manufactured-periodic");
        if (nodes == 65) {
            auto dilute = rho;
            for (int k = 0; k < grid.n(); ++k) {
                const double angle = twopi*k/grid.n();
                dilute[grid.index(k,narrow)] = 5e-8*(1.+.1*std::cos(5*angle));
                dilute[grid.index(k,broad)] = reservoir[broad]*(1.+.2*std::cos(3*angle+.5));
            }
            const auto dilute_range = f.tail_table_report(dilute);
            assert(dilute_range.trough[narrow] > 0. && dilute_range.peak[narrow] < 1e-7);
            solve_manufactured(dilute,"manufactured-dilute-axis");
        }

        const cdft::HardWall wall(diameters,0.,grid.length());
        const auto slit = mount(wall);
        compare_newton(*slit,model,slit->bulk_profile(),nullptr,"hard-slit");
        return;
    }
    double limit = std::numeric_limits<double>::infinity();
    for (int a = 0; a < 2; ++a) {
        double least = std::numeric_limits<double>::infinity(), most = 0.;
        for (int k = 0; k < grid.n(); ++k) {
            const std::size_t q = grid.index(k,a);
            const double u = (s[q]-low[a])/step[a], t = u-std::floor(u);
            least = std::min(least,s[q]);
            most = std::max(most,s[q]);
            limit = std::min(limit,std::min(t,1.-t)*step[a]/std::abs(ds[q]));
        }
        assert(std::abs(least-report.trough[a]) < 1e-13 && std::abs(most-report.peak[a]) < 1e-13);
    }
    const double h = std::min(.2*limit,1e-4);
    assert(h > 1e-9);
    cdft::Field fourth, stencil, g, gp, gm;
    model.analytic = true;
    model.capture = true;
    f.hessian_vector(rho,direction,fourth);
    model.capture = false;
    model.analytic = false;
    f.hessian_vector(rho,direction,stencil);
    const auto expected = predicted_difference(f,model,grid,rho,ds,w,low,high);
    g = fourth;
    for (std::size_t k = 0; k < g.size(); ++k) g[k] -= stencil[k];
    const double discrepancy = max_difference(g,expected);
    assert(discrepancy < 5e-13);
    std::cout << "reservoir " << reservoir[0] << ' ' << reservoir[1] << " nodes " << nodes
              << " max packing " << f.max_packing(rho) << " max |analytic-fallback| "
              << max_difference(fourth,stencil) << " assembly error " << discrepancy << '\n';
    double best_analytic = std::numeric_limits<double>::infinity();
    double best_fallback = std::numeric_limits<double>::infinity();
    for (const double dx : {h,.5*h,.25*h}) {
        auto a = rho, m = rho;
        for (std::size_t k = 0; k < rho.size(); ++k) {
            a[k] += dx*direction[k];
            m[k] -= dx*direction[k];
        }
        f.value_and_gradient(a,gp);
        f.value_and_gradient(m,gm);
        g.resize(rho.size());
        for (std::size_t k = 0; k < rho.size(); ++k) g[k] = (gp[k]-gm[k])/(2*dx);
        const double err_analytic = max_difference(fourth,g), err_fallback = max_difference(stencil,g);
        best_analytic = std::min(best_analytic,err_analytic);
        best_fallback = std::min(best_fallback,err_fallback);
        std::cout << "  gradient FD h " << dx << " analytic err " << err_analytic
                  << " fallback err " << err_fallback << '\n';
    }
    assert(best_analytic < 1e-5 && best_fallback < 1e-5);
    // Alternate the order to avoid systematically timing one path first.
    std::array<std::vector<double>, 2> times;
    for (int block = 0; block < 9; ++block)
        for (int j = 0; j < 2; ++j) {
            const int method = (block+j)%2;
            model.analytic = method == 0;
            const auto begin = std::chrono::steady_clock::now();
            for (int i = 0; i < repeat; ++i) f.hessian_vector(rho,direction,g);
            const std::chrono::duration<double,std::micro> duration = std::chrono::steady_clock::now()-begin;
            times[method].push_back(duration.count()/repeat);
            assert(std::isfinite(g.front()));
        }
    for (auto& blocks : times) std::sort(blocks.begin(), blocks.end());
    std::cout << "  median HVP microseconds, analytic " << times[0][4] << " fallback " << times[1][4]
              << " ratio " << times[0][4]/times[1][4] << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 2) return 2;
    const std::string_view mode = argc == 2 ? argv[1] : "";
    if (mode != "" && mode != "--newton" && mode != "--newton-3d"
        && mode != "--face-stability" && mode != "--simultaneous-faces") return 2;
    std::cout << std::setprecision(9);
    if (mode == "--newton-3d") {
        for (int nodes : {17,65}) {
            test_spatial_newton({.04,.36},nodes);
            test_spatial_newton({.36,.04},nodes);
        }
        std::cout << "PASS: 3D binary S_* Newton comparison\n";
        return 0;
    }
    for (int nodes : {17,65}) {
        test({.04,.36},0,nodes,10,mode);
        test({.36,.04},1,nodes,10,mode);
    }
    if (mode != "--face-stability" && mode != "--simultaneous-faces")
        std::cout << (mode == "--newton" ? "PASS: binary Newton comparison\n" : "PASS: binary field HVP comparison\n");
}
