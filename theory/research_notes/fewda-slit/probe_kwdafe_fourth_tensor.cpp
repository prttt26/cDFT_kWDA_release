// Compare the engine's fourth-partial API to a separable binary64 contraction.
#include "ad_hermite.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

using Jet = std::array<double, 4>;
using Endpoint = std::array<Jet, 2>;

struct Axis {
    int cell;
    double h, t;
};

double subtract_cubic(const Endpoint& ends, const Axis& axis, int order) {
    const bool reflect = axis.t > .5;
    const Jet& a = ends[reflect ? 1 : 0];
    const Jet& b = ends[reflect ? 0 : 1];
    const double t = reflect ? 1.-axis.t : axis.t;
    const double dx = reflect ? -axis.h : axis.h;
    const double dx2 = dx*dx, x = t*dx;
    const Jet residual{
        std::fma(-dx2, std::fma(dx, a[3]/6., a[2]/2.), std::fma(-dx, a[1], b[0]-a[0])),
        std::fma(-dx2, a[3]/2., std::fma(-dx, a[2], b[1]-a[1])),
        std::fma(-dx, a[3], b[2]-a[2]),
        b[3]-a[3],
    };
    const Jet derivatives{
        std::fma(x, std::fma(x, std::fma(x, a[3]/6., a[2]/2.), a[1]), a[0]),
        std::fma(x, std::fma(x, a[3]/2., a[2]), a[1]),
        std::fma(x, a[3], a[2]),
        a[3],
    };
    double sum = 0.;
    for (int j = 3; j >= 0; --j)
        sum = std::fma(dx, sum, ad::HermiteTable::basis(1, j, order, t)*residual[j]);
    const double scale[] = {1., dx, dx2, dx2*dx, dx2*dx2};
    return (order == 4 ? 0. : derivatives[order]) + sum/scale[order];
}

double tensor_component(const std::vector<double>& data, int nodes,
                        const std::array<Axis, 2>& axes, std::array<int, 2> order) {
    const bool swapped = order[0] < order[1];
    const Axis& first = axes[swapped ? 1 : 0];
    const Axis& second = axes[swapped ? 0 : 1];
    if (swapped) std::swap(order[0], order[1]);
    Endpoint transverse{};
    for (int eb = 0; eb < 2; ++eb)
        for (int jb = 0; jb < 4; ++jb) {
            Endpoint ends{};
            for (int ea = 0; ea < 2; ++ea)
                for (int ja = 0; ja < 4; ++ja) {
                    const int a = first.cell + ea, b = second.cell + eb;
                    const int node = swapped ? b*nodes+a : a*nodes+b;
                    const int slot = swapped ? 4*ja+jb : 4*jb+ja;
                    ends[ea][ja] = data[16*node+slot];
                }
            transverse[eb][jb] = subtract_cubic(ends, first, order[0]);
        }
    return subtract_cubic(transverse, second, order[1]);
}

}  // namespace

int main() {
    int nodes;
    std::array<double, 2> lo, hi;
    if (!(std::cin >> nodes >> lo[0] >> lo[1] >> hi[0] >> hi[1]) || nodes < 2) return 2;
    std::vector<double> data(16*nodes*nodes);
    for (double& item : data)
        if (!(std::cin >> item)) return 2;
    ad::HermiteTable table;
    table.build({nodes, nodes}, {lo[0], lo[1]}, {hi[0], hi[1]}, data);
    std::cout << std::setprecision(17);
    std::array<double, 2> x;
    while (std::cin >> x[0] >> x[1]) {
        std::array<Axis, 2> axes;
        for (int a = 0; a < 2; ++a) {
            const double h = (hi[a]-lo[a])/(nodes-1);
            const double u = (x[a]-lo[a])/h;
            const int cell = std::clamp(static_cast<int>(std::floor(u)), 0, nodes-2);
            axes[a] = {cell, h, u-cell};
        }
        std::array<double, 16> full{};
        table.fourth(x.data(), full.data());
        for (int q = 0; q < 16; ++q) {
            const int order_y = ((q>>3)&1) + ((q>>2)&1) + ((q>>1)&1) + (q&1);
            assert(std::memcmp(&full[q], &full[(1<<order_y)-1], sizeof(double)) == 0);
        }
        for (int dy = 0; dy <= 4; ++dy)
            std::cout << full[(1<<dy)-1] << ' ' << tensor_component(data, nodes, axes, {4-dy, dy}) << ' ';
        std::cout << '\n';
    }
    return std::cin.eof() ? 0 : 2;
}
