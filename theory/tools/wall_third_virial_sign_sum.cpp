// Midpoint sums for the rigorous wall-third-virial verifier.
// The Python caller encloses interpolation, quadrature and rounding errors.
#include <bit>
#include <cfenv>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

template<class T>
T read_value(std::istream& input) {
    T value{};
    if (!input.read(reinterpret_cast<char*>(&value), sizeof(value))) {
        throw std::runtime_error("truncated midpoint input");
    }
    return value;
}

std::vector<double> read_vector(std::istream& input, std::size_t count) {
    std::vector<double> values(count);
    if (count && !input.read(reinterpret_cast<char*>(values.data()), count * sizeof(double))) {
        throw std::runtime_error("truncated midpoint table");
    }
    return values;
}

struct Primitive {
    double contact_squared;
    double scale;
    std::size_t first;
    std::vector<double> surface, volume;

    double interpolate(double q, const std::vector<double>& values) const {
        if (q >= 25) {
            return values.back();
        }
        const double lattice = q * scale;
        const auto position = static_cast<std::size_t>(lattice);
        if (position < first) {
            const double fraction = (q - contact_squared) / (first / scale - contact_squared);
            return values[0] + fraction * (values[1] - values[0]);
        }
        const auto index = position - first + 1;
        return values[index] + (lattice - position) * (values[index + 1] - values[index]);
    }

    double h(double q) const {
        return q <= contact_squared ? -q / 2 : interpolate(q, surface);
    }

    double k(double q) const {
        return q <= contact_squared ? -q * std::sqrt(q) / 6 : interpolate(q, volume);
    }
};

double projected_gap(double r, double offset) {
    return r <= offset ? offset : (r + offset * offset / r) / 2;
}

int main(int argc, char** argv) {
    static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double) == 8);
    static_assert(FLT_EVAL_METHOD == 0 && std::numeric_limits<long double>::digits >= 53);
    static_assert(std::endian::native == std::endian::little);
    if (argc != 2 || std::fegetround() != FE_TONEAREST) {
        return 2;
    }
    std::ifstream input(argv[1], std::ios::binary);
    const auto count = read_value<std::uint32_t>(input);
    const auto angles = read_value<std::uint32_t>(input);
    const auto scale = read_value<std::uint32_t>(input);
    const auto first = read_value<std::uint32_t>(input);
    const auto size = read_value<std::uint32_t>(input);
    const double contact = read_value<double>(input);
    const double offset = read_value<double>(input);
    const auto nodes = read_vector(input, count);
    const auto weights = read_vector(input, count);
    const auto cos_defects = read_vector(input, angles);
    const Primitive primitive{contact, static_cast<double>(scale), first,
                              read_vector(input, size), read_vector(input, size)};
    std::vector<double> gaps(count);
    for (std::size_t i = 0; i < count; ++i) {
        gaps[i] = projected_gap(nodes[i], offset);
    }
    long double booking = 0, angular = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const double r = nodes[i];
        for (std::size_t j = 0; j <= i; ++j) {
            const double s = nodes[j];
            if (weights[i] == 0 || weights[j] == 0) {
                continue;
            }
            const double weight = (i == j ? 1 : 2) * weights[i] * weights[j];
            const double near = (r - s) * (r - s), far = (r + s) * (r + s);
            const double h_near = primitive.h(near), h_far = primitive.h(far);
            booking += weight * ((gaps[i] + gaps[j]) * (h_far - h_near) +
                                 primitive.k(far) - primitive.k(near));
            if (angles) {
                double orientation = 0;
                const double cross = 2 * r * s;
                for (double defect : cos_defects) {
                    orientation += primitive.h(near + cross * defect);
                }
                angular += weight * ((2 * h_far + h_near) / 3 - orientation / angles);
            }
        }
    }
    std::cout << std::hexfloat << static_cast<double>((8.L / 6) * booking) << ' '
              << static_cast<double>(8 * angular) << '\n';
}
