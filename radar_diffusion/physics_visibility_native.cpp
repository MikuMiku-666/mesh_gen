#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {

inline double dot3(const double* a, const double* b) {
    return (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2];
}

inline void cross3(const double* a, const double* b, double* out) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

inline double angle_deg(double component, double norm) {
    const double ratio = std::max(-1.0, std::min(1.0, -component / norm));
    return std::asin(ratio) * 57.295779513082320876798154814105;
}

void include_projected_point(const double* point, double& min_b, double& max_b,
                             double& min_e, double& max_e) {
    const double norm = std::sqrt((point[0] * point[0] + point[1] * point[1])
                                  + point[2] * point[2]);
    const double b = angle_deg(point[0], norm);
    const double e = angle_deg(point[1], norm);
    min_b = std::min(min_b, b);
    max_b = std::max(max_b, b);
    min_e = std::min(min_e, e);
    max_e = std::max(max_e, e);
}

}  // namespace

extern "C" int physics_visibility_rasterize(
    const double* triangles,
    const std::uint8_t* front,
    const std::uint8_t* in_front,
    const double* radar,
    const double* directions,
    const std::uint8_t* feasible,
    int face_count,
    int n,
    double angle_limit_deg,
    double sub_step_deg,
    std::int32_t* pixel_face,
    double* depth) {
    if (!triangles || !front || !in_front || !radar || !directions || !feasible
            || !pixel_face || !depth || face_count < 0 || n <= 0
            || !(sub_step_deg > 0.0)) {
        return 1;
    }

    const int pixel_count = n * n;
    for (int face = 0; face < face_count; ++face) {
        const int vertex_base = face * 9;
        const int in_front_base = face * 3;
        if (!front[face]) {
            continue;
        }
        const bool any_in_front = in_front[in_front_base]
                || in_front[in_front_base + 1] || in_front[in_front_base + 2];
        if (!any_in_front) {
            continue;
        }

        const double* triangle = triangles + vertex_base;
        double relative[9];
        for (int vertex = 0; vertex < 3; ++vertex) {
            relative[3 * vertex] = triangle[3 * vertex] - radar[0];
            relative[3 * vertex + 1] = triangle[3 * vertex + 1] - radar[1];
            relative[3 * vertex + 2] = triangle[3 * vertex + 2] - radar[2];
        }

        int lo_b = 0;
        int hi_b = n - 1;
        int lo_e = 0;
        int hi_e = n - 1;
        const bool all_in_front = in_front[in_front_base]
                && in_front[in_front_base + 1] && in_front[in_front_base + 2];
        if (all_in_front) {
            double min_b = std::numeric_limits<double>::infinity();
            double max_b = -std::numeric_limits<double>::infinity();
            double min_e = std::numeric_limits<double>::infinity();
            double max_e = -std::numeric_limits<double>::infinity();
            for (int vertex = 0; vertex < 3; ++vertex) {
                include_projected_point(relative + 3 * vertex, min_b, max_b, min_e, max_e);
            }

            // Each edge's direction-cosine extrema occur at its endpoints or
            // where the derivative numerator becomes zero.
            const int edge_start[3] = {0, 1, 2};
            const int edge_end[3] = {1, 2, 0};
            for (int edge = 0; edge < 3; ++edge) {
                const double* start = relative + 3 * edge_start[edge];
                const double* end = relative + 3 * edge_end[edge];
                double delta[3] = {end[0] - start[0], end[1] - start[1],
                                   end[2] - start[2]};
                const double aa = dot3(start, start);
                const double ad = dot3(start, delta);
                const double dd = dot3(delta, delta);
                for (int axis = 0; axis < 2; ++axis) {
                    const double numerator = delta[axis] * aa - start[axis] * ad;
                    const double slope = delta[axis] * ad - start[axis] * dd;
                    if (slope != 0.0) {
                        const double t = -numerator / slope;
                        if (t > 0.0 && t < 1.0) {
                            const double point[3] = {
                                start[0] + t * delta[0],
                                start[1] + t * delta[1],
                                start[2] + t * delta[2],
                            };
                            include_projected_point(point, min_b, max_b, min_e, max_e);
                        }
                    }
                }
            }

            lo_b = static_cast<int>(std::floor((min_b + angle_limit_deg) / sub_step_deg)) - 1;
            hi_b = static_cast<int>(std::floor((max_b + angle_limit_deg) / sub_step_deg)) + 1;
            lo_e = static_cast<int>(std::floor((min_e + angle_limit_deg) / sub_step_deg)) - 1;
            hi_e = static_cast<int>(std::floor((max_e + angle_limit_deg) / sub_step_deg)) + 1;
            lo_b = std::max(lo_b, 0);
            hi_b = std::min(hi_b, n - 1);
            lo_e = std::max(lo_e, 0);
            hi_e = std::min(hi_e, n - 1);
        }
        if (lo_b > hi_b || lo_e > hi_e) {
            continue;
        }

        const double* v0 = triangle;
        const double* v1 = triangle + 3;
        const double* v2 = triangle + 6;
        const double e1[3] = {v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]};
        const double e2[3] = {v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]};
        const double s[3] = {radar[0] - v0[0], radar[1] - v0[1], radar[2] - v0[2]};
        double q[3];
        cross3(s, e1, q);
        const double q_dot_e2 = dot3(q, e2);

        for (int b = lo_b; b <= hi_b; ++b) {
            for (int e = lo_e; e <= hi_e; ++e) {
                const int pixel = b * n + e;
                if (!feasible[pixel]) {
                    continue;
                }
                const double* direction = directions + 3 * pixel;
                double h[3];
                cross3(direction, e2, h);
                const double det = dot3(h, e1);
                if (!(std::abs(det) > 1e-12)) {
                    continue;
                }
                const double inverse_det = 1.0 / det;
                const double u = inverse_det * dot3(h, s);
                const double v = inverse_det * dot3(direction, q);
                const double t = inverse_det * q_dot_e2;
                if (u >= -1e-7 && v >= -1e-7 && u + v <= 1.0 + 1e-7
                        && t > 1e-6 && t < depth[pixel]) {
                    depth[pixel] = t;
                    pixel_face[pixel] = face;
                }
            }
        }
    }
    return 0;
}
