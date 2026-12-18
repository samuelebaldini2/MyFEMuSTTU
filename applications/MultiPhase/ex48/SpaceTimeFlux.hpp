#pragma once

#include "Characteristics.hpp"
#include "FaceFluxes.hpp"

namespace ex48 {

// Integrate the positive part of the space-time Q2 trace against a
// frozen normal velocity. Coordinates are (edge position, elapsed time)
// on [0,1]^2. The caller supplies the edge length and time scaling.
inline double phaseFlux(const Field& trace, double left, double mid, double right) {
  using namespace FELevelSetMoments;
  constexpr Nodes all = {{0,1,2,3,4,5,6,7,8}};
  const double full = (left + 4*mid + right)/6.;
  const int sign = strictPhase(trace, all);
  if (sign) return sign > 0 ? full : 0.;
  if (std::all_of(trace.begin(), trace.end(), [](double x) { return x == 0.; }))
    return .5*full;
  const CutFemLevelSetData field(QUAD, trace, 1, CutFemLevelSetData::Detection::Precise);
  if (field.GetPhase()) return field.GetPhase() > 0 ? full : 0.;
  constexpr unsigned degree = 2;
  const auto i1 = ReferenceMomentIndex2D(degree,1,0);
  const auto i2 = ReferenceMomentIndex2D(degree,2,0);
  std::vector<unsigned char> request(12, 0);
  request[0] = request[i1] = request[i2] = 1;
  const auto h = rawMoments(field, degree, false, request);
  const double b = 4*mid-3*left-right, c = 2*(left-2*mid+right);
  const double integral = left*h[0] + b*h[i1] + c*h[i2];
  if (!std::isfinite(integral)) throw std::runtime_error("Invalid space-time flux");
  return integral;
}

class SpaceTimeFlux : private FaceFluxes {
  Grid fine;
  unsigned ratio;

  // Only velocity-element boundaries need intermediate characteristics.
  Field traceAt(const Field& start, const Field& u, const Field& v, double time) const {
    Field out(fine.nodes());
    for (unsigned j = 0; j <= 2*fine.ny; ++j) {
      const unsigned stride = j % (2*ratio) ? 2*ratio : 1;
      for (unsigned i = 0; i <= 2*fine.nx; i += stride)
        out[fine.node(i,j)] = advectNode(fine, start, u, v, time, i, j);
    }
    return out;
  }

  void transfer(Field& areas, const Field& u, const Field& v, const Eigen::VectorXd& p,
                const Field& start, const Field& mid, const Field& end, double dt) const {
    const Field* times[] = {&start, &mid, &end};
    const auto& ref = CutFemLevelSetData::GetUnitReferenceNodes(QUAD);
    Field trace(9);
    // Each coarse interior face is visited once with a single orientation.
    // Boundary fluxes vanish on the impermeable rising-bubble box.
    for (const auto& face : faces) {
      const unsigned stride = face.horizontal ? 1 : 2*fine.nx+1;
      const double length = face.horizontal ? fine.hx : fine.hy;
      const Field& normal = face.horizontal ? v : u;
      const double shift = (p[face.b] - p[face.a])/spacing(face);
      double flux = 0.;
      for (unsigned e = 0; e < ratio; ++e) {
        const unsigned k = face.first + 2*e*stride;
        for (unsigned i = 0; i < 9; ++i)
          trace[i] = (*times[unsigned(2*ref[i][1])])[k + stride*unsigned(2*ref[i][0])];
        flux += phaseFlux(trace, normal[k]+shift, normal[k+stride]+shift,
                          normal[k+2*stride]+shift);
      }
      flux *= length*dt;
      areas[face.a] -= flux;
      areas[face.b] += flux;
    }
  }

public:
  SpaceTimeFlux(Grid g, unsigned r) : FaceFluxes(g,r), fine(g), ratio(r) {}

  // Advance the geometric color for one step, in physical area units.
  // Optional two-slab estimate uses the same initial level set and velocity.
  void advance(Field& areas, const Field& start, const Field& end,
               const Field& u, const Field& v, double dt, Field* twoSlabs = nullptr) const {
    const auto p = potential(u, v);
    const auto mid = traceAt(start, u, v, .5*dt);
    if (twoSlabs) {
      *twoSlabs = areas;
      transfer(*twoSlabs, u, v, p, start, traceAt(start,u,v,.25*dt), mid, .5*dt);
      transfer(*twoSlabs, u, v, p, mid, traceAt(start,u,v,.75*dt), end, .5*dt);
    }
    transfer(areas, u, v, p, start, mid, end, dt);
  }
};

} // namespace ex48
