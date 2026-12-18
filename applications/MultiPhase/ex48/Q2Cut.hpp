#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>
#include "CutFemPreparedMoments.hpp"

namespace ex48 {

using Field = std::vector<double>;
using Nodes = std::array<unsigned, 9>;

struct Grid {
  unsigned nx, ny;
  double hx, hy;
  Grid(unsigned x, unsigned y, double dx, double dy) : nx(x), ny(y), hx(dx), hy(dy) {}
  Grid(unsigned x, unsigned y, double h) : Grid(x,y,h,h) {}
  Grid coarsen(unsigned ratio) const {
    if (!ratio || nx % ratio || ny % ratio)
      throw std::invalid_argument("Nonconforming face grid");
    return {nx/ratio, ny/ratio, hx*ratio, hy*ratio};
  }
  double cellArea() const { return hx*hy; }

  unsigned cells() const { return nx * ny; }
  unsigned nodes() const { return (2*nx + 1) * (2*ny + 1); }
  unsigned node(unsigned x, unsigned y) const { return x + (2*nx + 1)*y; }

  Nodes element(unsigned cell) const {
    const unsigned x = 2*(cell % nx), y = 2*(cell / nx);
    Nodes ids;
    const auto& ref = CutFemLevelSetData::GetUnitReferenceNodes(QUAD);
    for (unsigned i = 0; i < ids.size(); ++i)
      ids[i] = node(x + unsigned(2*ref[i][0]), y + unsigned(2*ref[i][1]));
    return ids;
  }
};

enum class Moments { Volume, UniformShift, Nodal };

struct Cut {
  double fraction = 0.;
  std::array<double, 9> jacobian = {};
  double shiftDerivative = 0.;
};

// A cheap sufficient sign certificate, including interior extrema.
// The 1D sum of absolute Q2 basis values is <= 5/4, hence <= 25/16
// on a square. Centering the nodal range gives a strict sign whenever
// the larger magnitude is less than four times the smaller one.
template<std::size_t N>
inline int strictPhase(const Field& psi, const std::array<unsigned, N>& ids) {
  double lo = psi[ids[0]], hi = lo;
  for (auto i : ids) {
    if (!std::isfinite(psi[i])) throw std::runtime_error("Nonfinite level set");
    lo = std::min(lo, psi[i]);
    hi = std::max(hi, psi[i]);
  }
  if (lo > 0. && hi < 4*lo) return 1;
  if (hi < 0. && lo > 4*hi) return -1;
  return 0;
}

// Reference moments on an already classified cut. Delta entries
// use the normalized polynomial, so divide them by the field scale.
inline std::vector<long double> rawMoments(const CutFemLevelSetData& field,
                                             unsigned degree, bool linearize,
                                             const std::vector<unsigned char>& request) {
  using namespace FELevelSetMoments;
  const long double scale = field.GetNormalizationScale();
  PreparedPlane plane;
  plane.Bind(field, scale, false, false, -1, nullptr, 0, nullptr);
  const auto boundaries = plane.Boundaries();
  const std::array<long double, 5> unit = {0, 1, 0, 1, 1};
  std::vector<long double> moments, errors;
  unsigned evaluations = 0, accepted = 0, selected = 0;
  PlanarEndpointIntegration::Integrate(PlanarCoefficients(field, scale),
      degree, false, linearize, 1.e-12L, 1.e-12L*scale, 1.e-11L, 28, 200000,
      moments, errors, evaluations, accepted, selected, nullptr, &unit, &request,
      0, false, &boundaries, OuterQuadratureRules(), false, -1, &plane);
  if (!std::isfinite(moments[0]) || moments[0] < -1.e-10 || moments[0] > 1.+1.e-10)
    throw std::runtime_error("Invalid QUAD9 phase fraction");
  return moments;
}

// psi is positive inside both bubbles. The affine map's determinant divides out
// of both the fraction and its derivative with respect to q in psi* - q.
inline Cut integrate(const Field& psi, const Nodes& ids, Moments kind) {
  using namespace FELevelSetMoments;
  const int phase = strictPhase(psi, ids);
  if (phase) return Cut{phase > 0 ? 1. : 0., {}};
  Field local(9);
  for (unsigned i = 0; i < 9; ++i) local[i] = psi[ids[i]];
  const CutFemLevelSetData field(QUAD, local, 1, CutFemLevelSetData::Detection::Precise);
  Cut cut;
  if (field.GetPhase() != 0) {
    cut.fraction = field.GetPhase() > 0 ? 1. : 0.;
    return cut;
  }

  // The uniform direction is sum_i N_i = 1. Its derivative only
  // needs delta_00 in addition to H_00, both in the same cut pass.
  const bool linearize = kind != Moments::Volume;
  const unsigned degree = kind == Moments::Nodal ? 4 : 0;
  const unsigned count = (degree+1)*(degree+2)/2;
  std::vector<unsigned char> request(2*count, 0);
  request[0] = 1;
  if (kind == Moments::UniformShift) request[count] = 1;
  if (kind == Moments::Nodal)
    for (unsigned i = 0; i <= 2; ++i)
      for (unsigned j = 0; j <= 2; ++j)
        request[count + ReferenceMomentIndex2D(degree, i, j)] = 1;

  const auto moments = rawMoments(field, degree, linearize, request);
  const long double scale = field.GetNormalizationScale();
  cut.fraction = std::max(0., std::min(1., double(moments[0])));
  if (!linearize) return cut;
  if (kind == Moments::UniformShift) {
    // Undo the level-set normalization. The plain delta already
    // includes the inverse gradient, and psi is corrected by -q.
    cut.shiftDerivative = -moments[count]/scale;
    if (!std::isfinite(cut.shiftDerivative)) throw std::runtime_error("Singular QUAD9 interface");
    return cut;
  }

  // Coefficients of the three unit-interval Lagrange polynomials.
  constexpr int basis[3][3] = {{1,-3,2}, {0,4,-4}, {0,-1,2}};
  const auto& ref = CutFemLevelSetData::GetUnitReferenceNodes(QUAD);
  for (unsigned n = 0; n < 9; ++n) {
    const auto& x = basis[unsigned(2*ref[n][0])];
    const auto& y = basis[unsigned(2*ref[n][1])];
    long double integral = 0.;
    for (unsigned i = 0; i <= 2; ++i)
      for (unsigned j = 0; j <= 2; ++j)
        integral += x[i]*y[j]*moments[count + ReferenceMomentIndex2D(degree, i, j)];
    cut.jacobian[n] = -integral / scale;
    if (!std::isfinite(cut.jacobian[n])) throw std::runtime_error("Singular QUAD9 interface");
  }
  return cut;
}

} // namespace ex48
