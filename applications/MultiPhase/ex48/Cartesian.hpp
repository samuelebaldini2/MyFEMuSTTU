#pragma once

#include "Flow.hpp"
#include "Characteristics.hpp"
#include <numeric>

namespace ex48 {

// Same planar fit and cut weights as ComputeLevelSetDiagnostics. The
// affine Jacobian is constant. Integrate pure cells by tensor Simpson.
inline LevelSetDiagnostics bubbleDiagnostics(Grid g, const Field& psi,
                                              const Field& u, const Field& v, Field& mask) {
  LevelSetDiagnostics out;
  out.barycenter.assign(2, 0.);
  out.meanVelocity.assign(2, 0.);
  const auto* fe = fem.GetFiniteElement(QUAD, 2);
  const unsigned n = fe->GetGaussPointNumber();
  auto rule = fe->GetGaussRule();
  std::vector<const double*> xg{rule.GetGaussCoordinatePointer(0),rule.GetGaussCoordinatePointer(1)};
  Field local(9), values(n), volume(n), surface(n), plane;
  for (unsigned k = 0; k < g.cells(); ++k) {
    const auto ids = g.element(k);
    const double x = (k%g.nx + .5)*g.hx, y = (k/g.nx + .5)*g.hy;
    int sign = strictPhase(psi, ids);
    if (!sign) {
      for (unsigned i = 0; i < 9; ++i) local[i] = psi[ids[i]];
      sign = ClassifyTwoPhaseCell(QUAD, local);
    }
    mask[k] = .5*(1+sign);
    if (sign < 0) continue;
    if (sign > 0) {
      out.innerArea += g.cellArea();
      out.barycenter[0] += g.cellArea()*x;
      out.barycenter[1] += g.cellArea()*y;
      for (unsigned i = 0; i < 9; ++i) {
        const double w = g.cellArea()*(i < 4 ? 1 : i < 8 ? 4 : 16)/36.;
        out.meanVelocity[0] += w*u[ids[i]];
        out.meanVelocity[1] += w*v[ids[i]];
      }
      continue;
    }
    for (unsigned q = 0; q < n; ++q)
      values[q] = std::inner_product(local.begin(),local.end(),fe->GetPhi(q),0.);
    BestFitLinearInterpolation(xg, values, plane);
    const double constant = plane[2];
    plane.resize(2);
    cfw[QUAD]->GetWeightWithMap(0,plane,constant,volume);
    cfw[QUAD]->GetWeightWithMap(-1,plane,constant,surface);
    const double grad = std::hypot(2*plane[0]/g.hx,2*plane[1]/g.hy);
    for (unsigned q = 0; q < n; ++q) {
      const double w = fe->GetGaussWeight(q)*g.cellArea()/4.;
      const double inner = w*volume[q];
      out.innerArea += inner;
      out.interfaceLength += w*surface[q]*grad;
      out.barycenter[0] += inner*(x + .5*g.hx*xg[0][q]);
      out.barycenter[1] += inner*(y + .5*g.hy*xg[1][q]);
      for (unsigned i = 0; i < 9; ++i) {
        out.meanVelocity[0] += inner*fe->GetPhi(q)[i]*u[ids[i]];
        out.meanVelocity[1] += inner*fe->GetPhi(q)[i]*v[ids[i]];
      }
    }
  }
  if (!(out.innerArea > 0. && out.interfaceLength > 0.))
    throw std::runtime_error("Invalid planar bubble diagnostics");
  out.totalArea = g.cells()*g.cellArea();
  out.outerArea = out.totalArea-out.innerArea;
  for (unsigned i = 0; i < 2; ++i) {
    out.meanVelocity[i] /= out.innerArea;
    out.barycenter[i] /= out.innerArea;
  }
  out.circularity = 2*std::sqrt(std::acos(-1.)*out.innerArea)/out.interfaceLength;
  return out;
}

} // namespace ex48
