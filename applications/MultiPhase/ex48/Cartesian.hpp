#pragma once

#include "Flow.hpp"
#include "Q2Cut.hpp"
#include <numeric>

namespace ex48 {

// Evaluate a QUAD9 field in cell coordinates. The velocity prolonged
// from levelC represents the same biquadratic on every child.
inline double sampleQ2(Grid g, const Field& field, double x, double y) {
  if (!(x >= -1.e-10 && x <= g.nx+1.e-10 && y >= -1.e-10 && y <= g.ny+1.e-10))
    throw std::runtime_error("RB departure point outside the closed domain");
  x = std::max(0., std::min(double(g.nx), x));
  y = std::max(0., std::min(double(g.ny), y));
  const unsigned i = std::min(unsigned(x), g.nx-1), j = std::min(unsigned(y), g.ny-1);
  x -= i;
  y -= j;
  const auto line = [](double s, double a, double b, double c) {
    return a + s*((4*b-3*a-c) + 2*s*(a-2*b+c));
  };
  const auto row = [&](unsigned k) {
    const unsigned id = g.node(2*i, 2*j+k);
    return line(x, field[id], field[id+1], field[id+2]);
  };
  return line(y, row(0), row(1), row(2));
}

// Frozen midpoint velocity, backward RK4, as in ProjectSolution.
// Cartesian indexing avoids a distributed point search for every stage.
inline Field advect(Grid g, const Field& psi, const Field& u, const Field& v, double dt) {
  Field result(g.nodes());
  for (unsigned j = 0; j <= 2*g.ny; ++j) {
    for (unsigned i = 0; i <= 2*g.nx; ++i) {
      const auto id = g.node(i,j);
      const double x = .5*i, y = .5*j;
      const double a = -dt/g.hx, b = -dt/g.hy;
      const double k1 = a*u[id], l1 = b*v[id];
      const double k2 = a*sampleQ2(g,u,x+.5*k1,y+.5*l1);
      const double l2 = b*sampleQ2(g,v,x+.5*k1,y+.5*l1);
      const double k3 = a*sampleQ2(g,u,x+.5*k2,y+.5*l2);
      const double l3 = b*sampleQ2(g,v,x+.5*k2,y+.5*l2);
      const double k4 = a*sampleQ2(g,u,x+k3,y+l3);
      const double l4 = b*sampleQ2(g,v,x+k3,y+l3);
      result[id] = sampleQ2(g,psi,x+(k1+2*k2+2*k3+k4)/6.,y+(l1+2*l2+2*l3+l4)/6.);
    }
  }
  return result;
}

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
