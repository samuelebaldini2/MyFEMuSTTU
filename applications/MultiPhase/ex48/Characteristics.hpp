#pragma once

#include "Q2Cut.hpp"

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
inline double advectNode(Grid g, const Field& psi, const Field& u, const Field& v,
                         double dt, unsigned i, unsigned j) {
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
  return sampleQ2(g,psi,x+(k1+2*k2+2*k3+k4)/6.,y+(l1+2*l2+2*l3+l4)/6.);
}

inline Field advect(Grid g, const Field& psi, const Field& u, const Field& v, double dt) {
  Field result(g.nodes());
  for (unsigned j = 0; j <= 2*g.ny; ++j) {
    for (unsigned i = 0; i <= 2*g.nx; ++i) {
      result[g.node(i,j)] = advectNode(g, psi, u, v, dt, i, j);
    }
  }
  return result;
}

} // namespace ex48
