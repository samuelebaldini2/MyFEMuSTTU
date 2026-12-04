#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <unordered_map>
#include <utility>
#include <vector>

namespace boundary_transport {

using Scalar = long double;
using Row = std::array<Scalar,9>;
using SparseRow = std::map<unsigned,Scalar>;
using Correction = std::unordered_map<unsigned,Scalar>;

inline std::array<Scalar,3> QuadraticLagrange(const Scalar t) {
  return {{(1-t)*(1-2*t), t*(2*t-1), 4*t*(1-t)}};
}

// Bernstein control rows for a quadratic restricted to [a,b].
inline std::array<std::array<Scalar,3>,3> LineControlRows(const Scalar a, const Scalar b) {
  const auto left = QuadraticLagrange(a), right = QuadraticLagrange(b), mid = QuadraticLagrange((a+b)/2);
  std::array<std::array<Scalar,3>,3> rows = {{left,{},right}};
  for(unsigned i = 0; i < 3; ++i) rows[1][i] = 2*mid[i]-(left[i]+right[i])/2;
  return rows;
}

// FEMuS LINE3/QUAD9 ordering. Tensor-product subdivision makes the
// constraints less restrictive than requiring positivity of the parent controls.
inline std::vector<Row> TraceControlRows(const unsigned dim, const unsigned pieces = 4) {
  std::vector<Row> rows;
  const unsigned ix[9] = {0,1,1,0,2,1,2,0,2};
  const unsigned iy[9] = {0,0,1,1,0,2,1,2,2};
  for(unsigned p = 0; p < pieces; ++p) {
    const auto x = LineControlRows(Scalar(p)/pieces,Scalar(p+1)/pieces);
    if(dim == 1) {
      for(unsigned i = 0; i < 3; ++i) { Row r = {}; for(unsigned k = 0; k < 3; ++k) r[k] = x[i][k]; rows.push_back(r); }
      continue;
    }
    for(unsigned q = 0; q < pieces; ++q) {
      const auto y = LineControlRows(Scalar(q)/pieces,Scalar(q+1)/pieces);
      for(unsigned i = 0; i < 3; ++i) for(unsigned j = 0; j < 3; ++j) {
        Row r = {};
        for(unsigned k = 0; k < 9; ++k) r[k] = x[i][ix[k]]*y[j][iy[k]];
        rows.push_back(r);
      }
    }
  }
  return rows;
}

struct Inequality {
  SparseRow row;
  Scalar rhs = 0, tolerance = 0, norm2 = 0, dual = 0;
};

inline Scalar Dot(const SparseRow& row, const Correction& x) {
  Scalar result = 0;
  for(const auto& a : row) { const auto it = x.find(a.first); if(it != x.end()) result += a.second*it->second; }
  return result;
}

// Dykstra's half-space projections in independent nodal-DOF space.
// Returns a feasible correction (not a claim of an exact optimizer).
inline bool ProjectInequalities(std::vector<Inequality>& constraints, Correction& x, const unsigned maxSweeps = 1000) {
  x.clear();
  for(auto& c : constraints) {
    c.norm2 = c.dual = 0;
    for(const auto& a : c.row) c.norm2 += a.second*a.second;
    if(!std::isfinite(c.norm2) || !std::isfinite(c.rhs) || !std::isfinite(c.tolerance)) return false;
    if(c.norm2 == 0 && c.rhs > c.tolerance) return false;
  }
  auto feasible = [&]() {
    for(const auto& c : constraints) { const Scalar v = Dot(c.row,x); if(!std::isfinite(v) || v < c.rhs-c.tolerance) return false; }
    return true;
  };
  if(feasible()) return true;
  for(unsigned sweep = 0; sweep < maxSweeps; ++sweep) {
    bool stationary = true;
    for(auto& c : constraints) {
      if(c.norm2 == 0) continue;
      const Scalar y = Dot(c.row,x)+c.dual*c.norm2;
      const Scalar correction = std::max(Scalar(0),(c.rhs-y)/c.norm2);
      const Scalar change = c.dual+correction;
      if(!std::isfinite(change)) return false;
      c.dual = -correction;
      if(std::abs(change)*std::sqrt(c.norm2) > c.tolerance) stationary = false;
      if(change != 0) for(const auto& a : c.row) x[a.first] += change*a.second;
    }
    if(stationary && feasible()) return true;
  }
  return feasible();
}

} // namespace boundary_transport
