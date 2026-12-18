#pragma once

#include "AreaCorrection.hpp"
#include <Eigen/Sparse>
#include <numeric>

namespace ex48 {

inline double area(Grid grid, const Field& c) {
  return double(std::accumulate(c.begin(), c.end(), 0.L)*grid.cellArea());
}

inline Field fractions(Grid grid, const Field& psi) {
  Field result(grid.cells());
  for (unsigned k = 0; k < grid.cells(); ++k)
    result[k] = integrate(psi, grid.element(k), Moments::Volume).fraction;
  return result;
}

inline Error measure(Grid g, const Field& color, const Field& target) {
  Error e;
  e.total = area(g, color);
  for (unsigned k = 0; k < g.cells(); ++k) {
    const double r = std::abs(color[k] - target[k]);
    e.l1 += g.cellArea()*r;
    e.maximum = std::max(e.maximum, r);
    e.squared += r*r;
  }
  return e;
}

class Reconstruction {
  static constexpr double localTolerance = 1.e-8;
  Grid grid;
  Field inverseSqrtMass;

  // Minimize the lumped L2 norm of the TOTAL correction p at each
  // linearization: J p = J q - r, q = predictor - current.
  // Eliminate p using a row-scaled Schur complement on cut cells.
  bool candidate(const Field& predictor, const Field& current, const Field& target,
                 Field& next, double& slope) const {
    using Sparse = Eigen::SparseMatrix<double>;
    std::vector<Eigen::Triplet<double>> entries;
    Field rhs;
    slope = 0.;
    for (unsigned k = 0; k < grid.cells(); ++k) {
      const auto ids = grid.element(k);
      const auto cut = integrate(current, ids, Moments::Nodal);
      double norm = 0., b = target[k] - cut.fraction;
      for (unsigned i = 0; i < 9; ++i) {
        const double derivative = cut.jacobian[i];
        slope += derivative*grid.cellArea();
        b += derivative*(predictor[ids[i]] - current[ids[i]]);
        const double a = derivative*inverseSqrtMass[ids[i]];
        norm += a*a;
      }
      // A pure cell has no interface derivative. It still participates
      // in the merit function, diagnostics and the global area check.
      if (norm == 0.) continue;
      norm = std::sqrt(norm);
      for (unsigned i = 0; i < 9; ++i)
        entries.emplace_back(rhs.size(), ids[i], cut.jacobian[i]*inverseSqrtMass[ids[i]]/norm);
      rhs.push_back(b/norm);
    }
    if (rhs.empty()) return false;
    Sparse a(rhs.size(), grid.nodes());
    a.setFromTriplets(entries.begin(), entries.end());
    Sparse schur = a*a.transpose();
    // Regularize coincident/tiny cuts after row normalization.
    for (int i = 0; i < schur.rows(); ++i) schur.coeffRef(i,i) += 1.e-12;
    Eigen::SimplicialLDLT<Sparse> factor(schur);
    if (factor.info() != Eigen::Success) return false;
    const Eigen::VectorXd multiplier = factor.solve(Eigen::Map<Eigen::VectorXd>(rhs.data(), rhs.size()));
    const Eigen::VectorXd p = a.transpose()*multiplier;
    if (!p.allFinite()) return false;
    next.resize(grid.nodes());
    for (unsigned i = 0; i < grid.nodes(); ++i)
      next[i] = predictor[i] - inverseSqrtMass[i]*p[i];
    return true;
  }

public:
  explicit Reconstruction(Grid g) : grid(g), inverseSqrtMass(g.nodes()) {
    // Row sums of the consistent Q2 mass matrix, assembled on shared nodes.
    const auto& ref = CutFemLevelSetData::GetUnitReferenceNodes(QUAD);
    for (unsigned k = 0; k < g.cells(); ++k) {
      const auto ids = g.element(k);
      for (unsigned i = 0; i < 9; ++i) {
        const double wx = ref[i][0] == .5L ? 4. : 1.;
        const double wy = ref[i][1] == .5L ? 4. : 1.;
        inverseSqrtMass[ids[i]] += wx*wy*g.cellArea()/36.;
      }
    }
    for (double& weight : inverseSqrtMass) weight = 1./std::sqrt(weight);
  }

  Report correct(Field& psi, const Field& target, Correction mode = Correction::Local) const {
    if (!needsColor(mode)) throw std::invalid_argument("Local reconstruction requires cell targets");
    Report report;
    report.before = report.after = measure(grid, fractions(grid, psi), target);
    const Field predictor = psi;
    Field next, trial(psi.size());
    double slope = 0.;
    const double wanted = area(grid, target);
    const auto converged = [&] {
      return report.after.maximum <= localTolerance &&
             std::abs(report.after.total - wanted) <= areaTolerance;
    };
    for (unsigned step = 0; step < 6 && !converged(); ++step) {
      if (!candidate(predictor, psi, target, next, slope)) break;
      bool accepted = false;
      for (double alpha = 1.; alpha >= 1./64.; alpha *= .5) {
        for (unsigned i = 0; i < psi.size(); ++i)
          trial[i] = psi[i] + alpha*(next[i] - psi[i]);
        const auto err = measure(grid, fractions(grid, trial), target);
        if (err.squared < report.after.squared) {
          psi.swap(trial);
          report.after = err;
          ++report.iterations;
          accepted = true;
          break;
        }
        ++report.backtracks;
      }
      if (!accepted) break;
    }
    // A decrease in the residual alone does not bound the nodal change.
    // In guarded mode discard the entire local trial if either test fails.
    if (mode == Correction::Guarded && !converged()) {
      psi = predictor;
      report.after = report.before;
      report.rolledBack = true;
    }
    if (report.rolledBack) slope = integrateArea(grid, psi, true).slope;
    closeArea(grid, psi, wanted, slope, report);
    if (report.shift != 0.) report.after = measure(grid, fractions(grid, psi), target);
    report.localConverged = report.after.maximum <= localTolerance;
    for (unsigned i = 0; i < psi.size(); ++i)
      report.maxChange = std::max(report.maxChange, std::abs(psi[i]-predictor[i]));
    return report;
  }
};

} // namespace ex48
