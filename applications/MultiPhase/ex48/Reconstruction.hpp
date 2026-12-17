#pragma once

#include "Q2Cut.hpp"
#include <Eigen/Sparse>
#include <numeric>

namespace ex48 {

inline double area(Grid grid, const Field& c) {
  return double(std::accumulate(c.begin(), c.end(), 0.L)*grid.cellArea());
}

inline Field fractions(Grid grid, const Field& psi) {
  Field result(grid.cells());
  for (unsigned k = 0; k < grid.cells(); ++k)
    result[k] = integrate(psi, grid.element(k), false).fraction;
  return result;
}

struct Error {
  double total = 0., l1 = 0., maximum = 0., squared = 0.;
};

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

struct Report {
  Error before, after;
  unsigned iterations = 0, backtracks = 0, closureSteps = 0;
  double shift = 0., maxChange = 0.;
  bool localConverged = false, rolledBack = false;
};

enum class Correction { Off, Local, Global, Guarded };

inline const char* modeName(Correction mode) {
  if (mode == Correction::Off) return "off";
  if (mode == Correction::Global) return "global";
  if (mode == Correction::Guarded) return "guarded";
  return "on";
}

class Reconstruction {
  static constexpr double localTolerance = 1.e-8;
  static constexpr double areaTolerance = 1.e-12;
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
      const auto cut = integrate(current, ids, true);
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

  // Local constraints can be incompatible when a cut disappears. In
  // that case close only the remaining global defect by a scalar shift.
  // Keep the best trial and always remeasure every local residual.
  void closeArea(Field& psi, const Field& target, double slope, Report& report) const {
    const double wanted = area(grid, target);
    double defect = report.after.total - wanted;
    if (std::abs(defect) <= areaTolerance) return;
    const auto bounds = std::minmax_element(psi.begin(), psi.end());
    double lo = *bounds.first, hi = *bounds.second;
    double shift = 0.;
    Field trial(psi.size());
    for (unsigned step = 0; step < 48; ++step) {
      if (defect > 0.) lo = shift;
      else hi = shift;
      double s = slope < 0. ? shift - defect/slope : (lo+hi)*.5;
      if (!(lo < s && s < hi)) s = .5*(lo+hi);
      for (unsigned i = 0; i < psi.size(); ++i) trial[i] = psi[i] - s;
      const auto err = measure(grid, fractions(grid, trial), target);
      ++report.closureSteps;
      const double d = err.total - wanted;
      if (std::abs(d) < std::abs(report.after.total - wanted)) {
        report.after = err;
        report.shift = s;
      }
      if (std::abs(d) <= areaTolerance || s == shift) break;
      slope = (d - defect)/(s - shift);
      shift = s;
      defect = d;
    }
    for (double& value : psi) value -= report.shift;
    if (std::abs(report.after.total - wanted) > areaTolerance)
      throw std::runtime_error("Unable to recover the conservative bubble area");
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
    Report report;
    report.before = report.after = measure(grid, fractions(grid, psi), target);
    if (mode == Correction::Off) return report;
    const Field predictor = psi;
    Field next, trial(psi.size());
    double slope = 0.;
    const double wanted = area(grid, target);
    const auto converged = [&] {
      return report.after.maximum <= localTolerance &&
             std::abs(report.after.total - wanted) <= areaTolerance;
    };
    for (unsigned step = 0; mode != Correction::Global && step < 6 && !converged(); ++step) {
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
    if (mode == Correction::Global || report.rolledBack) {
      slope = 0.;
      // A constant shift is the sum of all nodal directions by partition
      // of unity. Only the scalar area constraint is active in this control.
      for (unsigned k = 0; k < grid.cells(); ++k) {
        const auto cut = integrate(psi, grid.element(k), true);
        for (double d : cut.jacobian) slope += d*grid.cellArea();
      }
    }
    closeArea(psi, target, slope, report);
    report.localConverged = report.after.maximum <= localTolerance;
    for (unsigned i = 0; i < psi.size(); ++i)
      report.maxChange = std::max(report.maxChange, std::abs(psi[i]-predictor[i]));
    return report;
  }
};

} // namespace ex48
