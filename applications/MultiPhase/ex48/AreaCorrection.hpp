#pragma once

#include "Q2Cut.hpp"

namespace ex48 {

constexpr double areaTolerance = 1.e-12;

struct Error {
  double total = 0., l1 = 0., maximum = 0., squared = 0.;
};

struct Report {
  Error before, after;
  unsigned iterations = 0, backtracks = 0, closureSteps = 0;
  double shift = 0., maxChange = 0.;
  bool localConverged = false, rolledBack = false;
};

enum class Correction { Off, Local, Global, Guarded, Weighted };

inline const char* modeName(Correction mode) {
  if (mode == Correction::Off) return "off";
  if (mode == Correction::Global) return "global";
  if (mode == Correction::Weighted) return "weighted";
  if (mode == Correction::Guarded) return "guarded";
  return "on";
}

inline bool needsColor(Correction mode) {
  return mode == Correction::Local || mode == Correction::Guarded;
}

struct AreaIntegral {
  double area, slope;
};

// Sum directly in reference cells. No cell fraction field or nodal
// Jacobian is required for a constant shift on the closed domain.
inline AreaIntegral integrateArea(Grid grid, const Field& psi, bool withSlope = false) {
  long double volume = 0., derivative = 0.;
  const auto kind = withSlope ? Moments::UniformShift : Moments::Volume;
  for (unsigned k = 0; k < grid.cells(); ++k) {
    const auto cut = integrate(psi, grid.element(k), kind);
    volume += cut.fraction;
    derivative += cut.shiftDerivative;
  }
  return {double(volume*grid.cellArea()), double(derivative*grid.cellArea())};
}

// Safeguarded Newton step, then secants. Trial cuts request H_00 only.
// Do not modify the predictor unless the scalar solve succeeds.
inline void closeArea(Grid grid, Field& psi, double wanted, double slope, Report& report) {
  double defect = report.after.total - wanted;
  if (std::abs(defect) <= areaTolerance) return;
  const auto bounds = std::minmax_element(psi.begin(), psi.end());
  // A Q2 extremum can lie beyond all nodal values. Enclose it using
  // the 25/16 bound on the sum of absolute reference shape functions.
  const double margin = (25./16.-1.) * .5 * (*bounds.second - *bounds.first);
  double lo = std::min(0., *bounds.first-margin), hi = std::max(0., *bounds.second+margin);
  double shift = 0.;
  Field trial(psi.size());
  for (unsigned step = 0; step < 48; ++step) {
    if (defect > 0.) lo = shift;
    else hi = shift;
    double s = slope < 0. ? shift - defect/slope : (lo+hi)*.5;
    if (!(lo < s && s < hi)) s = .5*(lo+hi);
    for (unsigned i = 0; i < psi.size(); ++i) trial[i] = psi[i] - s;
    const double area = integrateArea(grid, trial).area;
    ++report.closureSteps;
    const double d = area - wanted;
    if (std::abs(d) <= areaTolerance) {
      psi.swap(trial);
      report.after.total = area;
      report.shift = s;
      report.maxChange = std::abs(s);
      return;
    }
    if (s == shift) break;
    slope = (d - defect)/(s - shift);
    shift = s;
    defect = d;
  }
  throw std::runtime_error("Unable to recover the target bubble area");
}

inline Report correctArea(Grid grid, Field& psi, double initial, Correction mode) {
  if (mode != Correction::Global && mode != Correction::Off) throw std::invalid_argument("Expected global or off");
  Report report;
  const auto predictor = integrateArea(grid, psi, mode == Correction::Global);
  report.before.total = report.after.total = predictor.area;
  if (mode == Correction::Global) closeArea(grid, psi, initial, predictor.slope, report);
  return report;
}

} // namespace ex48
