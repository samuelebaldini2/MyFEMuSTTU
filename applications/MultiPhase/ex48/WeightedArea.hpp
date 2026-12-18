#pragma once

#include "AreaCorrection.hpp"
#include "SpaceTimeFlux.hpp"
#include <numeric>

namespace ex48 {

struct Balance {
  Report correction;
  double start = 0., transported = 0., provisional = 0., excess = 0.;
  double temporalL1 = 0., maxLocalShift = 0.;
  Error scalar;
  Field target, original, accepted;
};

// Keep phase areas on the velocity grid, where fluxes across all internal
// child faces cancel. Re-anchor the color to the accepted geometry after
// each operation. In particular, reinitialization never contributes to
// the measured advective defect.
class WeightedArea {
  Grid fine, coarse;
  unsigned ratio;
  SpaceTimeFlux flux;
  Field previous;
  double initial;

  Field patches(const Field& psi, Field* sensitivity = nullptr) const {
    Field out(coarse.cells());
    if (sensitivity) sensitivity->assign(coarse.cells(),0.);
    const auto kind = sensitivity ? Moments::UniformShift : Moments::Volume;
    for (unsigned k = 0; k < fine.cells(); ++k) {
      const auto cut = integrate(psi, fine.element(k), kind);
      const unsigned p = k % fine.nx / ratio + coarse.nx*(k / fine.nx / ratio);
      out[p] += fine.cellArea()*cut.fraction;
      if (sensitivity) (*sensitivity)[p] -= fine.cellArea()*cut.shiftDerivative;
    }
    return out;
  }

  static double total(const Field& values) {
    return std::accumulate(values.begin(),values.end(),0.L);
  }

  static Error measureAreas(const Field& areas, const Field& target) {
    Error e;
    e.total = total(areas);
    for (unsigned k = 0; k < areas.size(); ++k) {
      const double r = std::abs(areas[k]-target[k]);
      e.l1 += r;
      e.maximum = std::max(e.maximum, r);
    }
    return e;
  }

  // Centered cubic B-spline in patch coordinates.
  static double kernel(double x) {
    x = std::abs(x);
    if (x >= 2.) return 0.;
    if (x >= 1.) return (2.-x)*(2.-x)*(2.-x)/6.;
    return 2./3. - x*x*(1.-.5*x);
  }

  // Smooth the signed area and sensitivity separately. With Psi > 0
  // inside, a positive deficit calls for an increase of Psi.
  Field localIncrement(const Balance& b, const Field& sensitivity) const {
    Field numerator(fine.nodes()), denominator(fine.nodes());
    const int stride = 2*ratio;
    unsigned active = 0;
    for (unsigned k = 0; k < coarse.cells(); ++k) {
      const double e = b.target[k]-b.original[k];
      const double s = sensitivity[k];
      if (s > 0.) ++active;
      if (!s && std::abs(e) < 1.e-14*coarse.cellArea()) continue;
      const int x = stride*(k % coarse.nx) + ratio, y = stride*(k / coarse.nx) + ratio;
      for (int j = std::max(0,y-2*stride+1); j <= std::min(int(2*fine.ny),y+2*stride-1); ++j) {
        const double wy = kernel(double(j-y)/stride);
        for (int i = std::max(0,x-2*stride+1); i <= std::min(int(2*fine.nx),x+2*stride-1); ++i) {
          const double w = wy*kernel(double(i-x)/stride);
          const unsigned a = fine.node(i,j);
          numerator[a] += w*e;
          denominator[a] += w*s;
        }
      }
    }
    // A small fraction of a typical cut-patch sensitivity keeps the
    // extrapolation finite near tangencies and away from the interface.
    const double eps = active ? .05*total(sensitivity)/active : 0.;
    for (unsigned i = 0; i < fine.nodes(); ++i)
      numerator[i] = eps > 0. && denominator[i] > 0. ? numerator[i]/(denominator[i]+eps) : 0.;
    return numerator;
  }

  Balance correct(Field& psi, Field target, bool audit, double temporalL1) {
    Balance b;
    b.temporalL1 = temporalL1;
    b.start = total(previous);
    b.target.swap(target);
    b.transported = total(b.target);
    if (std::abs(b.transported-b.start) > areaTolerance)
      throw std::runtime_error("Internal face transfers changed total phase area");
    // Record out-of-bounds target volume. Clipping would break cancellation.
    for (double volume : b.target)
      b.excess += std::max(0., std::max(-volume,volume-coarse.cellArea()));
    Field sensitivity;
    b.original = patches(psi, &sensitivity);
    if (audit) {
      Field uniform = psi;
      correctArea(fine, uniform, initial, Correction::Global);
      b.scalar = measureAreas(patches(uniform),b.target);
    }
    const auto delta = localIncrement(b,sensitivity);
    for (unsigned i = 0; i < fine.nodes(); ++i) {
      psi[i] += delta[i];
      b.maxLocalShift = std::max(b.maxLocalShift, std::abs(delta[i]));
    }
    auto& r = b.correction;
    r = correctArea(fine, psi, initial, Correction::Global);
    b.provisional = r.before.total;
    b.accepted = patches(psi);
    r.before = measureAreas(b.original,b.target);
    r.after = measureAreas(b.accepted,b.target);
    r.maxChange = 0.;
    for (double d : delta) r.maxChange = std::max(r.maxChange, std::abs(d-r.shift));
    if (std::abs(r.after.total-initial) > areaTolerance)
      throw std::runtime_error("Weighted area closure failed verification");
    previous = b.accepted;
    return b;
  }

public:
  WeightedArea(Grid g, unsigned r, const Field& start, double area)
    : fine(g), coarse(g.coarsen(r)), ratio(r),
      flux(g,r), previous(patches(start)), initial(area) {}

  Balance afterReinit(Field& psi, bool audit = false) {
    return correct(psi,previous,audit,0.);
  }

  Balance afterAdvection(const Field& start, Field& psi, const Field& u,
                         const Field& v, double dt, bool audit = false) {
    Field target = previous, twoSlabs;
    flux.advance(target, start, psi, u, v, dt, audit ? &twoSlabs : nullptr);
    const double temporalL1 = audit ? measureAreas(twoSlabs,target).l1 : 0.;
    return correct(psi,std::move(target),audit,temporalL1);
  }
};

} // namespace ex48
