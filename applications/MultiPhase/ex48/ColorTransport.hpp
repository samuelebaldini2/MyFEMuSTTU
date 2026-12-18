#pragma once

#include "FaceFluxes.hpp"

namespace ex48 {

// Fluxes below are integrated over dt and divided by hx*hy. A positive
// flux moves phase from cell a to its right or upper neighbor b.
class ColorTransport : private FaceFluxes {
  struct Flux {
    double volume, phase;
  };
  std::vector<Flux> fluxes(const Field& u, const Field& v, const Field& oldPsi,
                           const Field& predicted, double dt) const {
    const auto p = potential(u, v);
    std::vector<Flux> result;
    result.reserve(faces.size());
    for (const Face& f : faces) {
      const auto& w = f.horizontal ? v : u;
      const double shift = (p[f.b] - p[f.a])/spacing(f);
      const double l = w[f.first]+shift, m = w[f.middle]+shift, r = w[f.last]+shift;
      const double phase = .5*(aperture(f, oldPsi, l,m,r) + aperture(f, predicted, l,m,r));
      result.push_back({dt/spacing(f) * (l+4*m+r)/6., dt/spacing(f) * phase});
    }
    return result;
  }

  // Flux-corrected transport. First take a bounded upwind step. Limit
  // geometric antidiffusion using both cells' available mass and space.
  void substep(Field& color, const std::vector<Flux>& flux, unsigned steps) const {
    Field low = color, plus(grid.cells()), minus(grid.cells()), anti(faces.size());
    for (unsigned i = 0; i < faces.size(); ++i) {
      const Face& f = faces[i];
      const double q = flux[i].volume/steps;
      const double up = q * color[q >= 0. ? f.a : f.b];
      low[f.a] -= up;
      low[f.b] += up;
      anti[i] = flux[i].phase/steps - up;
      plus[anti[i] >= 0. ? f.b : f.a] += std::abs(anti[i]);
      minus[anti[i] >= 0. ? f.a : f.b] += std::abs(anti[i]);
    }
    for (unsigned k = 0; k < grid.cells(); ++k) {
      if (plus[k] > 0.) plus[k] = std::max(0., std::min(1., (1.-low[k])/plus[k]));
      if (minus[k] > 0.) minus[k] = std::max(0., std::min(1., low[k]/minus[k]));
    }
    for (unsigned i = 0; i < faces.size(); ++i) {
      const Face& f = faces[i];
      const double limit = anti[i] > 0. ? std::min(minus[f.a], plus[f.b])
                                       : std::min(minus[f.b], plus[f.a]);
      low[f.a] -= limit*anti[i];
      low[f.b] += limit*anti[i];
    }
    for (double c : low)
      if (!std::isfinite(c) || c < -1.e-10 || c > 1.+1.e-10)
        throw std::runtime_error("Color bound violation");
    color.swap(low);
  }

public:
  explicit ColorTransport(Grid g) : FaceFluxes(g, 1) {}

  unsigned advance(Field& color, const Field& u, const Field& v, const Field& oldPsi,
                   const Field& predicted, double dt) const {
    const auto flux = fluxes(u, v, oldPsi, predicted, dt);
    Field outgoing(grid.cells());
    for (unsigned i = 0; i < faces.size(); ++i) {
      const double q = flux[i].volume;
      outgoing[q >= 0. ? faces[i].a : faces[i].b] += std::abs(q);
    }
    const double cfl = *std::max_element(outgoing.begin(), outgoing.end());
    if (!std::isfinite(cfl) || cfl > 1000.) throw std::runtime_error("Invalid color CFL");
    const unsigned steps = std::max(1u, unsigned(std::ceil(cfl)));
    for (unsigned i = 0; i < steps; ++i) substep(color, flux, steps);
    return steps;
  }
};

} // namespace ex48
