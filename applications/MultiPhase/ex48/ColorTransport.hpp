#pragma once

#include "Q2Cut.hpp"
#include <Eigen/Sparse>

namespace ex48 {

// Fluxes below are integrated over dt and divided by hx*hy. A positive
// flux moves phase from cell a to its right or upper neighbor b.
class ColorTransport {
  struct Face {
    unsigned a, b;
    unsigned first, middle, last;
    bool horizontal;
  };
  struct Flux {
    double volume, phase;
  };
  Grid grid;
  std::vector<Face> faces;
  Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> poisson;

  // Exact integral of the quadratic normal velocity over the positive
  // intervals of the Q2 trace. LINE nodes are left, right, midpoint.
  static double aperture(const Face& f, const Field& psi, double left,
                         double mid, double right) {
    const int phase = strictPhase(psi, std::array<unsigned,3>{{f.first, f.middle, f.last}});
    if (phase > 0) return (left + 4*mid + right)/6.;
    if (phase < 0) return 0.;
    const CutFemLevelSetData edge(LINE, {psi[f.first], psi[f.last], psi[f.middle]});
    const auto& line = edge.GetLineAnalysis();
    if (line.identicallyZero) return (left + 4*mid + right)/12.;
    const double b = 4*mid - 3*left - right, c = 2*(left - 2*mid + right);
    const auto primitive = [=](double s) { return s*(left + s*(b/2 + s*c/3)); };
    double sum = 0.;
    for (unsigned i = 0; i < line.positiveIntervalCount; ++i) {
      const auto& interval = line.positiveIntervals[i];
      sum += primitive(interval[1]) - primitive(interval[0]);
    }
    return sum;
  }

  double spacing(const Face& f) const { return f.horizontal ? grid.hy : grid.hx; }

  // Taylor-Hood is only weakly solenoidal. Project interior face means
  // to zero cell divergence, keeping the impermeable boundary fixed.
  std::vector<Flux> fluxes(const Field& u, const Field& v, const Field& oldPsi,
                           const Field& predicted, double dt) const {
    Eigen::VectorXd div = Eigen::VectorXd::Zero(grid.cells());
    for (const Face& f : faces) {
      const auto& w = f.horizontal ? v : u;
      const double mean = (w[f.first] + 4*w[f.middle] + w[f.last])/6.;
      div[f.a] += mean/spacing(f);
      div[f.b] -= mean/spacing(f);
    }
    const Eigen::VectorXd p = poisson.solve(div);
    if (!p.allFinite()) throw std::runtime_error("Nonfinite face flux projection");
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
  explicit ColorTransport(Grid g) : grid(g) {
    for (unsigned j = 0; j < g.ny; ++j) {
      for (unsigned i = 0; i < g.nx; ++i) {
        const unsigned k = j*g.nx+i, x = 2*i, y = 2*j;
        if (i+1 < g.nx)
          faces.push_back({k,k+1,g.node(x+2,y),g.node(x+2,y+1),g.node(x+2,y+2),false});
        if (j+1 < g.ny)
          faces.push_back({k,k+g.nx,g.node(x,y+2),g.node(x+1,y+2),g.node(x+2,y+2),true});
      }
    }
    std::vector<Eigen::Triplet<double>> entries;
    for (const Face& f : faces) {
      const double weight = 1./(spacing(f)*spacing(f));
      entries.emplace_back(f.a, f.a, weight);
      entries.emplace_back(f.b, f.b, weight);
      entries.emplace_back(f.a, f.b, -weight);
      entries.emplace_back(f.b, f.a, -weight);
    }
    entries.emplace_back(0, 0, 1./(g.hx*g.hx)); // fix the constant mode
    Eigen::SparseMatrix<double> laplacian(g.cells(), g.cells());
    laplacian.setFromTriplets(entries.begin(), entries.end());
    poisson.compute(laplacian);
    if (poisson.info() != Eigen::Success) throw std::runtime_error("Face projection factorization failed");
  }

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
