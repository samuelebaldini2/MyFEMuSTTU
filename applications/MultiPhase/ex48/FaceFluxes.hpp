#pragma once

#include "Q2Cut.hpp"
#include <Eigen/Sparse>

namespace ex48 {

// Geometry and balanced face fluxes shared by the patch estimator and
// the optional DG0 experiments. Node indices refer to the fine mesh.
class FaceFluxes {
protected:
  struct Face {
    unsigned a, b;
    unsigned first, middle, last;
    bool horizontal;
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
  Eigen::VectorXd potential(const Field& u, const Field& v) const {
    Eigen::VectorXd div = Eigen::VectorXd::Zero(grid.cells());
    for (const Face& f : faces) {
      const auto& w = f.horizontal ? v : u;
      const double mean = (w[f.first] + 4*w[f.middle] + w[f.last])/6.;
      div[f.a] += mean/spacing(f);
      div[f.b] -= mean/spacing(f);
    }
    const Eigen::VectorXd p = poisson.solve(div);
    if (!p.allFinite()) throw std::runtime_error("Nonfinite face flux projection");
    return p;
  }

  FaceFluxes(Grid fine, unsigned ratio)
    : grid(fine.coarsen(ratio)) {
    const auto node = [&](unsigned i, unsigned j) { return fine.node(ratio*i, ratio*j); };
    for (unsigned j = 0; j < grid.ny; ++j) {
      for (unsigned i = 0; i < grid.nx; ++i) {
        const unsigned k = j*grid.nx+i, x = 2*i, y = 2*j;
        if (i+1 < grid.nx)
          faces.push_back({k,k+1,node(x+2,y),node(x+2,y+1),node(x+2,y+2),false});
        if (j+1 < grid.ny)
          faces.push_back({k,k+grid.nx,node(x,y+2),node(x+1,y+2),node(x+2,y+2),true});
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
    entries.emplace_back(0, 0, 1./(grid.hx*grid.hx)); // fix the constant mode
    Eigen::SparseMatrix<double> laplacian(grid.cells(), grid.cells());
    laplacian.setFromTriplets(entries.begin(), entries.end());
    poisson.compute(laplacian);
    if (poisson.info() != Eigen::Success) throw std::runtime_error("Face projection factorization failed");
  }
};

} // namespace ex48
