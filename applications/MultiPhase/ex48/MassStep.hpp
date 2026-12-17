#pragma once

#include "Flow.hpp"
#include "ColorTransport.hpp"
#include "Reconstruction.hpp"
#include <fstream>
#include <iomanip>
#include <sstream>

namespace ex48 {

// This prototype solves the small Cartesian reconstruction on rank zero.
// Use owned Q2 DOFs only, so a shared node has exactly one contributor.
class MassStep {
  Grid grid;
  MultiLevelSolution& fields;
  Mesh& mesh;
  unsigned rank;
  std::vector<unsigned> nodes, cells;
  Field oldPsi, color;
  std::unique_ptr<ColorTransport> transport;
  std::unique_ptr<Reconstruction> inverse;
  std::ofstream csv;
  double initial = 0.;

  NumericVector& field(const char* name) {
    return *fields.GetSolutionLevel(levelF)->_Sol[fields.GetIndex(name)];
  }

  Field gather(const char* name) {
    const auto& values = field(name);
    Field local(grid.nodes()), global(grid.nodes());
    for (unsigned i = 0; i < nodes.size(); ++i)
      local[nodes[i]] = values(values.first_local_index()+i);
    MPI_Reduce(local.data(), global.data(), grid.nodes(), MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    return global;
  }

  void publish(const char* name, Field& values, const std::vector<unsigned>& indices) {
    MPI_Bcast(values.data(), values.size(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    auto& out = field(name);
    for (unsigned i = 0; i < indices.size(); ++i)
      out.set(out.first_local_index()+i, values[indices[i]]);
    out.close();
  }

  template<class Operation>
  void onRoot(Operation op) {
    int ok = 1;
    if (rank == 0) {
      try { op(); }
      catch (const std::exception& e) {
        std::cerr << "ex48 mass step failed: " << e.what() << std::endl;
        ok = 0;
      }
    }
    MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!ok) throw std::runtime_error("Mass step failed on rank zero");
  }

public:
  MassStep(MultiLevelSolution& state, const SimulationConfig& cfg, bool enabled)
    : grid{cfg.n[0] << levelF, cfg.n[1] << levelF, 1./(cfg.n[0] << levelF)},
      fields(state), mesh(*state.GetMultilevelMesh()->GetLevel(levelF)),
      rank(mesh.processor_id()), color(grid.cells()) {
    const auto& x = *mesh._topology->_Sol[0];
    const auto& y = *mesh._topology->_Sol[1];
    const auto& psi = field("Psi");
    for (unsigned i = psi.first_local_index(); i < psi.last_local_index(); ++i)
      nodes.push_back(grid.node(std::lround(2*x(i)/grid.h), std::lround(2*y(i)/grid.h)));
    for (unsigned e = mesh._elementOffset[rank]; e < mesh._elementOffset[rank+1]; ++e) {
      const unsigned mid = mesh.GetSolutionDof(8, e, 2);
      cells.push_back(unsigned(x(mid)/grid.h) + grid.nx*unsigned(y(mid)/grid.h));
    }

    oldPsi = gather("Psi");
    onRoot([&] {
      transport.reset(new ColorTransport(grid));
      inverse.reset(new Reconstruction(grid));
      color = fractions(grid, oldPsi);
      initial = area(grid, color);
      if (std::abs(initial - std::acos(-1.)/16.) > 1.e-10)
        throw std::runtime_error("Unexpected initial RB1 area on the Q2 grid");
      csv.exceptions(std::ios::badbit | std::ios::failbit);
      csv.open(enabled ? "mass_on.csv" : "mass_off.csv");
      csv << std::setprecision(17)
          << "step,time,area_initial,area_cons,area_predictor,area_final,area_drift,"
             "l1_before,l1_after,max_before,max_after,local_converged,iterations,"
             "backtracks,closure_steps,shift,max_q,substeps,seconds,planar_area,"
             "center_y,mean_v,circularity\n";
    });
    publish("Ccons", color, cells);
  }

  void advance(unsigned step, double dt, bool enabled, const SimulationConfig& cfg) {
    const double start = MPI_Wtime();
    auto psi = gather("Psi");
    const auto u = gather("U"), v = gather("V");
    Report report;
    unsigned substeps = 0;
    onRoot([&] {
      if (step) {
        substeps = transport->advance(color, u, v, oldPsi, psi, dt);
        report = inverse->correct(psi, color, enabled);
        oldPsi = psi;
      } else {
        report.before = report.after = measure(grid, color, color);
        report.localConverged = true;
      }
    });
    if (step && enabled) publish("Psi", psi, nodes);
    if (step) publish("Ccons", color, cells);
    const double elapsed = MPI_Wtime()-start;
    refreshGeometry(fields);
    const auto planar = ComputeLevelSetDiagnostics(fields, "Psi", velocity, SimulationCase::RB1,
                                                    cfg, false, false, 0., {0.,0.});
    onRoot([&] {
      csv << step << ',' << step*dt << ',' << initial << ',' << area(grid,color) << ','
          << report.before.total << ',' << report.after.total << ',' << report.after.total-initial << ','
          << report.before.l1 << ',' << report.after.l1 << ',' << report.before.maximum << ','
          << report.after.maximum << ',' << report.localConverged << ',' << report.iterations << ','
          << report.backtracks << ',' << report.closureSteps << ',' << report.shift << ','
          << report.maxChange << ',' << substeps << ',' << elapsed << ',' << planar.innerArea << ','
          << planar.barycenter[1] << ',' << planar.meanVelocity[1] << ',' << planar.circularity << std::endl;
      std::ostringstream line;
      line << std::scientific << std::setprecision(5) << "RB1 step=" << step << " area drift=" << report.after.total-initial
                << " max local residual=" << report.after.maximum << " Newton=" << report.iterations
                << " closure=" << report.closureSteps;
      std::cout << line.str() << std::endl;
    });
  }
};

} // namespace ex48
