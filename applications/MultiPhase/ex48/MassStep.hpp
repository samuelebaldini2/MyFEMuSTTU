#pragma once

#include "Cartesian.hpp"
#include "ColorTransport.hpp"
#include "Reconstruction.hpp"
#include "WeightedArea.hpp"
#include <fstream>
#include <iomanip>
#include <memory>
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
  std::unique_ptr<WeightedArea> weighted;
  std::ofstream csv, profiles, balances, maps;
  unsigned profileEvery;
  bool auditWeighted;
  double reinitSeconds = 0.;
  double initial = 0.;
  Correction mode;
  std::string benchmark;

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

  void recordBalance(unsigned step, double time, const char* stage, const Balance& b) {
    const auto& r = b.correction;
    balances << step << ',' << time << ',' << stage << ',' << b.start << ',' << b.transported
             << ',' << r.before.total << ',' << b.provisional << ',' << r.after.total
             << ',' << r.before.l1 << ',' << r.after.l1 << ',' << r.before.maximum
             << ',' << r.after.maximum << ',' << b.excess << ',' << b.maxLocalShift
             << ',' << r.shift << ',' << r.maxChange << ',' << r.closureSteps;
    if (auditWeighted)
      balances << ',' << b.scalar.l1 << ',' << b.scalar.maximum << ',' << b.temporalL1;
    balances << std::endl;
    if (profileEvery && step % profileEvery == 0) {
      const unsigned nx = grid.nx >> (levelF-levelC);
      for (unsigned k = 0; k < b.target.size(); ++k) {
        if (b.target[k] == b.original[k] && b.original[k] == b.accepted[k]) continue;
        maps << step << ',' << stage << ',' << k % nx << ',' << k / nx << ','
             << b.target[k] << ',' << b.original[k] << ',' << b.accepted[k] << '\n';
      }
      maps.flush();
    }
  }

public:
  MassStep(MultiLevelSolution& state, const SimulationConfig& cfg, Correction correction, const std::string& name,
           unsigned profileInterval = 0, bool audit = false)
    : grid{cfg.n[0] << levelF, cfg.n[1] << levelF, 1./(cfg.n[0] << levelF), 2./(cfg.n[1] << levelF)},
      fields(state), mesh(*state.GetMultilevelMesh()->GetLevel(levelF)),
      rank(mesh.processor_id()), profileEvery(profileInterval), auditWeighted(audit),
      mode(correction), benchmark(name) {
    const auto& x = *mesh._topology->_Sol[0];
    const auto& y = *mesh._topology->_Sol[1];
    const auto& psi = field("Psi");
    for (unsigned i = psi.first_local_index(); i < psi.last_local_index(); ++i)
      nodes.push_back(grid.node(std::lround(2*x(i)/grid.hx), std::lround(2*y(i)/grid.hy)));
    for (unsigned e = mesh._elementOffset[rank]; e < mesh._elementOffset[rank+1]; ++e) {
      const unsigned mid = mesh.GetSolutionDof(8, e, 2);
      cells.push_back(unsigned(x(mid)/grid.hx) + grid.nx*unsigned(y(mid)/grid.hy));
    }

    auto start = gather("Psi");
    const bool local = needsColor(mode);
    if (local) color.resize(grid.cells()); // MPI receive buffer for Ccons
    onRoot([&] {
      if (local) {
        transport.reset(new ColorTransport(grid));
        inverse.reset(new Reconstruction(grid));
        oldPsi.swap(start);
        color = fractions(grid, oldPsi);
        initial = area(grid, color);
      } else {
        initial = integrateArea(grid, start).area;
      }
      if (std::abs(initial - std::acos(-1.)/16.) > 1.e-10)
        throw std::runtime_error("Unexpected initial bubble area on the Q2 grid");
      csv.exceptions(std::ios::badbit | std::ios::failbit);
      const auto prefix = benchmark.empty() ? std::string() : benchmark + "_";
      if (mode == Correction::Weighted) {
        weighted.reset(new WeightedArea(grid, 1u << (levelF-levelC), start, initial));
        oldPsi.swap(start);
        balances.exceptions(std::ios::badbit | std::ios::failbit);
        balances.open(prefix + "balance_weighted.csv");
        balances << std::setprecision(17)
                 << "step,time,stage,area_start,area_transport,area_raw,area_local,area_accepted,"
                    "l1_before,l1_after,max_before,max_after,outside_capacity,max_local_change,"
                    "shift,max_q,closure_steps";
        if (auditWeighted) balances << ",l1_scalar,max_scalar,two_slab_l1";
        balances << std::endl;
        if (profileEvery) {
          maps.exceptions(std::ios::badbit | std::ios::failbit);
          maps.open(prefix + "patches_weighted.csv");
          maps << std::setprecision(17) << "step,stage,i,j,target,raw,accepted\n";
        }
      }
      if (profileEvery) {
        profiles.exceptions(std::ios::badbit | std::ios::failbit);
        profiles.open(prefix + "profiles_" + modeName(mode) + ".csv");
        profiles << std::setprecision(17) << "step,i,j,p0,p1,p2,p3,p4,p5,p6,p7,p8\n";
      }
      csv.open(prefix + "mass_" + modeName(mode) + ".csv");
      csv << std::setprecision(17)
          << "step,time,area_initial,area_target,area_predictor,area_final,area_drift,"
             "closure_steps,shift,max_q,seconds,planar_area,center_y,mean_v,circularity,"
             "center_x,mean_u,perimeter,outer_area,total_area,flow_seconds,step_seconds,velocity_time";
      if (local)
        csv << ",area_cons,l1_before,l1_after,max_before,max_after,local_converged,"
               "iterations,backtracks,substeps,color_min,color_max,local_rollback";
      csv << std::endl;
    });
    if (local) publish("Ccons", color, cells);
  }

  // The flow solve leaves Psi intact. Its last accepted patch areas
  // are the targets at the same physical time immediately after reinit.
  void afterReinit(unsigned step, double dt) {
    if (mode != Correction::Weighted) return;
    const double start = MPI_Wtime();
    auto psi = gather("Psi");
    onRoot([&] {
      const auto balance = weighted->afterReinit(psi, auditWeighted);
      recordBalance(step, (step-1)*dt, "reinit", balance);
      oldPsi = psi;
    });
    publish("Psi", psi, nodes);
    InvalidatePhaseGeometryCaches();
    reinitSeconds = MPI_Wtime()-start;
  }

  void advance(unsigned step, double dt, const SimulationConfig& cfg,
               double stepStart = 0., double flowSeconds = 0.) {
    auto psi = gather("Psi");
    const auto u = gather("U"), v = gather("V");
    if (step && !benchmark.empty())
      onRoot([&] { psi = advect(grid, psi, u, v, dt); });
    const double afterTransport = MPI_Wtime();
    Report report;
    unsigned substeps = 0;
    const bool local = needsColor(mode);
    onRoot([&] {
      if (!step) {
        report.before.total = report.after.total = initial;
        report.localConverged = local;
      } else if (local) {
        substeps = transport->advance(color, u, v, oldPsi, psi, dt);
        report = inverse->correct(psi, color, mode);
        oldPsi = psi;
      } else if (weighted) {
        const auto balance = weighted->afterAdvection(oldPsi, psi, u, v, dt, auditWeighted);
        recordBalance(step, step*dt, "advection", balance);
        report = balance.correction;
        oldPsi = psi;
      } else {
        report = correctArea(grid, psi, initial, mode);
      }
    });
    if (step && (mode != Correction::Off || !benchmark.empty())) publish("Psi", psi, nodes);
    if (step && local) publish("Ccons", color, cells);
    const double elapsed = MPI_Wtime()-afterTransport + reinitSeconds;
    reinitSeconds = 0.;
    LevelSetDiagnostics planar;
    if (benchmark.empty()) {
      refreshGeometry(fields);
      planar = ComputeLevelSetDiagnostics(fields, "Psi", velocity, SimulationCase::RB1,
                                          cfg, false, false, 0., {0.,0.});
    } else {
      Field mask(grid.cells());
      onRoot([&] { planar = bubbleDiagnostics(grid, psi, u, v, mask); });
      InvalidatePhaseGeometryCaches();
      publish("C", mask, cells);
      RestrictPWDCField(fields, "C", levelC, levelF);
    }
    onRoot([&] {
      const double target = local ? area(grid, color) : initial;
      csv << step << ',' << step*dt << ',' << initial << ',' << target << ','
          << report.before.total << ',' << report.after.total << ',' << report.after.total-initial << ','
          << report.closureSteps << ',' << report.shift << ',' << report.maxChange << ','
          << elapsed << ',' << planar.innerArea << ','
          << planar.barycenter[1] << ',' << planar.meanVelocity[1] << ',' << planar.circularity << ','
          << planar.barycenter[0] << ',' << planar.meanVelocity[0] << ',' << planar.interfaceLength
          << ',' << planar.outerArea << ',' << planar.totalArea << ',' << flowSeconds
          << ',' << (step ? MPI_Wtime()-stepStart : 0.) << ',' << (step ? (step-.5)*dt : 0.);
      if (local)
        csv << ',' << target << ',' << report.before.l1 << ',' << report.after.l1 << ','
            << report.before.maximum << ',' << report.after.maximum << ',' << report.localConverged
            << ',' << report.iterations << ',' << report.backtracks << ',' << substeps
            << ',' << *std::min_element(color.begin(), color.end())
            << ',' << *std::max_element(color.begin(), color.end()) << ',' << report.rolledBack;
      csv << std::endl;
      // Export a narrow band of Q2 polynomials in row-major tensor order.
      if (profileEvery && step % profileEvery == 0) {
        for (unsigned k = 0; k < grid.cells(); ++k) {
          if (strictPhase(psi, grid.element(k))) continue;
          const unsigned i = k % grid.nx, j = k / grid.nx;
          profiles << step << ',' << i << ',' << j;
          for (unsigned y = 0; y < 3; ++y)
            for (unsigned x = 0; x < 3; ++x)
              profiles << ',' << psi[grid.node(2*i+x,2*j+y)];
          profiles << '\n';
        }
        profiles.flush();
      }
      std::ostringstream line;
      line << std::scientific << std::setprecision(5) << (benchmark.empty() ? "rb1" : benchmark)
           << " step=" << step << " area drift=" << report.after.total-initial
           << " closure=" << report.closureSteps;
      if (local)
        line << " max local residual=" << report.after.maximum << " Newton=" << report.iterations;
      std::cout << line.str() << std::endl;
    });
  }
};

} // namespace ex48
