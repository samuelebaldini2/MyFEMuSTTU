#pragma once

#include "MassStep.hpp"

namespace ex48 {

struct Options {
  unsigned steps = 3000, stop = 0, printEvery = 30, reinitEvery = 30, profileEvery = 0;
  bool auditWeighted = false;
  Correction correction = Correction::Global;
  std::string benchmark;

  Options(int& argc, char** argv) {
    // Leave only PETSc/MPI arguments for FemusInit.
    int keep = 1;
    bool explicitSteps = false;
    for (int i = 1; i < argc; ++i) {
      const std::string option = argv[i];
      if (option.compare(0,2,"--") != 0) {
        argv[keep++] = argv[i];
        continue;
      }
      if (++i == argc) throw std::invalid_argument("Missing value for " + option);
      const std::string value = argv[i];
      if (option == "--benchmark") {
        if (value != "rb1" && value != "rb2") throw std::invalid_argument("Use --benchmark rb1|rb2");
        benchmark = value;
        continue;
      }
      if (option == "--mass") {
        if (value == "on") correction = Correction::Local;
        else if (value == "off") correction = Correction::Off;
        else if (value == "global") correction = Correction::Global;
        else if (value == "weighted") correction = Correction::Weighted;
        else if (value == "guarded") correction = Correction::Guarded;
        else throw std::invalid_argument("Use --mass on|off|global|weighted|guarded");
        continue;
      }
      if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos ||
          std::stoul(value) >= std::numeric_limits<unsigned>::max())
        throw std::invalid_argument("Expected nonnegative integer for " + option);
      const unsigned n = std::stoul(value);
      if (option == "--nsteps") { steps = n; explicitSteps = true; }
      else if (option == "--stop-after-step") stop = n;
      else if (option == "--print-every") printEvery = n;
      else if (option == "--audit-weighted" && n <= 1) auditWeighted = n;
      else if (option == "--profile-every") profileEvery = n;
      else if (option == "--reinit-every") reinitEvery = n;
      else throw std::invalid_argument("Unknown option " + option);
    }
    argc = keep;
    argv[argc] = nullptr;
    if (!benchmark.empty()) {
      if (explicitSteps && steps != 300)
        throw std::invalid_argument("Benchmark requires 300 steps. Use --stop-after-step for a shorter check.");
      steps = 300;
    }
    if (!stop) stop = steps;
    if (!steps || stop > steps) throw std::invalid_argument("Require 0 < stop <= nsteps");
  }
};

inline void reinitialize(MultiLevelSolution& fields, BBoxToIel& bbox, const SimulationConfig& cfg) {
  LevelSetMarkersCurved::Options sampling;
  sampling.spacing *= .5;
  ++sampling.maxDepth;
  LevelSetMarkersCurved markers("Psi", 2, sampling);
  std::vector<MyVector<double>> points;
  MyVector<int> elements;
  std::vector<std::vector<double>> inflow(2);
  markers.GetCutElementPoints(fields, points, elements, inflow);
  enriched_reinit::ReinitOptions options;
  options.method = enriched_reinit::ReinitMethod::ClosestPoint;
  enriched_reinit::Reinitialize(fields, "Psi", Mollifier(.25,0), points, bbox,
                                 options, false, 0., cfg.x_min, cfg.x_max, &elements);
}

inline void runRisingBubble(const Options& options) {
  const auto simulation = options.benchmark == "rb2" ? SimulationCase::RB2 : SimulationCase::RB1;
  auto cfg = GetSimulationConfig(simulation, 2, false, false);
  if (!options.benchmark.empty()) {
    levelC = 3;
    levelF = levelC + 2;
    cfg.n[0] = cfg.n[1] = 8;
  }
  const double dt = cfg.period / options.steps;
  MultiLevelMesh mesh;
  buildGrid(mesh, cfg);
  BBoxToIel bbox(mesh, 0, 3);
  MultiLevelSolution fields(&mesh);
  addFields(fields, needsColor(options.correction));
  InitLevelSet(fields, "Psi", Psi(cfg.psi));
  const double hC = GetMaxElementH(mesh.GetLevel(levelC), levelC);
  MassStep mass(fields, cfg, options.correction, options.benchmark,
                options.profileEvery, options.auditWeighted);
  VTKWriter vtk(&fields);
  const auto prefix = options.benchmark.empty() ? std::string() : options.benchmark + "_";
  const std::string output = prefix + "output_" + modeName(options.correction);
  mass.advance(0, dt, cfg);
  if (options.printEvery) vtk.Write(levelF, output, "biquadratic", {"All"}, 0);

  for (unsigned step = 1; step <= options.stop; ++step) {
    const double start = MPI_Wtime();
    solveFlow(fields, cfg, step, dt, hC);
    const double flow = MPI_Wtime()-start;
    if (options.reinitEvery && step % options.reinitEvery == 0) {
      refreshGeometry(fields);
      reinitialize(fields, bbox, cfg);
      mass.afterReinit(step, dt);
    }

    if (options.benchmark.empty())
      ProjectSolution(fields, fields, bbox, cfg.x_min, cfg.x_max, {"Psi"}, levelF, levelF,
                      velocity, levelC, Boundary(), -dt, step*dt, cfg.period);
    mass.advance(step, dt, cfg, start, flow);
    if (options.printEvery && (step % options.printEvery == 0 || step == options.stop))
      vtk.Write(levelF, output, "biquadratic", {"All"}, step);
  }
}

} // namespace ex48
