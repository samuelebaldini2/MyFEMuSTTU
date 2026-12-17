#pragma once

#include "MassStep.hpp"

namespace ex48 {

struct Options {
  unsigned steps = 3000, stop = 0, printEvery = 30, reinitEvery = 30;
  bool correct = true;

  Options(int& argc, char** argv) {
    // Leave only PETSc/MPI arguments for FemusInit.
    int keep = 1;
    for (int i = 1; i < argc; ++i) {
      const std::string option = argv[i];
      if (option.compare(0,2,"--") != 0) {
        argv[keep++] = argv[i];
        continue;
      }
      if (++i == argc) throw std::invalid_argument("Missing value for " + option);
      const std::string value = argv[i];
      if (option == "--mass") {
        if (value != "on" && value != "off") throw std::invalid_argument("Use --mass on|off");
        correct = value == "on";
        continue;
      }
      if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos ||
          std::stoul(value) >= std::numeric_limits<unsigned>::max())
        throw std::invalid_argument("Expected nonnegative integer for " + option);
      const unsigned n = std::stoul(value);
      if (option == "--nsteps") steps = n;
      else if (option == "--stop-after-step") stop = n;
      else if (option == "--print-every") printEvery = n;
      else if (option == "--reinit-every") reinitEvery = n;
      else throw std::invalid_argument("Unknown option " + option);
    }
    argc = keep;
    argv[argc] = nullptr;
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
  const auto cfg = GetSimulationConfig(SimulationCase::RB1, 2, false, false);
  const double dt = cfg.period / options.steps;
  MultiLevelMesh mesh;
  buildGrid(mesh, cfg);
  BBoxToIel bbox(mesh, 0, 3);
  MultiLevelSolution fields(&mesh);
  addFields(fields, true);
  InitLevelSet(fields, "Psi", Psi(cfg.psi));
  const double hC = GetMaxElementH(mesh.GetLevel(levelC), levelC);
  MassStep mass(fields, cfg, options.correct);
  VTKWriter vtk(&fields);
  const std::string output = options.correct ? "output_on" : "output_off";
  mass.advance(0, dt, options.correct, cfg);
  if (options.printEvery) vtk.Write(levelF, output, "biquadratic", {"All"}, 0);

  for (unsigned step = 1; step <= options.stop; ++step) {
    solveFlow(fields, cfg, step, dt, hC);
    if (options.reinitEvery && step % options.reinitEvery == 0)
      reinitialize(fields, bbox, cfg);

    // On the fixed grid ProjectSolution interpolates all departures
    // before writing the destination, so Psi can be updated in place.
    ProjectSolution(fields, fields, bbox, cfg.x_min, cfg.x_max, {"Psi"}, levelF, levelF,
                    velocity, levelC, Boundary(), -dt, step*dt, cfg.period);
    mass.advance(step, dt, options.correct, cfg);
    if (options.printEvery && (step % options.printEvery == 0 || step == options.stop))
      vtk.Write(levelF, output, "biquadratic", {"All"}, step);
  }
}

} // namespace ex48
