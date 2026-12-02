#pragma once

#include "TwoPhaseQuadrature.hpp"

enum class SimulationCase {
  PAR,
  RB1,
  RB2,
  SAYE1,
  SAYE2,
  RT,
  DB,
  BB,
  MB,
  PI
};

std::string SimulationCaseName(const SimulationCase s) {
  switch(s) {
    case SimulationCase::PAR:
    return "par";
    case SimulationCase::RB1:
    return "rb1";
    case SimulationCase::RB2:
    return "rb2";
    case SimulationCase::SAYE1:
    return "saye1";
    case SimulationCase::SAYE2:
    return "saye2";
    case SimulationCase::RT:
    return "rt";
    case SimulationCase::DB:
    return "rt";
    case SimulationCase::BB:
    return "bb";
    case SimulationCase::MB:
    return "mb";
    case SimulationCase::PI:
    return "pi";
  }

  throw std::runtime_error("Invalid SimulationCase");
}

SimulationCase ParseSimulationCase(const std::string& s) {
  if(s == "par")  return SimulationCase::PAR;
  if(s == "rb1")  return SimulationCase::RB1;
  if(s == "rb2")  return SimulationCase::RB2;
  if(s == "saye1") return SimulationCase::SAYE1;
  if(s == "saye2") return SimulationCase::SAYE2;
  if(s == "rt") return SimulationCase::RT;
  if(s == "db") return SimulationCase::DB;
  if(s == "bb") return SimulationCase::BB;
  if(s == "mb") return SimulationCase::MB;
  if(s == "pi") return SimulationCase::PI;

  throw std::runtime_error("Unknown simulation '" + s + "'. Valid values are: par, rb1, rb2, saye");
}

enum class BoundaryType : unsigned {
  DIRICHLET_S,
  NEUMANN_S,
  WALL,
  SLIP,
  OUTFLOW
};

struct BoundaryCondition {
  BoundaryType type = BoundaryType::NEUMANN_S;
  double value = 0.;
};

struct BoundaryConfig {
  std::vector<BoundaryCondition> min;
  std::vector<BoundaryCondition> max;

  void Resize(const unsigned dim) {
    min.resize(dim);
    max.resize(dim);
  }
};

struct SimulationConfig {
  std::vector<double> x_min;
  std::vector<double> x_max;
  std::vector<unsigned> n;

  double period = 0.;

  PsiConfig psi;

  MultiphasePhysicalProperties properties;

  BoundaryConfig boundary;

  bool symmetric = false;
  bool axisymmetric = false;
};

struct SimulationArgs {
  unsigned uniformLevels    = 1u;
  unsigned levelOffset      = 1u;
  unsigned levelOffsetPsi   = 1u;

  unsigned nPrint = 100u;
  unsigned nReinit = 100u;

  unsigned dim = 2u;

  SimulationCase simulation = SimulationCase::RB2;

  std::vector<unsigned> adaptiveLevels = {2};
  std::vector<unsigned> nSteps = {1200};
  double period = 3.;

  bool symmetric = false;
  bool axisymmetric = false;

  CutFemIntegration cutFemIntegration = CutFemIntegration::Linear;

  unsigned elemtype = 3;
};

SimulationArgs ParseSimulationArgs(const int argc, char** argv, const CutFemIntegration defaultIntegration = CutFemIntegration::Linear) {
  SimulationArgs args;
  args.cutFemIntegration = defaultIntegration;

  for (int i = 1; i < argc; ++i) {
    const std::string option = argv[i];

    if (option == "--uniform-levels") {
      if (i + 1 >= argc) {
        throw std::runtime_error("Missing value after --uniform-levels");
      }

      args.uniformLevels = std::stoul(argv[++i]);
    }

    else if (option == "--adaptive-levels") {
      args.adaptiveLevels.clear();

      while (i + 1 < argc) {
        const std::string next = argv[i + 1];

        if (next.rfind("--", 0) == 0) break;

        args.adaptiveLevels.push_back(std::stoul(argv[++i]));
      }
    }

    else if (option == "--nsteps") {
      args.nSteps.clear();

      while (i + 1 < argc) {
        const std::string next = argv[i + 1];

        if (next.rfind("--", 0) == 0) break;

        args.nSteps.push_back(std::stoul(argv[++i]));
      }
    }

    else if (option == "--nprint") {
      if (i + 1 >= argc) {
        throw std::runtime_error("Missing value after --nprint");
      }

      args.nPrint = std::stoul(argv[++i]);
    }

    else if (option == "--nreinit") {
      if (i + 1 >= argc) {
        throw std::runtime_error("Missing value after --nreinit");
      }

      args.nReinit = std::stoul(argv[++i]);
    }

    else if (option == "--eltype") {
      if (i + 1 >= argc) {
        throw std::runtime_error("Missing value after --eltype");
      }

      args.elemtype = std::stoul(argv[++i]);
    }

    else if (option == "--level-offset") {
      if (i + 1 >= argc) {
        throw std::runtime_error("Missing value after --level-offset");
      }

      args.levelOffset = std::stoul(argv[++i]);
    }

    else if (option == "--level-offset-psi") {
      if (i + 1 >= argc) {
        throw std::runtime_error("Missing value after --level-offset-psi");
      }

      args.levelOffsetPsi = std::stoul(argv[++i]);
    }

    else if(option == "--simulation") {
      if(i + 1 >= argc) {
        throw std::runtime_error("Missing value after --simulation");
      }

      args.simulation = ParseSimulationCase(argv[++i]);
    }

    else if(option == "--dim") {
      if(i + 1 >= argc) {
        throw std::runtime_error("Missing value after --dim");
      }

      args.dim = std::stoul(argv[++i]);

      if(args.dim != 2u && args.dim != 3u) {
        throw std::runtime_error("--dim must be 2 or 3");
      }
    }

    else if(option == "--symmetric") {
      if(i + 1 >= argc) {
        throw std::runtime_error("Missing value after --symmetric");
      }

      args.symmetric = std::stoul(argv[++i]);
    }

    else if(option == "--axisymmetric") {
      if(i + 1 >= argc) {
        throw std::runtime_error("Missing value after --axisymmetric");
      }

      args.axisymmetric = std::stoul(argv[++i]);
    }

    if(std::string(argv[i]) == "--cutfem-integration") {
      if(i + 1 >= argc) {
        throw std::runtime_error("Missing --cutfem-integration value");
      }

      const std::string mode = argv[++i];

      if(mode == "linear") {
        args.cutFemIntegration = CutFemIntegration::Linear;
      }
      else if(mode == "quadratic") {
        args.cutFemIntegration = CutFemIntegration::Quadratic;
      }
      else {
        throw std::runtime_error("--cutfem-integration must be linear or quadratic");
      }
    }

    else if (option == "--help" || option == "-h") {
      std::cout << "Usage:\n" << "  " << argv[0] << " --uniform-levels N" << " --adaptive-levels A1 [A2 ...]" << " --nsteps N1 [N2 ...]" << " [--level-offset K]\n\n" << "Example:\n" << "  " << argv[0] << " --uniform-levels 2" << " --adaptive-levels 4 5 6" << " --nsteps 600 1200 2400" << " --level-offset 2\n";

      std::exit(0);
    }

    // else {
    //   throw std::runtime_error(
    //     "Unknown command-line option: " + option
    //   );
    // }
  }

  // if (args.uniformLevels == 0u) {
  //   throw std::runtime_error(
  //     "--uniform-levels must be specified and > 0"
  //   );
  // }
  //
  // if (args.adaptiveLevels.empty()) {
  //   throw std::runtime_error(
  //     "--adaptive-levels must contain at least one value"
  //   );
  // }

  // if (args.nSteps.empty()) {
  //   throw std::runtime_error(
  //     "--nsteps must contain at least one value"
  //   );
  // }

  for (const unsigned n : args.nSteps) {
    if (n == 0u) {
      throw std::runtime_error("All --nsteps values must be > 0");
    }
  }

  return args;
}

SimulationConfig GetSimulationConfig(const SimulationCase simulation, const unsigned dim, const bool symmetric, const bool axisymmetric) {
  if(dim != 2 && dim != 3) {
    throw std::runtime_error("GetSimulationConfig: dim must be either 2 or 3");
  }

  if(symmetric && axisymmetric) {
    throw std::runtime_error("GetSimulationConfig: symmetric and axisymmetric cannot both be enabled");
  }

  if(axisymmetric && dim != 2) {
    throw std::runtime_error("GetSimulationConfig: axisymmetric formulation is available only in 2D");
  }

  SimulationConfig cfg;

  cfg.symmetric = symmetric;
  cfg.axisymmetric = axisymmetric;

  cfg.x_min.resize(3);
  cfg.x_max.resize(3);
  cfg.n.resize(3);
  cfg.boundary.Resize(dim);

  const double pi = std::acos(-1.0);

  auto SetAllNeumann = [&cfg, dim]() {
    for(unsigned d = 0; d < dim; ++d) {
      cfg.boundary.min[d] = {BoundaryType::NEUMANN_S, 0.};
      cfg.boundary.max[d] = {BoundaryType::NEUMANN_S, 0.};
    }
  };

  auto SetAllSlip = [&cfg, dim]() {
    for(unsigned d = 0; d < dim; ++d) {
      cfg.boundary.min[d] = {BoundaryType::SLIP, 0.};
      cfg.boundary.max[d] = {BoundaryType::SLIP, 0.};
    }
  };

  auto SetSlipSidesWallEnds = [&cfg, dim]() {
    for(unsigned d = 0; d < dim; ++d) {
      cfg.boundary.min[d] = {BoundaryType::SLIP, 0.};
      cfg.boundary.max[d] = {BoundaryType::SLIP, 0.};
    }

    const unsigned verticalDir = (dim == 2) ? 1 : 2;

    cfg.boundary.min[verticalDir] = {BoundaryType::WALL, 0.};
    cfg.boundary.max[verticalDir] = {BoundaryType::WALL, 0.};
  };

  auto HalveDomainDirection = [&cfg](const unsigned d) {
    if(cfg.n[d] == 0) {
      throw std::runtime_error("GetSimulationConfig: cannot halve a direction with zero elements");
    }

    if(cfg.n[d] % 2 != 0) {
      throw std::runtime_error("GetSimulationConfig: number of elements must be even in a symmetry direction");
    }

    cfg.x_min[d] = 0.5 * (cfg.x_min[d] + cfg.x_max[d]);
    cfg.n[d] /= 2;
    cfg.boundary.min[d] = {BoundaryType::SLIP, 0.};
  };

  switch(simulation) {
    case SimulationCase::PAR: {
      cfg.x_min[0] = 0.;
      cfg.x_max[0] = 0.01;
      cfg.x_min[1] = 0.;
      cfg.x_max[1] = 0.01;
      cfg.x_min[2] = 0.;
      cfg.x_max[2] = (dim == 3) ? 0.01 : 0.;

      cfg.n[0] = (dim == 3) ? 2 : 4;
      cfg.n[1] = (dim == 3) ? 2 : 4;
      cfg.n[2] = (dim == 3) ? 2 : 0;

      cfg.period = 0.01;

      cfg.psi.type = PsiType::BALL;
      cfg.psi.center = {0.005, 0.005, 0.005};
      cfg.psi.center.resize(dim);
      cfg.psi.radius = 0.001;

      cfg.properties.rho1 = 300.;
      cfg.properties.rho2 = 300.;
      cfg.properties.mu1 = 0.05;
      cfg.properties.mu2 = 0.05;
      cfg.properties.sigma = 25.;
      cfg.properties.gravity = 0.;

      SetAllSlip();

      break;
    }

    case SimulationCase::SAYE1:
    case SimulationCase::SAYE2: {
      cfg.x_min[0] = -0.5;
      cfg.x_max[0] = 0.5;
      cfg.x_min[1] = -0.5;
      cfg.x_max[1] = 0.5;
      cfg.x_min[2] = (dim == 3) ? -0.5 : 0.;
      cfg.x_max[2] = (dim == 3) ? 0.5 : 0.;

      cfg.n[0] = 8;
      cfg.n[1] = 8;
      cfg.n[2] = (dim == 3) ? 8 : 0;

      cfg.period = 0.01;

      cfg.psi.type = PsiType::SAYE;
      cfg.psi.amplitude = 0.0;//25;
      cfg.psi.waveNumber = 2.0 * pi;

      cfg.properties.rho1 = 1.;
      cfg.properties.rho2 = 1.;
      cfg.properties.mu1 = 1.;
      cfg.properties.mu2 = 1.;
      cfg.properties.sigma = 10.;
      cfg.properties.gravity = 0.;

      SetSlipSidesWallEnds();

      break;
    }

    case SimulationCase::RB1:
    case SimulationCase::RB2: {
      const bool rb1 = simulation == SimulationCase::RB1;

      cfg.x_min[0] = 0.;
      cfg.x_max[0] = 1.;
      cfg.x_min[1] = 0.;
      cfg.x_max[1] = (dim == 3) ? 1. : 2.;
      cfg.x_min[2] = 0.;
      cfg.x_max[2] = (dim == 3) ? 2. : 0.;

      cfg.n[0] = (dim == 3) ? 8 : 8;
      cfg.n[1] = (dim == 3) ? 8 : 16;
      cfg.n[2] = (dim == 3) ? 16 : 0;

      cfg.period = 3.;

      cfg.psi.type = PsiType::BALL;
      cfg.psi.center = {0.5, 0.5, 0.5};
      cfg.psi.center.resize(dim);
      cfg.psi.radius = 0.25;

      cfg.properties.rho1 = rb1 ? 100. : 1.;
      cfg.properties.rho2 = 1000.;
      cfg.properties.mu1 = rb1 ? 1. : 0.1;
      cfg.properties.mu2 = 10.;
      cfg.properties.sigma = rb1 ? 24.5 : 1.96;
      cfg.properties.gravity = -0.98;

      SetSlipSidesWallEnds();

      break;
    }

    case SimulationCase::BB: {
      if(dim != 2) throw std::runtime_error("GetSimulationConfig: BB requires dim = 2");
      const double La = 6.7e4;
      const double Bo = 0.1172;
      const double Oh = 1. / std::sqrt(La);

      cfg.x_min[0] = -10.;
      cfg.x_max[0] = 10.;
      cfg.x_min[1] = -5.;
      cfg.x_max[1] = 5.;
      cfg.x_min[2] = 0.;
      cfg.x_max[2] = 0.;

      cfg.n[0] = 16;
      cfg.n[1] = 8;
      cfg.n[2] = 0;

      cfg.period = 1.2;

      cfg.psi.type = PsiType::BURSTING_BUBBLE;
      cfg.psi.bondNumber = Bo;
      cfg.psi.burstingPointLess = 400u;
      cfg.psi.burstingOuterRadius = 10.;
      cfg.psi.freeSurfaceHeight = 0.;

      cfg.properties.rho1 = 1. / 998.;
      cfg.properties.rho2 = 1.;
      cfg.properties.mu1 = Oh / 55.;
      cfg.properties.mu2 = Oh;
      cfg.properties.sigma = 1.;
      cfg.properties.gravity = -Bo;
      SetAllSlip();
      break;
    }

    case SimulationCase::MB: {
      cfg.x_min[0] = 0;
      cfg.x_max[0] = 1.;
      cfg.x_min[1] = 0.;
      cfg.x_max[1] = (dim == 2) ? 1.5 : 1.;
      cfg.x_min[2] = 0.;
      cfg.x_max[2] = (dim == 2) ? 0. : 1.;

      cfg.n[0] = 8;
      cfg.n[1] = 8;
      cfg.n[2] = (dim == 2) ? 0 : 8;

      cfg.period = (dim == 2) ? 0.35 : 0.25;

      cfg.psi.type = PsiType::TWO_BUBBLES;

      if(dim == 2) {
        cfg.psi.bubbleCenters = {{0.5, 0.65}, {0.5, 0.35}};
      }
      else {
        cfg.psi.bubbleCenters = {{0.5, 0.5, 0.58}, {0.5, 0.5, 0.3}};
      }
      cfg.psi.bubbleRadii = {0.15, 0.1};

      cfg.properties.rho1 = (dim == 2) ? 100. : 1.;
      cfg.properties.rho2 = (dim == 2) ? 1000. : 10.;
      cfg.properties.mu1 = (dim == 2) ? 0.078 : 2.5e-4;
      cfg.properties.mu2 = (dim == 2) ? 0.156 : 5.e-4;
      cfg.properties.sigma = (dim == 2) ? 1.226 : 0;
      cfg.properties.gravity = -9.81;

      SetSlipSidesWallEnds();

      break;
    }

    case SimulationCase::RT: {
      cfg.x_min[0] = -0.5;
      cfg.x_max[0] = 0.5;
      cfg.x_min[1] = (dim == 2) ? -2.0 : -0.5;
      cfg.x_max[1] = (dim == 2) ? 2.0 : 0.5;
      cfg.x_min[2] = (dim == 2) ? 0. : -2.;
      cfg.x_max[2] = (dim == 2) ? 0. : 2.;

      cfg.n[0] = 8;
      cfg.n[1] = (dim == 2) ? 32 : 8;
      cfg.n[2] = (dim == 2) ? 0 : 32;

      cfg.period = (dim == 2) ? 3. : 4.5;

      cfg.psi.type = PsiType::RAYLEIGH_TAYLOR;
      cfg.psi.amplitude = (dim == 2) ? 0.005 : 0.05;
      cfg.psi.waveNumber = 2.0 * pi;

      cfg.properties.rho1 = (dim == 2) ? 1.5 : 1.;
      cfg.properties.rho2 = (dim == 2) ? 1. : 1. / 3.;
      cfg.properties.mu1 = (dim == 2) ? 0.009535 : 1. / 1024.;
      cfg.properties.mu2 = (dim == 2) ? 0.006349 : 1. / 1024.;
      cfg.properties.sigma = (dim == 2) ? 0 : 1.e-5;
      cfg.properties.gravity = (dim == 2) ? -10. : -1.;

      (dim == 2) ? SetSlipSidesWallEnds() : SetAllSlip();

      break;
    }

    case SimulationCase::DB: {
      if(dim != 2) {
        throw std::runtime_error("GetSimulationConfig: DB is currently implemented only in 2D");
      }

      const double a = 0.05715;

      cfg.x_min[0] = 0.;
      cfg.x_max[0] = 5.0 * a;
      cfg.x_min[1] = 0.;
      cfg.x_max[1] = 3.0 * a;
      cfg.x_min[2] = 0.;
      cfg.x_max[2] = 0.;

      cfg.n[0] = 10;
      cfg.n[1] = 6;
      cfg.n[2] = 0;

      cfg.period = 1.;

      cfg.psi.type = PsiType::DAM_BREAK;
      cfg.psi.damWidth = a;
      cfg.psi.damHeight = 2.0 * a;

      cfg.properties.rho1 = 1000.;
      cfg.properties.rho2 = 1.2;
      cfg.properties.mu1 = 1.e-3;
      cfg.properties.mu2 = 1.8e-5;
      cfg.properties.sigma = 0.;
      cfg.properties.gravity = -9.81;

      SetAllSlip();

      break;
    }

    case SimulationCase::PI: {
      if(dim != 3) {
        throw std::runtime_error("GetSimulationConfig: PI requires dim = 3");
      }

      if(symmetric || axisymmetric) {
        throw std::runtime_error("GetSimulationConfig: PI does not support symmetric or axisymmetric reduction");
      }

      const double H = 0.1;

      cfg.x_min[0] = 0.;
      cfg.x_max[0] = H;
      cfg.x_min[1] = 0.;
      cfg.x_max[1] = H;
      cfg.x_min[2] = 0.;
      cfg.x_max[2] = H;

      cfg.n[0] = 8;
      cfg.n[1] = 8;
      cfg.n[2] = 8;

      cfg.period = 12.86;

      cfg.psi.type = PsiType::PHASE_INVERSION;
      cfg.psi.phaseInversionSize = 0.500001 * H;

      cfg.properties.rho1 = 900.;
      cfg.properties.rho2 = 1000.;
      cfg.properties.mu1 = 0.1;
      cfg.properties.mu2 = 0.001;
      cfg.properties.sigma = 0.045;
      cfg.properties.gravity = -9.81;

      SetAllSlip();

      break;
    }

    default: {
      throw std::runtime_error("GetSimulationConfig: unknown SimulationCase");
    }
  }

  if(axisymmetric && dim == 2) {
    HalveDomainDirection(0);
  }
  else if(symmetric) {
    HalveDomainDirection(0);

    if(dim == 3) {
      HalveDomainDirection(1);
    }

    if (simulation == SimulationCase::PAR) {
      if (dim == 2) HalveDomainDirection(1);
      if (dim == 3) {
        // HalveDomainDirection(1);
        HalveDomainDirection(2);
      }
    }
  }

  return cfg;
}
