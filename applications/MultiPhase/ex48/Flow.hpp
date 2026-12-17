#pragma once

#include "FlowAssembly.hpp"

namespace ex48 {

// Fixed dual grid. The two flow levels match input/FS_solver.options.
constexpr unsigned levelC = 1, levelF = 2;
const std::vector<std::string> velocity = {"U", "V"};
const std::vector<std::string> pressure = {"P1", "P2"};

inline bool boundary(const std::vector<double>& x, const char name[], double& value,
                     const int, const double) {
  value = 0.;
  const bool u = std::strcmp(name, "U") == 0;
  const bool v = std::strcmp(name, "V") == 0;
  if (!u && !v) return false;
  const bool side = x[0] <= 1.e-10 || x[0] >= 1.-1.e-10;
  const bool end = x[1] <= 1.e-10 || x[1] >= 2.-1.e-10;
  return end || (side && u); // walls at y=0,2 and free slip on the sides
}

inline void buildGrid(MultiLevelMesh& mesh, const SimulationConfig& cfg) {
  cutFemIntegration = CutFemIntegration::Quadratic;
  TwoPhaseCutDetection() = CutFemLevelSetData::Detection::Precise;
  surfaceMomentOrder = 6;
  for (auto* rule : cfwLS) {
    rule->SetIntegrationDirection(0);
    rule->SetDirectionValidation(0);
    rule->SetOuterQuadratureRules(surfaceQuadratureRules);
  }
  rk4MinFace = rk4MaxFace = {RK4FaceType::Slip, RK4FaceType::Wall};
  mesh.EnableMetisLevelSelectivePartitioning(levelC, levelF);
  mesh.GenerateCoarseBoxMesh(cfg.n[0], cfg.n[1], 0, cfg.x_min[0], cfg.x_max[0],
                             cfg.x_min[1], cfg.x_max[1], 0., 0., QUAD9, "seventh");
  InitializeSurfaceQuadrature(*mesh.GetLevel(0));
  mesh.RefineMesh(levelF+1, levelF+1, nullptr);
  RefineElement quadProjection(1, "quad", "linear", "fifth", "fifth", "legendre");
  PMatrix[QUAD] = quadProjection.GetProlongationMatrix();
}

inline void addFields(MultiLevelSolution& fields, bool withFraction) {
  fields.AddSolution("Psi", LAGRANGE, SECOND, 0, false);
  for (const auto& name : velocity) fields.AddSolution(name.c_str(), LAGRANGE, SECOND, 2);
  for (const auto& name : pressure) fields.AddSolution(name.c_str(), LAGRANGE, FIRST, 2);
  fields.AddSolution("C", DISCONTINUOUS_POLYNOMIAL, ZERO, 0, false);
  if (withFraction) fields.AddSolution("Ccons", DISCONTINUOUS_POLYNOMIAL, ZERO, 0, false);
  fields.Initialize("All");
  fields.AttachSetBoundaryConditionFunction(boundary);
  fields.GenerateBdc("All");
}

inline void refreshGeometry(MultiLevelSolution& fields) {
  InvalidatePhaseGeometryCaches();
  UpdateColorFunction(fields, "Psi", "C");
  RestrictPWDCField(fields, "C", levelC, levelF);
}

inline void copyFields(MultiLevelSolution& source, MultiLevelSolution& dest,
                       const std::vector<std::string>& names, bool history = false) {
  Solution* from = source.GetSolutionLevel(levelC);
  Solution* to = dest.GetSolutionLevel(levelC);
  for (const auto& name : names) {
    const unsigned i = source.GetIndex(name.c_str()), j = dest.GetIndex(name.c_str());
    *to->_Sol[j] = *from->_Sol[i];
    if (history) *to->_SolOld[j] = *from->_SolOld[i];
  }
}

inline void solveFlow(MultiLevelSolution& state, const SimulationConfig& cfg,
                      unsigned step, double dt, double hC) {
  state.CopySolutionToOldSolution();
  MultiLevelMesh mesh(*state.GetMultilevelMesh(), 0, levelC+1, "seventh");
  MultiLevelSolution flow(&mesh);
  addFields(flow, false);
  copyFields(state, flow, velocity, true);
  copyFields(state, flow, pressure);

  // The flow classification is temporary. Neither the interface nor
  // Ccons is edited to stabilize unsupported pressure cells.
  ReclassifyUnsupportedPressureCells(state, "C", levelF, levelF);
  RestrictPWDCField(state, "C", levelC, levelF);
  copyFields(state, flow, {"C"});
  RestrictPWDCField(flow, "C", 0, levelC);
  SetUnphysicalPressureDofs(flow, "C", pressure, 0, levelC, {0.,0.}, true);

  MultiLevelProblem problem(&flow);
  auto& ns = problem.add_system<TransientNonlinearImplicitSystem>("NS");
  for (const auto& name : velocity) ns.AddSolutionToSystemPDE(name.c_str());
  for (const auto& name : pressure) ns.AddSolutionToSystemPDE(name.c_str());

  ns.SetExtraSparsityFunction([&](LinearEquation& eq, auto& localD, auto& localO,
                                  auto& remoteO, auto& remoteD) {
    if (eq._msh->GetLevel() != levelC) return;
    for (const auto& name : velocity)
      GetGPSparsityPattern(problem, "C", name, levelC, levelC, 0, localD, localO, remoteO, remoteD);
    for (unsigned i = 0; i < pressure.size(); ++i)
      GetGPSparsityPattern(problem, "C", pressure[i], levelC, levelC, i+1, localD, localO, remoteO, remoteD);
  });
  ns.SetAssembleFunction(AssembleMultiphase);
  // ex46 advances the staggered velocity to the midpoint on startup.
  static double interval;
  interval = step == 1 ? .5*dt : dt;
  ns.AttachGetTimeIntervalFunction([](double) { return interval; });
  const auto scheme = step == 1 ? TimeDiscretization::BackEuler : TimeDiscretization::CrankNicholson;
  problem.SetMultiphaseParams(&state, levelF, levelC, 0, hC, cfg.properties, scheme, true, false, 0.);

  std::vector<unsigned> v, p;
  for (const auto& name : velocity) v.push_back(ns.GetSolPdeIndex(name.c_str()));
  for (const auto& name : pressure) p.push_back(ns.GetSolPdeIndex(name.c_str()));
  FieldSplitTree vs(PREONLY, MULTIGRID_PRECOND, v, "Velocity");
  FieldSplitTree ps(PREONLY, MULTIGRID_PRECOND, p, "Pressure");
  for (auto* block : {&vs,&ps}) {
    block->MgSetSolverFineGrids(CHEBYSHEV);
    block->MgSetPreconditionerFineGrids(JACOBI_PRECOND);
    block->MgSetParameters(4,4,0);
  }
  std::vector<FieldSplitTree*> blocks = {&vs,&ps};
  FieldSplitTree split(GMRES, FIELDSPLIT_SCHUR_PRECOND, blocks, "Navier-Stokes");
  split.SetTolerances(1.e-8, 1.e-12, 1.e+50, 50);
  ns.SetLinearEquationSolverType(FEMuS_FIELDSPLIT, INCLUDE_COARSE_LEVEL_TRUE);
  ns.SetMaxNumberOfNonLinearIterations(1);
  ns.SetMaxNumberOfLinearIterations(10);
  ns.SetMgType(V_CYCLE);
  ns.init();
  ns.SetOuterSolver(FGMRES);
  ns.SetFieldSplitTree(&split);
  ns.SetTolerances(1.e-8, 1.e-12, 1.e+50, 200);
  ns.SetAbsoluteLinearConvergenceTolerance(1.e-8);
  for (unsigned l = 0; l <= levelC; ++l)
    ns._LinSolver[l]->SetSolution(&flow.GetSolutionLevel(l)->_Sol);
  ns.Solve();

  copyFields(flow, state, velocity, true);
  copyFields(flow, state, pressure);
  EnforceRK4VelocityBoundary(state, velocity, levelC, cfg.x_min, cfg.x_max);
  ProlongVelocityAndPressureToFineLevel(state, velocity, pressure, levelC);
  refreshGeometry(state);
}

} // namespace ex48
