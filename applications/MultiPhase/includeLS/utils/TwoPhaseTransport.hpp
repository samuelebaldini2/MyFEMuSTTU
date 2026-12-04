#pragma once

#include "TwoPhaseMarkerPoints.hpp"
#include <algorithm>
#include <array>
#include <limits>

void RungeKutta4(std::vector<MyVector<double>> &X, MultiLevelSolution & mlSol, BBoxToIel & bbox, const std::vector<double> x_min, const std::vector<double> x_max, const std::vector<std::string> &velName, const unsigned vlevel, const double dt);

// void rkStep(MultiLevelSolution & mlSol,
//             BBoxToIel & bbox,
//             const std::vector<double> x_min,
//             const std::vector<double> x_max,
//             const std::vector<MyVector<double>> &X,
//             std::vector<std::vector<MyVector<double>>> &K,
//             const unsigned rkStep,
//             const std::vector<std::string> &velName,
//             const unsigned vlevel,
//             const double dt,
//             const double c,
//             const std::vector<double> &a);

enum class RK4FaceType {
  Open,
  Slip,
  Wall
};

static std::vector<RK4FaceType> rk4MinFace;
static std::vector<RK4FaceType> rk4MaxFace;
static bool interpolationAudit = false;

inline bool RK4ConstrainedCoordinate(
    const std::vector<MyVector<double>>& X,
    const unsigned i,
    const unsigned d,
    const std::vector<double>& x_min,
    const std::vector<double>& x_max,
    double& value);

void rkStep(MultiLevelSolution& mlSol, BBoxToIel& bbox, const std::vector<double>& x_min, const std::vector<double>& x_max, const std::vector<MyVector<double>>& X, std::vector<std::vector<MyVector<double>>>& K, const unsigned rk, const std::vector<std::string>& velName, const unsigned vLevel, const double dt, const double c, const std::vector<double>& a, std::vector<bool>& failed);

inline bool CheckPointBoundingBox(std::vector<MyVector<double>>& X, const unsigned i, const std::vector<double>& x_min, const std::vector<double>& x_max);

// Optional provenance for diagnostic interpolation only: chosen leaf rank,
// element ID and refinement level, in the original local point order.
struct InterpolationSourceTrace {
  std::vector<std::array<unsigned,3>> source;
};
void InterpolateSolution(LevelMarkers &l0, MultiLevelSolution &mlSol0, BBoxToIel &bbox, std::vector<MyVector<double>> &X, const std::vector< std::string >solName, const unsigned level, const double c, InterpolationSourceTrace* trace = nullptr);

void ProjectSolution(MultiLevelSolution &mlSol0 /* target */, MultiLevelSolution &mlSol1 /* source */, BBoxToIel &bbox, const std::vector<double> x_min, const std::vector<double> x_max, const std::vector<std::string> solName, const unsigned s0Level, const unsigned s1Level, const std::vector<std::string> vName = {}, const unsigned vLevel = UINT_MAX, const Boundary& bd_inflow = Boundary(), const double dt = 0., const double time = 0., const double period = 0.);

// inline bool CheckPointBoundingBox(std::vector<MyVector<double>>& X, const unsigned i, const std::vector<double>& x_min, const std::vector<double>& x_max) {
//   const unsigned dim = X.size();
//   const double tol = 1.e-12;

//   // Check whether the entire point is admissible.
//   for(unsigned d = 0; d < dim; ++d) {
//     const double x = X[d][i];

//     if(!std::isfinite(x)) return false;

//     if(x < x_min[d] - tol || x > x_max[d] + tol) {
//       return false;
//     }
//   }

//   // Move boundary points slightly inside the domain.
//   for(unsigned d = 0; d < dim; ++d) {
//     if(X[d][i] <= x_min[d] + tol) {
//       X[d][i] = x_min[d] + tol;
//     }
//     else if(X[d][i] >= x_max[d] - tol) {
//       X[d][i] = x_max[d] - tol;
//     }
//   }

//   return true;
// }

inline bool CheckPointBoundingBox(
    std::vector<MyVector<double>>& X,
    const unsigned i,
    const std::vector<double>& x_min,
    const std::vector<double>& x_max) {

  const unsigned dim = X.size();
  const double tol = 1.e-12;

  for(unsigned d = 0; d < dim; ++d) {

    const double x = X[d][i];

    if(!std::isfinite(x))
      return false;

    if(x < x_min[d] - tol ||
       x > x_max[d] + tol)
      return false;
  }

  // Correct roundoff excursions without moving
  // boundary points into the interior.
  for(unsigned d = 0; d < dim; ++d) {

    if(X[d][i] < x_min[d])
      X[d][i] = x_min[d];

    else if(X[d][i] > x_max[d])
      X[d][i] = x_max[d];
  }

  return true;
}

void ProjectSolution(MultiLevelSolution & mlSol0 /* marker receive */, MultiLevelSolution & mlSol1 /* marker send */, BBoxToIel & bbox, const std::vector<double> x_min, const std::vector<double> x_max, const std::vector<std::string> solName, const unsigned s0Level, const unsigned s1Level, const std::vector<std::string> vName, const unsigned vLevel, const Boundary & bd, const double dt, const double time, const double period) {
  assert(!solName.empty());
  const unsigned nFields = solName.size();

  const unsigned solType = mlSol0.GetSolutionType(solName[0].c_str());

  assert(solType <= 2);

  for (unsigned k = 0; k < solName.size(); ++k) {
    const unsigned solType0 = mlSol0.GetSolutionType(solName[k].c_str());

    const unsigned solType1 = mlSol1.GetSolutionType(solName[k].c_str());

    assert(solType0 == solType);
    assert(solType1 == solType);
  }

  MultiLevelMesh &mlMsh0 = *mlSol0.GetMultilevelMesh();

  // Extract all Psi grid points on the finest level of mlSol1
  std::vector<MyVector<double>> X1;
  GetAllSolutionPoints(mlSol1, solName[0], s1Level, X1);

  // const unsigned dim = X1.size();
  // const double tol = 1.e-12;

  // for(unsigned i = X1[0].begin(); i < X1[0].end(); ++i) {
  //   for(unsigned d = 0; d < dim; ++d) {
  //     if(X1[d][i] <= x_min[d] + tol && X1[d][i] >= x_min[d] - tol) X1[d][i] = x_min[d];
  //     else if(X1[d][i] >= x_max[d] - tol && X1[d][i] <= x_max[d] + tol) X1[d][i] = x_max[d];
  //   }
  // }

  const unsigned dim = X1.size();

  for(unsigned i = X1[0].begin(); i < X1[0].end(); ++i) {
    if(!CheckPointBoundingBox(X1, i, x_min, x_max)) {
      int iproc;
      MPI_Comm_rank(MPI_COMM_WORLD, &iproc);

      std::cerr << std::setprecision(17) << "ProjectSolution: invalid initial point" << ", rank = " << iproc << ", point = " << i;

      for(unsigned d = 0; d < dim; ++d) {
        std::cerr << ", x[" << d << "] = " << X1[d][i];
      }

      std::cerr << std::endl;

      MPI_Abort(MPI_COMM_WORLD, 1);
    }
  }

  if(fabs(dt) > 1.0e-10) {
    // The sign-preservation argument requires actual wall invariance, not only
    // a zero normal velocity at the arrival node. Check the real departure points.
    std::vector<unsigned char> wallMask(X1[0].end()-X1[0].begin(),0);
    std::vector<double> wallTol(dim);
    for(unsigned d = 0; d < dim; ++d) wallTol[d] = 128.*std::numeric_limits<double>::epsilon()*std::max({std::abs(x_min[d]),std::abs(x_max[d]),x_max[d]-x_min[d]});
    for(unsigned i = X1[0].begin(); i < X1[0].end(); ++i) for(unsigned d = 0; d < dim && d < 3; ++d) {
      if(d < rk4MinFace.size() && rk4MinFace[d] != RK4FaceType::Open && std::abs(X1[d][i]-x_min[d]) <= wallTol[d]) wallMask[i-X1[0].begin()] |= 1u<<(2*d);
      if(d < rk4MaxFace.size() && rk4MaxFace[d] != RK4FaceType::Open && std::abs(X1[d][i]-x_max[d]) <= wallTol[d]) wallMask[i-X1[0].begin()] |= 1u<<(2*d+1);
    }
    RungeKutta4(X1,mlSol0,bbox,x_min,x_max,vName,vLevel,dt);
    for(unsigned i = X1[0].begin(); i < X1[0].end(); ++i) for(unsigned d = 0; d < dim && d < 3; ++d) for(unsigned s = 0; s < 2; ++s) {
      if(!(wallMask[i-X1[0].begin()] & (1u<<(2*d+s)))) continue;
      const double bound = s ? x_max[d] : x_min[d];
      if(!std::isfinite(X1[d][i]) || std::abs(X1[d][i]-bound) > wallTol[d]) {
        int rank; MPI_Comm_rank(MPI_COMM_WORLD,&rank);
        std::cerr << std::setprecision(17) << "BOUNDARY DEPARTURE VIOLATION: rank=" << rank << ", dof=" << i << ", wall=" << 2*d+s << ", departure=" << X1[d][i] << ", bound=" << bound << std::endl;
        MPI_Abort(MPI_COMM_WORLD,1);
      }
    }
  }

  LevelMarkers l0;
  double useSol = 1.; // rather than solOld = 0.
  InterpolateSolution(l0, mlSol0, bbox, X1, solName, s0Level, useSol);

  MultiLevelMesh &mlMsh1 = *mlSol1.GetMultilevelMesh();
  const unsigned level1 = s1Level;

  Solution &sol1 = *mlSol1.GetLevel(level1);

  for(unsigned k = 0; k < nFields; k++) {
    const unsigned solIndex1 = mlSol1.GetIndex(solName[k].c_str());

    auto &solVec1 = sol1._Sol[solIndex1];

    const MyVector<double> &psiProjected = l0.GetFields()[k];
    const std::vector<bool> &isInsideDomain = l0.GetPointInsideDomain();

    // solVec1->zero();
    // unsigned offset = psiProjected.begin();
    // for (unsigned i = psiProjected.begin(); i < psiProjected.end(); ++i) {
    //   if (isInsideDomain[i - offset]) {
    //     solVec1->set(i, psiProjected[i]);
    //   }
    //   else { // TODO add boundarycondition for psi
    //     // throw std::runtime_error("POINT OUTSIDE THE DOMAIN");
    //     std::cerr << std::setprecision(17);
    //     std::cerr << "POINT OUTSIDE THE DOMAIN" << std::endl;
    //     std::cerr << X1[0][i] << " " << X1[1][i] << std::endl;
    //     abort();
    //     std::vector<double> x1 = (dim == 1) ? std::vector<double>({X1[0][i]})
    //                              : (dim == 2) ? std::vector<double>({X1[0][i], X1[1][i]})
    //                              : std::vector<double>({X1[0][i], X1[1][i], X1[2][i]});

    //     double value = bd.getValue(x1, time + dt, period, dt);
    //     solVec1->set(i, value);

    //   }
    // }
    // solVec1->close();
    const unsigned offset = psiProjected.begin();

    for(unsigned i = psiProjected.begin(); i < psiProjected.end(); ++i) {
      if(isInsideDomain[i - offset] && std::isfinite(psiProjected[i])) {
        solVec1->set(i, psiProjected[i]);
      }
      else {
        int iproc;
        MPI_Comm_rank(MPI_COMM_WORLD, &iproc);

        std::cerr << std::setprecision(17) << "PROJECT SOLUTION: INVALID INTERPOLATION" << ", rank = " << iproc << ", point = " << i << ", dt = " << dt;

        for(unsigned d = 0; d < dim; ++d) {
          std::cerr << ", x[" << d << "] = "<< X1[d][i];
        }

        std::cerr << std::endl;

        MPI_Abort(MPI_COMM_WORLD, 1);
      }
    }

    solVec1->close();
  }
}

inline void PrintRK4Rejection(const unsigned reason, const std::vector<MyVector<double>>& X, const unsigned i, const unsigned stage, const double dt) {
  static unsigned reported[6] = {};
  static const char* names[6] = {"STAGE_OUTSIDE_BOX","STAGE_LOCALIZATION","STAGE_NONFINITE_VELOCITY","FINAL_OUTSIDE_BOX","FINAL_LOCALIZATION","FINAL_NONFINITE_VELOCITY"};
  if(reason >= 6 || reported[reason] >= 12) return;
  ++reported[reason];
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD,&rank);
  std::cerr << std::scientific << std::setprecision(17) << "RK4 REJECTION: " << names[reason] << ", rank = " << rank << ", point = " << i << ", stage = " << stage << ", dt = " << dt;
  for(unsigned d = 0; d < X.size(); ++d) std::cerr << ", x[" << d << "] = " << X[d][i];
  std::cerr << std::endl;
}

inline void EnforceRK4VelocityBoundary(MultiLevelSolution& mlSol, const std::vector<std::string>& velName, const unsigned level, const std::vector<double>& x_min, const std::vector<double>& x_max) {
  if(velName.empty()) return;
  std::vector<MyVector<double>> X;
  GetAllSolutionPoints(mlSol,velName[0],level,X);
  Solution* sol = mlSol.GetSolutionLevel(level);
  const unsigned type = mlSol.GetSolutionType(velName[0].c_str());
  double localMax = 0.;
  unsigned long long localCount = 0;
  for(unsigned d = 0; d < velName.size(); ++d) {
    if(mlSol.GetSolutionType(velName[d].c_str()) != type) throw std::runtime_error("Velocity components must have the same FE space");
    const unsigned index = mlSol.GetIndex(velName[d].c_str());
    NumericVector* u = sol->_Sol[index];
    NumericVector* old = sol->GetSolutionTimeOrder(index) == 2 && index < sol->_SolOld.size() ? sol->_SolOld[index] : nullptr;
    if(u->first_local_index() != X[0].begin() || u->last_local_index() != X[0].end()) { std::cerr << "Velocity DOF and coordinate layouts differ" << std::endl; MPI_Abort(MPI_COMM_WORLD,1); }
    for(unsigned i = X[0].begin(); i < X[0].end(); ++i) {
      double bound;
      if(!RK4ConstrainedCoordinate(X,i,d,x_min,x_max,bound)) continue;
      const double value = (*u)(i);
      const double previous = old ? (*old)(i) : 0.;
      if(!std::isfinite(value) || !std::isfinite(previous)) { std::cerr << "Nonfinite constrained velocity DOF = " << i << std::endl; MPI_Abort(MPI_COMM_WORLD,1); }
      localMax = std::max(localMax,std::max(std::abs(value),std::abs(previous)));
      if(value != 0.) u->set(i,0.);
      if(old && previous != 0.) old->set(i,0.);
      if(value != 0. || previous != 0.) ++localCount;
    }
    u->close();
    if(old) old->close();
  }
  double globalMax = 0.;
  unsigned long long globalCount = 0;
  MPI_Allreduce(&localMax,&globalMax,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
  MPI_Allreduce(&localCount,&globalCount,1,MPI_UNSIGNED_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD,&rank);
  if(rank == 0 && (interpolationAudit || globalMax > 1.e-10)) {
    const auto flags = std::cout.flags();
    const auto precision = std::cout.precision();
    std::cout << std::scientific << std::setprecision(8) << "VELOCITY BOUNDARY ENFORCEMENT: level = " << level << ", corrected DOFs = " << globalCount << ", max correction = " << globalMax << std::endl;
    std::cout.flags(flags);
    std::cout.precision(precision);
  }
}

void TryRungeKutta4(std::vector<MyVector<double>>& X, MultiLevelSolution& mlSol, BBoxToIel& bbox, const std::vector<double>& x_min, const std::vector<double>& x_max, const std::vector<std::string>& velName, const unsigned vLevel, const double dt, std::vector<bool>& failed) {
  const unsigned dim = X.size();

  const unsigned first = X[0].begin();
  const unsigned last = X[0].end();

  failed.assign(last - first, false);

  const unsigned rk_nsteps = 4;

  // Frozen velocity field.
  const std::vector<double> c = { 1., 1., 1., 1. };

  const std::vector<std::vector<double>> a = { {}, {0.5}, {0., 0.5}, {0., 0., 1.} };

  const std::vector<double> b = { 1. / 6., 1. / 3., 1. / 3., 1. / 6. };

  const std::vector<MyVector<double>> Xold = X;

  std::vector<std::vector<MyVector<double>>> K;

  // Runge-Kutta stages.
  for(unsigned rk = 0; rk < rk_nsteps; ++rk) {
    rkStep(mlSol, bbox, x_min, x_max, Xold, K, rk, velName, vLevel, dt, c[rk], a[rk], failed);
  }

  // Compute final coordinates.
  for(unsigned i = first; i < last; ++i) {
    const unsigned p = i - first;

    if(!failed[p]) {
      for(unsigned d = 0; d < dim; ++d) {
        for(unsigned rk = 0; rk < rk_nsteps; ++rk) {
          X[d][i] += dt * b[rk] * K[rk][d][i];
        }
      }

      for(unsigned d = 0; d < dim; ++d) {

        double value;

        if(RK4ConstrainedCoordinate(
            Xold, i, d, x_min, x_max, value))
          X[d][i] = value;
      }

      if(!CheckPointBoundingBox(X, i, x_min, x_max)) {
        PrintRK4Rejection(3,X,i,4,dt);
        failed[p] = true;
      }
    }

    // Restore the original coordinates of rejected points.
    if(failed[p]) {
      for(unsigned d = 0; d < dim; ++d) {
        X[d][i] = Xold[d][i];
      }
    }
  }

  // Check final coordinates against the physical mesh.
  LevelMarkers l0;

  InterpolateSolution(l0, mlSol, bbox, X, velName, vLevel, 1.);

  const std::vector<bool>& inside = l0.GetPointInsideDomain();

  assert(inside.size() == failed.size());

  for(unsigned i = first; i < last; ++i) {
    const unsigned p = i - first;
    if(!inside[p]) {
      if(!failed[p]) PrintRK4Rejection(4,X,i,4,dt);
      failed[p] = true;
    }
    for(unsigned d = 0; d < dim; ++d) {
      if(!std::isfinite(l0.GetFields()[d][i])) {
        if(!failed[p]) PrintRK4Rejection(5,X,i,4,dt);
        failed[p] = true;
      }
    }
    if(failed[p]) {
      for(unsigned d = 0; d < dim; ++d) {
        X[d][i] = Xold[d][i];
      }
    }
  }
}

void RungeKutta4Adaptive(std::vector<MyVector<double>>& X, MultiLevelSolution& mlSol, BBoxToIel& bbox, const std::vector<double>& x_min, const std::vector<double>& x_max, const std::vector<std::string>& velName, const unsigned vLevel, const double dt, const unsigned depth = 0) {
  const unsigned dim = X.size();
  const unsigned maxDepth = 20;

  std::vector<bool> failed;

  TryRungeKutta4(X, mlSol, bbox, x_min, x_max, velName, vLevel, dt, failed);

  const unsigned first = X[0].begin();
  const unsigned last = X[0].end();

  std::vector<unsigned> failedIds;

  for(unsigned i = first; i < last; ++i) {
    if(failed[i - first]) {
      failedIds.push_back(i);
    }
  }

  const unsigned localFailed = failedIds.size();

  unsigned globalFailed = 0;

  MPI_Allreduce(&localFailed, &globalFailed, 1, MPI_UNSIGNED, MPI_SUM, MPI_COMM_WORLD);

  if(globalFailed == 0) return;

  int iproc;
  MPI_Comm_rank(MPI_COMM_WORLD, &iproc);

  if(iproc == 0) {
    const auto flags = std::cout.flags();
    const auto precision = std::cout.precision();
    std::cout << "RK4 substepping:" << " failed points = " << globalFailed << ", depth = " << depth << ", dt = " << std::scientific << std::setprecision(17) << dt << std::endl;
    std::cout.flags(flags);
    std::cout.precision(precision);
  }

  // Stop if the maximum subdivision depth is reached.
  if(depth >= maxDepth) {
    for(unsigned j = 0; j < localFailed; ++j) {
      const unsigned i = failedIds[j];

      std::cerr << std::setprecision(17) << "RK4 FAILURE" << ", rank = " << iproc << ", point = " << i << ", dt = " << dt;

      for(unsigned d = 0; d < dim; ++d) {
        std::cerr << ", x[" << d << "] = " << X[d][i];
      }

      std::cerr << std::endl;
    }

    MPI_Abort(MPI_COMM_WORLD, 1);
  }

  // Extract only rejected points.
  std::vector<MyVector<double>> Xfailed(dim);

  for(unsigned d = 0; d < dim; ++d) {
    std::vector<double> localX(localFailed);

    for(unsigned j = 0; j < localFailed; ++j) {
      localX[j] = X[d][failedIds[j]];
    }

    Xfailed[d].buildFromLocal(localX);
  }

  // First half step.
  RungeKutta4Adaptive(Xfailed, mlSol, bbox, x_min, x_max, velName, vLevel, 0.5 * dt, depth + 1);

  // Second half step.
  RungeKutta4Adaptive(Xfailed, mlSol, bbox, x_min, x_max, velName, vLevel, 0.5 * dt, depth + 1);

  // Copy corrected positions back to the original vector.
  for(unsigned d = 0; d < dim; ++d) {
    const unsigned failedOffset = Xfailed[d].begin();

    for(unsigned j = 0; j < localFailed; ++j) {
      X[d][failedIds[j]] = Xfailed[d][failedOffset + j];
    }
  }
}

void RungeKutta4(std::vector<MyVector<double>>& X, MultiLevelSolution& mlSol, BBoxToIel& bbox, const std::vector<double> x_min, const std::vector<double> x_max, const std::vector<std::string>& velName, const unsigned vLevel, const double dt) {
  // Check and offset initial points.
  for(unsigned i = X[0].begin(); i < X[0].end(); ++i) {
    if(!CheckPointBoundingBox(X, i, x_min, x_max)) {
      std::cerr << std::setprecision(17) << "RK4: invalid starting point" << ", point = " << i;

      for(unsigned d = 0; d < X.size(); ++d) {
        std::cerr << ", x[" << d << "] = " << X[d][i];
      }

      std::cerr << std::endl;

      MPI_Abort(MPI_COMM_WORLD, 1);
    }
  }

  RungeKutta4Adaptive(X, mlSol, bbox, x_min, x_max, velName, vLevel, dt);
}

// void RungeKutta4(std::vector<MyVector<double>> &X,
//                  MultiLevelSolution & mlSol,
//                  BBoxToIel & bbox,
//                  const std::vector<double> x_min,
//                  const std::vector<double> x_max,
//                  const std::vector<std::string> &velName,
//                  const unsigned vLevel,
//                  const double dt) {
//   const unsigned &dim = X.size();
//   const unsigned rk_nsteps = 4;
//   // const std::vector <double> c_forward = {0., 0.5, 0.5, 1.};
//   // const std::vector <double> c_backward = {1., 0.5, 0.5, 0.};
//   // const std::vector <double> c = (dt > 0) ? c_forward : c_backward;
//   const std::vector <double> c = {1., 1., 1., 1.};
//   const std::vector<std::vector <double> > a = {{}, {0.5}, {0, 0.5}, {0., 0., 1.}};
//   const std::vector <double> b = {1. / 6., 1. / 3., 1. / 3., 1. / 6.} ;
//   std::vector<MyVector<double>> Xold = X;
//   std::vector<std::vector<MyVector<double>>> K;
//   for(unsigned rk = 0; rk < rk_nsteps; rk++) {
//     rkStep(mlSol, bbox, x_min, x_max, X, K, rk, velName, vLevel, dt, c[rk], a[rk]);
//   }
//   for(unsigned rk = 0; rk < rk_nsteps; rk++) {
//     for(unsigned d = 0; d < dim; d++) {
//       for(unsigned i = X[d].begin(); i < X[d].end(); i++) {
//         X[d][i] += dt * K[rk][d][i] * b[rk];
//       }
//     }
//   }

//   for(unsigned i = X[0].begin(); i < X[0].end(); ++i) {
//     for(unsigned d = 0; d < dim; ++d) {
//       if(X[d][i] < x_min[d]) {
//         X[d][i] = x_min[d];
//       }
//       else if(X[d][i] > x_max[d]) {
//         X[d][i] = x_max[d];
//       }
//     }
//   }

// }

// void rkStep(MultiLevelSolution & mlSol,
//             BBoxToIel & bbox,
//             const std::vector<double> x_min,
//             const std::vector<double> x_max,
//             const std::vector<MyVector<double>> &X,
//             std::vector<std::vector<MyVector<double>>> &K,
//             const unsigned rkStep,
//             const std::vector<std::string> &vName,
//             const unsigned vLevel,
//             const double dt,
//             const double c,
//             const std::vector<double> &a) {
//   assert (a.size() == rkStep);
//   assert(!vName.empty());
//   const unsigned nFields = vName.size();

//   assert(X.size() == nFields);

//   assert(K.size() == rkStep);
//   for (unsigned j = 0; j < rkStep; ++j) {
//     assert(K[j].size() == nFields);
//     for (unsigned d = 0; d < nFields; ++d) {
//       assert(K[j][d].begin() == X[d].begin());
//       assert(K[j][d].end()   == X[d].end());
//     }
//   }

//   const unsigned velType =
//     mlSol.GetSolutionType(vName[0].c_str());

//   assert(velType <= 2);

//   for (unsigned k = 0; k < vName.size(); ++k) {
//     const unsigned velTypek =
//       mlSol.GetSolutionType(vName[k].c_str());
//     assert(velTypek == velType);
//   }

//   MultiLevelMesh &mlMsh = *mlSol.GetMultilevelMesh();

//   //const unsigned nLevels = mlMsh.GetNumberOfLevels();

//   // Extract all Psi grid points on the finest level of mlSol1
//   std::vector<MyVector<double>> Xk = X;
//   for(unsigned d = 0; d < nFields; d++) {
//     for (unsigned i = Xk[d].begin(); i < Xk[d].end(); ++i) {
//       for(unsigned j = 0; j < a.size(); j++) {
//         Xk[d][i] += a[j] * K[j][d][i] * dt;
//       }
//     }
//   }

//   for(unsigned i = Xk[0].begin(); i < Xk[0].end(); ++i) {
//     for(unsigned d = 0; d < nFields; ++d) {
//       if(Xk[d][i] < x_min[d]) {
//         Xk[d][i] = x_min[d];
//       }
//       else if(Xk[d][i] > x_max[d]) {
//         Xk[d][i] = x_max[d];
//       }
//     }
//   }

//   LevelMarkers l0;

//   InterpolateSolution(l0, mlSol, bbox, Xk, vName, vLevel,  c);

//   K.resize(rkStep + 1);
//   K[rkStep].resize(nFields);
//   for(unsigned d = 0; d < nFields; d++) {
//     K[rkStep][d] = l0.GetFields()[d];
//   }
//   if(rkStep > 0) { // to check if marker went out the domain
//     const std::vector<bool> &isInsideDomain = l0.GetPointInsideDomain();
//     const unsigned offset = K[rkStep][0].begin();
//     const unsigned offsetp1 = K[rkStep][0].end();
//     for (unsigned i = offset; i < offsetp1; ++i) {
//       if (!isInsideDomain[i - offset]) {
//         for(unsigned d = 0; d < nFields; d++) {
//           K[rkStep][d][i] = K[rkStep - 1][d][i];
//         }
//       }
//     }
//   }
// }

inline bool RK4ConstrainedCoordinate(
    const std::vector<MyVector<double>>& X,
    const unsigned i,
    const unsigned d,
    const std::vector<double>& x_min,
    const std::vector<double>& x_max,
    double& value) {

  const double tol = 1.e-12;
  bool wall = false;

  value = X[d][i];

  for(unsigned k = 0; k < X.size(); ++k) {

    RK4FaceType type = RK4FaceType::Open;
    double bound = X[k][i];

    if(k < rk4MinFace.size() &&
       rk4MinFace[k] != RK4FaceType::Open &&
       std::abs(X[k][i] - x_min[k]) <= tol) {

      type = rk4MinFace[k];
      bound = x_min[k];
    }
    else if(k < rk4MaxFace.size() &&
            rk4MaxFace[k] != RK4FaceType::Open &&
            std::abs(X[k][i] - x_max[k]) <= tol) {

      type = rk4MaxFace[k];
      bound = x_max[k];
    }

    if(type == RK4FaceType::Wall)
      wall = true;

    if(k == d && type != RK4FaceType::Open) {
      value = bound;
      return true;
    }
  }

  return wall;
}

void rkStep(MultiLevelSolution& mlSol, BBoxToIel& bbox, const std::vector<double>& x_min, const std::vector<double>& x_max, const std::vector<MyVector<double>>& X, std::vector<std::vector<MyVector<double>>>& K, const unsigned rk, const std::vector<std::string>& velName, const unsigned vLevel, const double dt, const double c, const std::vector<double>& a, std::vector<bool>& failed) {
  const unsigned dim = X.size();

  const unsigned first = X[0].begin();
  const unsigned last = X[0].end();

  assert(dim == velName.size());
  assert(a.size() == rk);
  assert(K.size() == rk);
  assert(failed.size() == last - first);

  std::vector<MyVector<double>> Xk = X;

  // Compute intermediate RK coordinates.
  for(unsigned i = first; i < last; ++i) {
    const unsigned p = i - first;

    if(failed[p]) continue;

    for(unsigned d = 0; d < dim; ++d) {
      for(unsigned j = 0; j < rk; ++j) {
        Xk[d][i] += dt * a[j] * K[j][d][i];
      }
    }

    for(unsigned d = 0; d < dim; ++d) {

      double value;

      if(RK4ConstrainedCoordinate(
          X, i, d, x_min, x_max, value))
        Xk[d][i] = value;
    }

    // Reject points that genuinely leave the domain.
    if(!CheckPointBoundingBox(Xk, i, x_min, x_max)) {
      PrintRK4Rejection(0,Xk,i,rk,dt);
      failed[p] = true;

      if(rk == 0) {
        std::cerr << std::setprecision(17) << "RK4: invalid initial coordinates" << ", point = " << i;

        for(unsigned d = 0; d < dim; ++d) {
          std::cerr << ", x[" << d << "] = " << X[d][i];
        }

        std::cerr << std::endl;

        MPI_Abort(MPI_COMM_WORLD, 1);
      }

      // Restore valid coordinates before point localization.
      for(unsigned d = 0; d < dim; ++d) {
        Xk[d][i] = X[d][i];
      }
    }
  }

  LevelMarkers l0;

  InterpolateSolution(l0, mlSol, bbox, Xk, velName, vLevel, c);

  const std::vector<bool>& inside = l0.GetPointInsideDomain();

  assert(inside.size() == failed.size());

  K.push_back(l0.GetFields());

  double localBoundaryVelocity = 0.;
  unsigned long long localViolations = 0;
  for(unsigned i = first; i < last; ++i) {
    const unsigned p = i - first;
    if(!inside[p]) {
      if(!failed[p]) PrintRK4Rejection(1,Xk,i,rk,dt);
      failed[p] = true;
    }
    for(unsigned d = 0; d < dim; ++d) {
      if(!std::isfinite(K[rk][d][i])) {
        if(!failed[p]) PrintRK4Rejection(2,Xk,i,rk,dt);
        failed[p] = true;
      }
    }
    if(!failed[p]) {
      for(unsigned d = 0; d < dim; ++d) {
        double value;
        if(RK4ConstrainedCoordinate(Xk,i,d,x_min,x_max,value)) {
          const double raw = std::abs(K[rk][d][i]);
          localBoundaryVelocity = std::max(localBoundaryVelocity,raw);
          if(raw > 1.e-10) ++localViolations;
          K[rk][d][i] = 0.;
        }
      }
      continue;
    }

    // Reducing dt cannot correct an invalid initial point.
    if(rk == 0) {
      std::cerr << std::setprecision(17) << "RK4: invalid initial point" << ", point = " << i;

      for(unsigned d = 0; d < dim; ++d) {
        std::cerr << ", x[" << d << "] = " << X[d][i];
      }

      std::cerr << std::endl;

      MPI_Abort(MPI_COMM_WORLD, 1);
    }

    for(unsigned d = 0; d < dim; ++d) K[rk][d][i] = 0.;
  }
  double globalBoundaryVelocity = 0.;
  unsigned long long globalViolations = 0;
  MPI_Allreduce(&localBoundaryVelocity,&globalBoundaryVelocity,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
  MPI_Allreduce(&localViolations,&globalViolations,1,MPI_UNSIGNED_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD,&rank);
  if(rank == 0 && (interpolationAudit || globalViolations)) {
    const auto flags = std::cout.flags();
    const auto precision = std::cout.precision();
    std::cout << std::scientific << std::setprecision(8) << "RK4 BOUNDARY ENFORCEMENT: stage = " << rk << ", violations = " << globalViolations << ", max raw constrained velocity = " << globalBoundaryVelocity << std::endl;
    std::cout.flags(flags);
    std::cout.precision(precision);
  }
}

void InterpolateSolution(LevelMarkers & l0, MultiLevelSolution & mlSol0, BBoxToIel & bbox, std::vector<MyVector<double>> &X, const std::vector< std::string >solName, const unsigned level, const double c, InterpolationSourceTrace* trace) {
  const unsigned &nFields = solName.size();
  MultiLevelMesh &mlMsh0 = *mlSol0.GetMultilevelMesh();
  const unsigned nLevels = level + 1u; //mlMsh0.GetNumberOfLevels();
  assert(bbox.GetLevel() < nLevels);
  bbox.SetMesh(mlMsh0.GetLevel(bbox.GetLevel()));
  const unsigned bboxLevels = nLevels - bbox.GetLevel();

  std::vector<LevelMarkers> lX(bboxLevels);

  bbox.GetInverseMappingOnCoarseLevel(X, l0, lX[0]);

  for (unsigned k = 1; k < bboxLevels; ++k) {
    bbox.Project(mlMsh0, lX[k - 1], lX[k]);
  }

  const unsigned level0 = nLevels - 1u;

  Mesh &msh0 = *mlMsh0.GetLevel(level0);
  Solution &sol0 = *mlSol0.GetLevel(level0);

  LevelMarkers &lTop = lX.back();
  lTop.GetFields().resize(nFields);

  std::vector<MyVector<double>> &Xi = lTop.GetLocalCoordinates();
  MyVector<unsigned> &Iel = lTop.GetElements();

  const unsigned dim = Xi.size();

  for(unsigned d = 0; d < nFields; d++) {
    const unsigned solIndex0 = mlSol0.GetIndex(solName[d].c_str());

    const unsigned solType = mlSol0.GetSolutionType(solName[d].c_str());

    auto &solNew = sol0._Sol[solIndex0];
    auto &solOld = ( fabs(c - 1.) < 1e-5) ? sol0._Sol[solIndex0] : sol0._SolOld[solIndex0];

    std::vector<double> psiLocal;
    psiLocal.resize(Iel.end() - Iel.begin(), 0.0);

    std::vector<double> xi(dim);
    std::vector<double> phi;

    for (unsigned ip = Iel.begin(); ip < Iel.end(); ++ip) {
      const unsigned iel = Iel[ip];
      short unsigned ielType = msh0.GetElementType(iel);

      for (unsigned k = 0; k < dim; ++k) {
        xi[k] = Xi[k][ip];
      }

      const unsigned nDof = msh0.GetElementDofNumber(iel, solType);

      phi.resize(nDof);

      msh0._finiteElement[ielType][solType]->GetPhi(phi, xi);

      double value = 0.0;
      for (unsigned j = 0; j < nDof; ++j) {
        const unsigned solDof = msh0.GetSolutionDof(j, iel, solType);
        value += phi[j] * ((1. - c) * (*solOld)(solDof) + c * (*solNew)(solDof));
      }

      psiLocal[ip - Iel.begin()] = value;
    }
    lTop.GetFields()[d].buildFromLocal(psiLocal);
  }

  const unsigned geometryFields = nFields+dim+1u;
  const unsigned transferFields = geometryFields+(trace?3u:0u);
  lTop.GetFields().resize(transferFields);
  std::vector<std::vector<double>> geometry(dim+1u,std::vector<double>(Iel.end()-Iel.begin(),0.));
  std::vector<double> xiGeometry(dim), phiGeometry;
  for(unsigned ip = Iel.begin(); ip < Iel.end(); ++ip) {
    const unsigned iel = Iel[ip], geom = msh0.GetElementType(iel), n = msh0.GetElementDofNumber(iel,2);
    for(unsigned d = 0; d < dim; ++d) xiGeometry[d] = Xi[d][ip];
    phiGeometry.resize(n);
    msh0._finiteElement[geom][2]->GetPhi(phiGeometry,xiGeometry);
    double scale = 0.;
    for(unsigned d = 0; d < dim; ++d) {
      long double value = 0.L;
      for(unsigned j = 0; j < n; ++j) {
        const double node = (*msh0._topology->_Sol[d])(msh0.GetSolutionDof(j,iel,2));
        value += static_cast<long double>(phiGeometry[j])*node;
        scale = std::max(scale,std::abs(node));
      }
      geometry[d][ip-Iel.begin()] = static_cast<double>(value);
    }
    geometry[dim][ip-Iel.begin()] = std::max(scale,std::numeric_limits<double>::min());
  }
  for(unsigned d = 0; d <= dim; ++d) lTop.GetFields()[nFields+d].buildFromLocal(geometry[d]);
  if(trace) {
    std::vector<std::vector<double>> provenance(3,std::vector<double>(Iel.end()-Iel.begin()));
    for(unsigned ip=Iel.begin();ip<Iel.end();++ip) {
      provenance[0][ip-Iel.begin()]=msh0.processor_id();
      provenance[1][ip-Iel.begin()]=Iel[ip];
      provenance[2][ip-Iel.begin()]=msh0.el->GetElementLevel(Iel[ip]);
    }
    for(unsigned j=0;j<3;++j) lTop.GetFields()[geometryFields+j].buildFromLocal(provenance[j]);
  }
  std::vector<std::vector<double>> Wfield_r, Wfield_s;
  const bool backward = true;
  for(int l = static_cast<int>(bboxLevels)-1; l >= 1; --l) {
    lX[l].RebuildLocalFromField(Wfield_r,transferFields,backward);
    lX[l-1].SendLocalField(Wfield_r,Wfield_s);
    lX[l-1].RebuildFieldFromLocal(Wfield_s,transferFields,backward);
  }
  lX[0].RebuildLocalFromField(Wfield_r,transferFields,backward);
  l0.SendLocalField(Wfield_r,Wfield_s);
  l0.RebuildFieldFromLocal(Wfield_s,transferFields,backward);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD,&rank);
  unsigned long long localCounts[4] = {0,0,0,l0.GetDuplicateCount()}, globalCounts[4] = {};
  double localMax[4] = {}, globalMax[4] = {};
  const auto& inside = l0.GetPointInsideDomain();
  const auto& duplicates = l0.GetDuplicateDifference();
  for(unsigned j = 0; j < nFields; ++j) localMax[2] = std::max(localMax[2],duplicates[j]);
  for(unsigned d = 0; d < dim; ++d) localMax[3] = std::max(localMax[3],duplicates[nFields+d]);
  for(unsigned i = X[0].begin(); i < X[0].end(); ++i) {
    if(!inside[i-X[0].begin()]) { ++localCounts[0]; continue; }
    const double scale = l0.GetFields()[nFields+dim][i];
    bool valid = std::isfinite(scale) && scale > 0.;
    double error = 0.;
    for(unsigned d = 0; d < dim; ++d) {
      const double reconstructed = l0.GetFields()[nFields+d][i];
      valid = valid && std::isfinite(reconstructed) && std::isfinite(X[d][i]);
      if(std::isfinite(reconstructed)) error = std::max(error,std::abs(reconstructed-X[d][i]));
    }
    localMax[0] = std::max(localMax[0],error);
    if(!valid || error > 1.e-12*scale) {
      if(localCounts[1] < 10) {
        std::cerr << std::scientific << std::setprecision(17) << "INTERPOLATION GEOMETRY ERROR, rank = " << rank << ", level = " << level << ", point = " << i << ", error = " << error;
        for(unsigned d = 0; d < dim; ++d) std::cerr << ", x[" << d << "] = " << X[d][i] << ", reconstructed[" << d << "] = " << l0.GetFields()[nFields+d][i];
        std::cerr << std::endl;
      }
      ++localCounts[1];
    }
    bool fieldFinite = true;
    for(unsigned j = 0; j < nFields; ++j) {
      const double value = l0.GetFields()[j][i];
      fieldFinite = fieldFinite && std::isfinite(value);
      if(std::isfinite(value)) localMax[1] = std::max(localMax[1],std::abs(value));
    }
    if(!fieldFinite) ++localCounts[2];
  }
  MPI_Allreduce(localCounts,globalCounts,4,MPI_UNSIGNED_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
  MPI_Allreduce(localMax,globalMax,4,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
  if(rank == 0 && (interpolationAudit || globalCounts[0] || globalCounts[1] || globalCounts[2])) {
    const auto flags = std::cout.flags();
    const auto precision = std::cout.precision();
    std::cout << std::scientific << std::setprecision(8) << "INTERPOLATION AUDIT: level = " << level << ", max geometry error = " << globalMax[0] << ", missing = " << globalCounts[0] << ", wrong geometry = " << globalCounts[1] << ", nonfinite fields = " << globalCounts[2] << ", max field component = " << globalMax[1] << ", duplicate returns = " << globalCounts[3] << ", max duplicate field difference = " << globalMax[2] << ", max duplicate geometry difference = " << globalMax[3] << std::endl;
    std::cout.flags(flags);
    std::cout.precision(precision);
  }
  if(globalCounts[1]) MPI_Abort(MPI_COMM_WORLD,1);
  if(trace) {
    const unsigned invalid=std::numeric_limits<unsigned>::max();
    trace->source.assign(X[0].end()-X[0].begin(),std::array<unsigned,3>{{invalid,invalid,invalid}});
    for(unsigned i=X[0].begin();i<X[0].end();++i) if(inside[i-X[0].begin()]) {
      for(unsigned j=0;j<3;++j) {
        const double v=l0.GetFields()[geometryFields+j][i];
        if(std::isfinite(v) && v>=0. && v<invalid && std::floor(v)==v)
          trace->source[i-X[0].begin()][j]=static_cast<unsigned>(v);
      }
    }
  }
  l0.GetFields().resize(nFields);
}
