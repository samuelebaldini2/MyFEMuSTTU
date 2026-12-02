#pragma once

#include "TwoPhaseDiagnostics.hpp"

double ComputeL2Error(MultiLevelSolution& solA, MultiLevelSolution& solB, const std::vector<std::string>& fieldNames, const unsigned level) {
  MultiLevelMesh* mlMsh = solA.GetMultilevelMesh();
  Mesh* msh = mlMsh->GetLevel(level);
  Solution* A = solA.GetSolutionLevel(level);
  Solution* B = solB.GetSolutionLevel(level);
  const unsigned dim = msh->GetDimension();
  const unsigned iproc = msh->processor_id();
  const unsigned nFields = fieldNames.size();

  std::vector<unsigned> indexA(nFields);
  std::vector<unsigned> indexB(nFields);

  for(unsigned k = 0; k < nFields; ++k) {
    indexA[k] = solA.GetIndex(fieldNames[k].c_str());
    indexB[k] = solB.GetIndex(fieldNames[k].c_str());
  }

  const unsigned solType = solA.GetSolutionType(fieldNames[0].c_str());

  for(unsigned k = 0; k < nFields; ++k) {
    if(solA.GetSolutionType(fieldNames[k].c_str()) != solType) abort();
    if(solB.GetSolutionType(fieldNames[k].c_str()) != solType) abort();
  }

  double localError2 = 0.0;

  std::vector<std::vector<double>> vx(dim);
  std::vector<double> phi;
  std::vector<double> gradPhi;

  for(unsigned iel = msh->_elementOffset[iproc]; iel < msh->_elementOffset[iproc + 1]; ++iel) {
    const unsigned ielt = msh->GetElementType(iel);
    const unsigned nDofs = msh->GetElementDofNumber(iel, solType);
    const unsigned nDofsX = msh->GetElementDofNumber(iel, 2);

    for(unsigned d = 0; d < dim; ++d) {
      vx[d].resize(nDofsX);

      for(unsigned i = 0; i < nDofsX; ++i) {
        const unsigned xDof = msh->GetSolutionDof(i, iel, 2);
        vx[d][i] = (*msh->_topology->_Sol[d])(xDof);
      }
    }

    std::vector<std::vector<double>> a(nFields, std::vector<double>(nDofs, 0.0));
    std::vector<std::vector<double>> b(nFields, std::vector<double>(nDofs, 0.0));

    for(unsigned k = 0; k < nFields; ++k) {
      for(unsigned i = 0; i < nDofs; ++i) {
        const unsigned dof = msh->GetSolutionDof(i, iel, solType);
        a[k][i] = (*A->_Sol[indexA[k]])(dof);
        b[k][i] = (*B->_Sol[indexB[k]])(dof);
      }
    }

    const unsigned nGauss = msh->_finiteElement[ielt][solType]->GetGaussPointNumber();

    for(unsigned ig = 0; ig < nGauss; ++ig) {
      double weight = 0.0;

      msh->_finiteElement[ielt][solType]->Jacobian(vx, ig, weight, phi, gradPhi);

      double pointError2 = 0.0;

      for(unsigned k = 0; k < nFields; ++k) {
        double diff = 0.0;

        for(unsigned i = 0; i < nDofs; ++i) {
          diff += phi[i] * (a[k][i] - b[k][i]);
        }

        pointError2 += diff * diff;
      }

      localError2 += pointError2 * weight;
    }
  }

  double globalError2 = 0.0;

  MPI_Allreduce(&localError2, &globalError2, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

  return std::sqrt(globalError2);
}

enum class ConvergenceType {
  Temporal,
  Spatial
};

struct ConvergenceSnapshot {
  unsigned resolution;   // nSteps for temporal, levelC for spatial
  double step;           // dt for temporal, h for spatial

  LevelSetDiagnostics diagnostics;
  std::unique_ptr<MultiLevelSolution> solution;
};

void PrintConvergence(std::vector<ConvergenceSnapshot>& snapshots, const std::string& psiName, const std::vector<std::string>& vName, const unsigned referenceLevel, const unsigned iproc, const ConvergenceType type, const SimulationCase simulation) {
  const unsigned nSnapshots = snapshots.size();

  if(nSnapshots < 3) {
    if(iproc == 0) {
      std::cerr << "Need at least three solutions for convergence analysis." << std::endl;
    }
    return;
  }

  std::vector<ConvergenceSnapshot*> ordered(nSnapshots);

  for(unsigned k = 0; k < nSnapshots; ++k) ordered[k] = &snapshots[k];

  std::sort(ordered.begin(), ordered.end(), [](const ConvergenceSnapshot * a, const ConvergenceSnapshot * b) {
    return a->step > b->step;
  });

  const bool hasRisingBubbleMetrics = (simulation == SimulationCase::RB1) || (simulation == SimulationCase::RB2);

  unsigned verticalDirection = 0;

  if(hasRisingBubbleMetrics) {
    if(ordered[0]->diagnostics.barycenter.empty()) throw std::runtime_error("PrintConvergence: empty barycenter");
    verticalDirection = ordered[0]->diagnostics.barycenter.size() - 1u;
  }

  // -------------------------------------------------------
  // Errors
  // -------------------------------------------------------

  std::vector<double> errorPsi(nSnapshots - 1u, 0.);
  std::vector<double> errorVel(nSnapshots - 1u, 0.);

  std::vector<double> errorBarycenter;
  std::vector<double> errorRisingVelocity;
  std::vector<double> errorCircularity;

  if(hasRisingBubbleMetrics) {
    errorBarycenter.resize(nSnapshots - 1u, 0.);
    errorRisingVelocity.resize(nSnapshots - 1u, 0.);
    errorCircularity.resize(nSnapshots - 1u, 0.);
  }

  // -------------------------------------------------------
  // Orders
  // -------------------------------------------------------

  const double nan = std::numeric_limits<double>::quiet_NaN();

  std::vector<double> orderPsi(nSnapshots - 1u, nan);
  std::vector<double> orderVel(nSnapshots - 1u, nan);

  std::vector<double> orderBarycenter;
  std::vector<double> orderRisingVelocity;
  std::vector<double> orderCircularity;

  if(hasRisingBubbleMetrics) {
    orderBarycenter.resize(nSnapshots - 1u, nan);
    orderRisingVelocity.resize(nSnapshots - 1u, nan);
    orderCircularity.resize(nSnapshots - 1u, nan);
  }

  // -------------------------------------------------------
  // Compute differences between consecutive resolutions
  // -------------------------------------------------------

  for(unsigned k = 0; k + 1u < nSnapshots; ++k) {
    errorPsi[k] = ComputeL2Error(*ordered[k]->solution, *ordered[k + 1u]->solution, {psiName}, referenceLevel);

    errorVel[k] = ComputeL2Error(*ordered[k]->solution, *ordered[k + 1u]->solution, vName, referenceLevel);

    if(hasRisingBubbleMetrics) {
      const double barycenterA = ordered[k]->diagnostics.barycenter[verticalDirection];
      const double barycenterB = ordered[k + 1u]->diagnostics.barycenter[verticalDirection];

      const double risingVelocityA = ordered[k]->diagnostics.meanVelocity[verticalDirection];
      const double risingVelocityB = ordered[k + 1u]->diagnostics.meanVelocity[verticalDirection];

      const double circularityA = ordered[k]->diagnostics.circularity;
      const double circularityB = ordered[k + 1u]->diagnostics.circularity;

      errorBarycenter[k] = std::abs(barycenterA - barycenterB);
      errorRisingVelocity[k] = std::abs(risingVelocityA - risingVelocityB);
      errorCircularity[k] = std::abs(circularityA - circularityB);
    }
  }

  // -------------------------------------------------------
  // Orders
  // -------------------------------------------------------

  auto ComputeOrder = [](const double e0, const double e1, const double ratio) {
    if(e0 <= 0. || e1 <= 0. || ratio <= 0. || std::abs(std::log(ratio)) < 1.e-14) return std::numeric_limits<double>::quiet_NaN();
    return std::log(e0 / e1) / std::log(ratio);
  };

  for(unsigned k = 0; k + 2u < nSnapshots; ++k) {
    const double ratio = ordered[k]->step / ordered[k + 1u]->step;

    orderPsi[k] = ComputeOrder(errorPsi[k], errorPsi[k + 1u], ratio);
    orderVel[k] = ComputeOrder(errorVel[k], errorVel[k + 1u], ratio);

    if(hasRisingBubbleMetrics) {
      orderBarycenter[k] = ComputeOrder(errorBarycenter[k], errorBarycenter[k + 1u], ratio);
      orderRisingVelocity[k] = ComputeOrder(errorRisingVelocity[k], errorRisingVelocity[k + 1u], ratio);
      orderCircularity[k] = ComputeOrder(errorCircularity[k], errorCircularity[k + 1u], ratio);
    }
  }

  if(iproc != 0) return;

  // -------------------------------------------------------
  // Print
  // -------------------------------------------------------

  const std::string title = (type == ConvergenceType::Temporal) ? "TEMPORAL SELF-CONVERGENCE" : "SPATIAL SELF-CONVERGENCE";

  const std::string pairName = (type == ConvergenceType::Temporal) ? "NS pair" : "LC pair";

  const std::string stepName = (type == ConvergenceType::Temporal) ? "dt" : "h";

  const unsigned wPair = 14;
  const unsigned wStep = 14;
  const unsigned wError = 18;
  const unsigned wOrder = 10;

  std::cout << '\n';

  std::cout << "========================================================================================";

  if(hasRisingBubbleMetrics) std::cout << "==============================================================";

  std::cout << '\n';

  std::cout << std::setw(60) << title << '\n';

  std::cout << "========================================================================================";

  if(hasRisingBubbleMetrics) std::cout << "==============================================================";

  std::cout << '\n';

  std::cout << std::setw(wPair) << pairName << std::setw(wStep) << stepName << std::setw(wError) << "L2(Psi)" << std::setw(wOrder) << "p(Psi)" << std::setw(wError) << "L2(V)" << std::setw(wOrder) << "p(V)";

  if(hasRisingBubbleMetrics) {
    std::cout << std::setw(wError) << "dBarycenter" << std::setw(wOrder) << "p(B)" << std::setw(wError) << "dRisingVel" << std::setw(wOrder) << "p(RV)" << std::setw(wError) << "dCircularity" << std::setw(wOrder) << "p(C)";
  }

  std::cout << '\n';

  for(unsigned k = 0; k + 1u < nSnapshots; ++k) {
    const std::string pair = std::to_string(ordered[k]->resolution) + "-" + std::to_string(ordered[k + 1u]->resolution);

    std::cout << std::setw(wPair) << pair;

    std::cout << std::setw(wStep) << std::scientific << std::setprecision(5) << ordered[k]->step;

    auto PrintErrorAndOrder = [&](const double error, const double order) {
      std::cout << std::setw(wError) << std::scientific << std::setprecision(8) << error;

      if(std::isfinite(order)) {
        std::cout << std::setw(wOrder) << std::fixed << std::setprecision(4) << order;
      }
      else {
        std::cout << std::setw(wOrder) << "-";
      }
    };

    PrintErrorAndOrder(errorPsi[k], orderPsi[k]);
    PrintErrorAndOrder(errorVel[k], orderVel[k]);

    if(hasRisingBubbleMetrics) {
      PrintErrorAndOrder(errorBarycenter[k], orderBarycenter[k]);
      PrintErrorAndOrder(errorRisingVelocity[k], orderRisingVelocity[k]);
      PrintErrorAndOrder(errorCircularity[k], orderCircularity[k]);
    }

    std::cout << '\n';
  }

  std::cout << "========================================================================================";

  if(hasRisingBubbleMetrics) std::cout << "==============================================================";

  std::cout << '\n';
}
