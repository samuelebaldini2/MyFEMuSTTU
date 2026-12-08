#pragma once

#include "MeanFreePressure.hpp"
#include "utils/TwoPhasePressure.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace unsupported_pressure {

// Use after the ordinary pressure GP. This is an extension stabilization on
// whole coarse cells, not a replacement for any physical cut-cell integral.
// For continuous Q1 pressure, shared DOFs make the local constant kernels agree
// on each connected algebraic component. Geometric droplets sharing coarse
// pressure DOFs do not acquire independent pressure means from this term.
inline void AssembleMeanFreePressure(femus::MultiLevelProblem& problem,
                                    const bool phase1, const double gamma) {
  using namespace femus;
  TransientNonlinearImplicitSystem& system =
      problem.get_system<TransientNonlinearImplicitSystem>("NS");
  const unsigned level = system.GetLevelToAssemble();
  const MultiphaseParams& params = problem.GetMultiphaseParams();
  if(level + params.level0 != params.levelC)
    throw std::runtime_error("Mean-free pressure stabilization must be assembled on the finest flow mesh.");

  MultiLevelSolution& solution = *problem._ml_sol;
  Mesh& mesh = *problem._ml_msh->GetLevel(level);
  Solution& state = *solution.GetSolutionLevel(level);
  LinearEquationSolver& linear = *system._LinSolver[level];
  const unsigned dim = mesh.GetDimension();
  const unsigned rank = mesh.processor_id();
  const char* name = phase1 ? "P1" : "P2";
  const unsigned pressureIndex = solution.GetIndex(name);
  const unsigned pressureType = solution.GetSolutionType(pressureIndex);
  const unsigned pressurePde = system.GetSolPdeIndex(name);
  const unsigned colorIndex = solution.GetIndex("C");
  const unsigned geometryType = 2;

  if(pressureType != 0)
    throw std::runtime_error("Mean-free pressure stabilization requires continuous Q1/P1 pressure; it does not stabilize DG0.");
  if(dim != 2 && dim != 3)
    throw std::runtime_error("Mean-free pressure stabilization requires dimension 2 or 3.");
  if(params.axisymmetric && dim != 2)
    throw std::runtime_error("Axisymmetric mean-free pressure stabilization requires dimension 2.");

  const double mu = phase1 ? params.properties.mu1 : params.properties.mu2;
  const double rho = phase1 ? params.properties.rho1 : params.properties.rho2;
  const double dt = system.GetIntervalTime();
  // Validate the common parameters on every rank before connectivity work.
  (void)MeanFreePressureCoefficient(gamma, mu, rho, 1., dt);

  // Match the actual coarse GP graph and its native refinement level. A pure
  // fine integration child cannot serve as a root for a coarse pressure DOF.
  auto anchored = ComputePressureGPAnchoredElements(
      solution, "C", phase1, level, params.levelC);

  unsigned long long localCells = 0;
  int localFailure = 0;
  std::string failure;
  try {
    for(unsigned element = mesh._elementOffset[rank];
        element < mesh._elementOffset[rank + 1]; ++element) {
      const double color = (*state._Sol[colorIndex])(element);
      if(mesh.el->GetElementLevel(element) != params.levelC ||
         std::fabs(color - 0.5) >= 0.1 || (*anchored)(element) > 0.5)
        continue;

      const unsigned geometry = mesh.GetElementType(element);
      const unsigned np = mesh.GetElementDofNumber(element, pressureType);
      const unsigned nx = mesh.GetElementDofNumber(element, geometryType);
      const elem_type* femX = mesh._finiteElement[geometry][geometryType];
      const elem_type* femP = mesh._finiteElement[geometry][pressureType];
      std::vector<std::vector<double>> coordinates(dim, std::vector<double>(nx));
      for(unsigned i = 0; i < nx; ++i) {
        const unsigned dof = mesh.GetSolutionDof(i, element, geometryType);
        for(unsigned d = 0; d < dim; ++d)
          coordinates[d][i] = (*mesh._topology->_Sol[d])(dof);
      }

      // Same length convention as pressure GP, without axisymmetric weighting.
      const unsigned vertices = mesh.GetElementDofNumber(element, 0);
      if(vertices < 2 || vertices > nx)
        throw std::runtime_error("Invalid pressure-cell vertex layout.");
      double h = 0.;
      unsigned pairs = 0;
      for(unsigned i = 0; i < vertices; ++i) {
        for(unsigned j = i + 1; j < vertices; ++j) {
          double distanceSquared = 0.;
          for(unsigned d = 0; d < dim; ++d) {
            const double difference = coordinates[d][i] - coordinates[d][j];
            distanceSquared += difference * difference;
          }
          h += std::sqrt(distanceSquared);
          ++pairs;
        }
      }
      h /= pairs;
      const double coefficient = MeanFreePressureCoefficient(gamma, mu, rho, h, dt);

      // Full-cell, positive quadrature is deliberate: cut moment-fit weights
      // need not be positive and must not define this covariance matrix.
      const unsigned nq = femX->GetGaussPointNumber();
      const auto rule = femX->GetGaussRule();
      std::vector<const double*> quadratureCoordinates(dim);
      for(unsigned d = 0; d < dim; ++d)
        quadratureCoordinates[d] = rule.GetGaussCoordinatePointer(d);
      std::vector<double> weights(nq), phiX, gradPhiX, xi(dim);
      std::vector<std::vector<double>> shape(nq);
      for(unsigned q = 0; q < nq; ++q) {
        double weight = 0.;
        femX->Jacobian(coordinates, q, weight, phiX, gradPhiX);
        if(!std::isfinite(weight) || weight <= 0.)
          throw std::runtime_error("Nonpositive full-cell pressure quadrature weight.");
        for(unsigned d = 0; d < dim; ++d) xi[d] = quadratureCoordinates[d][q];
        femP->GetPhi(shape[q], xi);
        if(shape[q].size() != np)
          throw std::runtime_error("Pressure quadrature basis size mismatch.");
        double measure = 1.;
        if(params.axisymmetric) {
          double radius = -params.axisCoordinate;
          for(unsigned i = 0; i < nx; ++i) radius += coordinates[0][i] * phiX[i];
          if(!std::isfinite(radius) || radius < -1.e-12)
            throw std::runtime_error("Negative axisymmetric pressure-cell radius.");
          measure = std::max(0., radius);
        }
        weights[q] = weight * measure;
      }

      const std::vector<double> matrix = BuildMeanFreePressureMatrix(weights, shape, coefficient);
      std::vector<unsigned> systemDofs(np);
      std::vector<double> pressure(np), residual(np, 0.);
      for(unsigned i = 0; i < np; ++i) {
        const unsigned dof = mesh.GetSolutionDof(i, element, pressureType);
        pressure[i] = (*state._Sol[pressureIndex])(dof);
        if(!std::isfinite(pressure[i]))
          throw std::runtime_error("Nonfinite pressure in mean-free stabilization.");
        systemDofs[i] = linear.GetSystemDof(pressureIndex, pressurePde, i, element);
      }
      // R*1 = 0. Subtracting a reference value makes the residual exactly zero
      // for constant pressures, including a large physical Laplace jump.
      for(unsigned i = 0; i < np; ++i)
        for(unsigned j = 0; j < np; ++j)
          residual[i] -= matrix[i * np + j] * (pressure[j] - pressure.back());

      linear._KK->add_matrix_blocked(matrix, systemDofs, systemDofs);
      linear._RES->add_vector_blocked(residual, systemDofs);
      ++localCells;
    }
  }
  catch(const std::exception& error) {
    localFailure = 1;
    failure = error.what();
  }
  int globalFailure = 0;
  MPI_Allreduce(&localFailure, &globalFailure, 1, MPI_INT, MPI_MAX, PETSC_COMM_WORLD);
  if(globalFailure) {
    if(localFailure)
      std::cerr << "Mean-free pressure stabilization, rank " << rank << ": " << failure << std::endl;
    throw std::runtime_error("Mean-free pressure assembly failed; see the failing rank's message.");
  }
  unsigned long long globalCells = 0;
  MPI_Allreduce(&localCells, &globalCells, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, PETSC_COMM_WORLD);
  if(rank == 0)
    std::cout << "Mean-free pressure stabilization: " << name
              << ", coarse level = " << params.levelC
              << ", unsupported cut cells = " << globalCells
              << ", gamma = " << gamma << std::endl;
}

} // namespace unsupported_pressure
