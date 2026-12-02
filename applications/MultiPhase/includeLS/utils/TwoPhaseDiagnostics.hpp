#pragma once

#include "TwoPhaseSimulationConfig.hpp"
#include "TwoPhaseReconstruction.hpp"

struct LevelSetDiagnostics {
  // ============================================================
  // Common metrics
  // ============================================================

  double innerArea = 0.;
  double outerArea = 0.;
  double totalArea = 0.;
  double interfaceLength = 0.;

  // ============================================================
  // Rising bubble
  // ============================================================

  bool hasRisingBubbleMetrics = false;
  std::vector<double> barycenter;
  std::vector<double> meanVelocity;
  double circularity = 0.;

  // ============================================================
  // Rayleigh-Taylor
  // ============================================================

  bool hasRayleighTaylorMetrics = false;
  double pb = 0.;
  double ps = 0.;
  double psad = 0.;

  // ============================================================
  // Phase inversion
  // ============================================================

  bool hasPhaseInversionMetrics = false;

  double fluid1UpperVolume = 0.;
  double fluid1UpperRatio = 0.;
  double fluid1VolumeRatio = 0.;

  double potentialEnergy1 = 0.;
  double potentialEnergy2 = 0.;

  double kineticEnergy1 = 0.;
  double kineticEnergy2 = 0.;

  double enstrophy1 = 0.;
  double enstrophy2 = 0.;

  double mechanicalEnergy = 0.;

  double potentialEnergy1Star = 0.;
  double potentialEnergy2Star = 0.;

  double kineticEnergy1Star = 0.;
  double kineticEnergy2Star = 0.;

  double interfaceAreaStar = 0.;
};

LevelSetDiagnostics ComputeLevelSetDiagnostics(MultiLevelSolution& mlSol, const std::string& psiName, const std::vector<std::string>& velocityName, const std::vector<std::string>& pressureName, const unsigned velocityLevel, const SimulationCase simulation, const SimulationConfig& cfg, const bool symmetric, const bool axisymmetric, const double axisCoordinate, const std::vector<double>& symmetryCoordinates) {
  MultiLevelMesh& mlMsh = *mlSol.GetMultilevelMesh();
  const unsigned level = mlMsh.GetNumberOfLevels() - 1u;
  Mesh* msh = mlMsh.GetLevel(level);
  Solution* sol = mlSol.GetSolutionLevel(level);
  const unsigned dim = msh->GetDimension();
  const unsigned iproc = msh->processor_id();
  const unsigned psiIndex = mlSol.GetIndex(psiName.c_str());
  const unsigned psiType = mlSol.GetSolutionType(psiIndex);
  const unsigned xType = 2;
  const double pi = std::acos(-1.0);

  if(dim != 2 && dim != 3) {
    throw std::runtime_error("ComputeLevelSetDiagnostics: requires dim = 2 or 3");
  }

  if(symmetric && axisymmetric) {
    throw std::runtime_error("ComputeLevelSetDiagnostics: symmetric and axisymmetric cannot both be true");
  }

  if(axisymmetric && dim != 2) {
    throw std::runtime_error("ComputeLevelSetDiagnostics: axisymmetric diagnostics require dim = 2");
  }

  const double symmetryFactor = symmetric ? ((dim == 2) ? 2.0 : 4.0) : 1.0;
  const bool computeRisingBubbleMetrics = simulation == SimulationCase::RB1 || simulation == SimulationCase::RB2;
  const bool computeRayleighTaylorMetrics = simulation == SimulationCase::RT;
  const bool computePhaseInversionMetrics = simulation == SimulationCase::PI;

  if(computePhaseInversionMetrics && dim != 3) {
    throw std::runtime_error("ComputeLevelSetDiagnostics: PI requires dim = 3");
  }

  if(computePhaseInversionMetrics && (symmetric || axisymmetric)) {
    throw std::runtime_error("ComputeLevelSetDiagnostics: PI diagnostics do not support symmetry reduction");
  }

  std::vector<unsigned> velocityIndex;
  unsigned velocityType = 0;
  std::vector<unsigned> pressureIndex;
  unsigned pressureType = 0;

  if(velocityName.size() != dim) {
    throw std::runtime_error("ComputeLevelSetDiagnostics: velocityName must contain dim components");
  }

  velocityIndex.resize(dim);

  for(unsigned d = 0; d < dim; ++d) {
    velocityIndex[d] = mlSol.GetIndex(velocityName[d].c_str());
  }

  velocityType = mlSol.GetSolutionType(velocityIndex[0]);

  for(unsigned d = 1; d < dim; ++d) {
    if(mlSol.GetSolutionType(velocityIndex[d]) != velocityType) {
      throw std::runtime_error("ComputeLevelSetDiagnostics: velocity components must have the same solution type");
    }
  }

  if(pressureName.size() != 2) {
    throw std::runtime_error("ComputeLevelSetDiagnostics: pressureName must contain P1 and P2");
  }

  pressureIndex.resize(2);

  for(unsigned p = 0; p < 2; ++p) {
    pressureIndex[p] = mlSol.GetIndex(pressureName[p].c_str());
  }

  pressureType = mlSol.GetSolutionType(pressureIndex[0]);

  if(mlSol.GetSolutionType(pressureIndex[1]) != pressureType) {
    throw std::runtime_error("ComputeLevelSetDiagnostics: pressure fields must have the same solution type");
  }

  if(velocityLevel > level) {
    throw std::runtime_error("ComputeLevelSetDiagnostics: velocityLevel cannot be finer than diagnostics level");
  }

  for(unsigned l = velocityLevel; l < level; ++l) {
    Solution* sol_l = mlSol.GetSolutionLevel(l);
    Solution* sol_lp1 = mlSol.GetSolutionLevel(l + 1u);
    Mesh* msh_lp1 = mlMsh.GetLevel(l + 1u);
    SparseMatrix* Pv = msh_lp1->GetCoarseToFineProjection(velocityType);
    SparseMatrix* Pp = msh_lp1->GetCoarseToFineProjection(pressureType);

    for(unsigned d = 0; d < dim; ++d) {
      sol_lp1->_Sol[velocityIndex[d]]->matrix_mult(*(sol_l->_Sol[velocityIndex[d]]), *Pv);
    }

    for(unsigned p = 0; p < 2; ++p) {
      sol_lp1->_Sol[pressureIndex[p]]->matrix_mult(*(sol_l->_Sol[pressureIndex[p]]), *Pp);
    }
  }

  const unsigned verticalDir = (dim == 2) ? 1u : 2u;

  double phaseInversionH = 0.;
  double phaseInversionTopMin = 0.;
  double phaseInversionInitialVolume = 0.;
  double phaseInversionInitialInterfaceArea = 0.;
  double rho1 = 0.;
  double rho2 = 0.;
  double gravity = 0.;
  double potentialEnergy1Final = 0.;
  double potentialEnergy2Final = 0.;
  double kineticEnergy1Scale = 0.;
  double kineticEnergy2Scale = 0.;

  if(computePhaseInversionMetrics) {
    phaseInversionH = cfg.x_max[0] - cfg.x_min[0];

    for(unsigned d = 1; d < 3; ++d) {
      const double Hd = cfg.x_max[d] - cfg.x_min[d];

      if(std::abs(Hd - phaseInversionH) > 1.e-12 * phaseInversionH) {
        throw std::runtime_error("ComputeLevelSetDiagnostics: PI requires a cubic domain");
      }
    }

    rho1 = cfg.properties.rho1;
    rho2 = cfg.properties.rho2;
    gravity = std::abs(cfg.properties.gravity);

    if(rho1 <= 0. || rho2 <= 0. || gravity <= 0.) {
      throw std::runtime_error("ComputeLevelSetDiagnostics: invalid PI physical properties");
    }

    if(rho2 <= rho1) {
      throw std::runtime_error("ComputeLevelSetDiagnostics: PI requires rho2 > rho1");
    }

    phaseInversionTopMin = cfg.x_max[verticalDir] - phaseInversionH / 8.;
    phaseInversionInitialVolume = phaseInversionH * phaseInversionH * phaseInversionH / 8.;
    phaseInversionInitialInterfaceArea = 3. * phaseInversionH * phaseInversionH / 4.;
    const double H4 = phaseInversionH * phaseInversionH * phaseInversionH * phaseInversionH;
    potentialEnergy1Final = 15. * rho1 * gravity * H4 / 128.;
    potentialEnergy2Final = 49. * rho2 * gravity * H4 / 128.;
    const double Ug = (rho2 - rho1) / rho1 * std::sqrt(phaseInversionH * gravity / 2.);
    const double H3 = phaseInversionH * phaseInversionH * phaseInversionH;
    kineticEnergy1Scale = rho1 * Ug * Ug * H3 / 16.;
    kineticEnergy2Scale = rho2 * Ug * Ug * H3 / 16.;
  }

  double innerAreaLocal = 0.;
  double outerAreaLocal = 0.;
  double totalAreaLocal = 0.;
  double interfaceLengthLocal = 0.;
  std::vector<double> barycenterIntegralLocal(dim, 0.);
  std::vector<double> velocityIntegralLocal(dim, 0.);
  double fluid1UpperVolumeLocal = 0.;
  double potentialEnergy1Local = 0.;
  double potentialEnergy2Local = 0.;
  double kineticEnergy1Local = 0.;
  double kineticEnergy2Local = 0.;
  double enstrophy1Local = 0.;
  double enstrophy2Local = 0.;

  std::vector<std::vector<double>> coordX(dim);
  std::vector<double> psi;
  std::vector<std::vector<double>> velocity(dim);
  std::vector<double> phiPsi;
  std::vector<double> phiPsi_x;
  std::vector<double> phiX;
  std::vector<double> phiX_x;
  std::vector<double> phiVelocity;
  std::vector<double> phiVelocity_x;
  std::vector<std::vector<double>> Jacob;
  std::vector<std::vector<double>> JacI;

  auto GetPhysicalMeasureFactor = [&](const std::vector<double>& x) -> double {
    if(axisymmetric) {
      const double r = x[0] - axisCoordinate;

      if(r < -1.e-12) {
        throw std::runtime_error("ComputeLevelSetDiagnostics: negative axisymmetric radius");
      }

      const double radius = (r > 0.) ? r : 0.;
      return 2. * pi * radius;
    }

    if(symmetric) {
      return symmetryFactor;
    }

    return 1.0;
  };

  for(unsigned iel = msh->_elementOffset[iproc]; iel < msh->_elementOffset[iproc + 1]; ++iel) {
    const unsigned ielGeom = msh->GetElementType(iel);
    const unsigned nDofsPsi = msh->GetElementDofNumber(iel, psiType);
    const unsigned nDofsX = msh->GetElementDofNumber(iel, xType);
    const unsigned nDofsVelocity = msh->GetElementDofNumber(iel, velocityType);

    psi.resize(nDofsPsi);

    for(unsigned d = 0; d < dim; ++d) {
      coordX[d].resize(nDofsX);
      velocity[d].resize(nDofsVelocity);
    }

    for(unsigned i = 0; i < nDofsPsi; ++i) {
      const unsigned dof = msh->GetSolutionDof(i, iel, psiType);
      psi[i] = (*sol->_Sol[psiIndex])(dof);
    }

    for(unsigned i = 0; i < nDofsVelocity; ++i) {
      const unsigned dof = msh->GetSolutionDof(i, iel, velocityType);

      for(unsigned d = 0; d < dim; ++d) {
        velocity[d][i] = (*sol->_Sol[velocityIndex[d]])(dof);
      }
    }

    for(unsigned i = 0; i < nDofsX; ++i) {
      const unsigned dof = msh->GetSolutionDof(i, iel, xType);

      for(unsigned d = 0; d < dim; ++d) {
        coordX[d][i] = (*msh->_topology->_Sol[d])(dof);
      }
    }

    const elem_type* femPsi = fem.GetFiniteElement(ielGeom, psiType);
    const elem_type* femX = fem.GetFiniteElement(ielGeom, xType);
    const elem_type* femVelocity = fem.GetFiniteElement(ielGeom, velocityType);
    const unsigned nGauss = femPsi->GetGaussPointNumber();

    if(nGauss != cfw[ielGeom]->GetGaussQuadraturePointNumber()) {
      throw std::runtime_error("ComputeLevelSetDiagnostics: incompatible quadrature");
    }

    if(femVelocity->GetGaussPointNumber() != nGauss) {
      throw std::runtime_error("ComputeLevelSetDiagnostics: incompatible velocity quadrature");
    }

    std::vector<double> psiG(nGauss, 0.);
    double psiMin = std::numeric_limits<double>::max();
    double psiMax = -std::numeric_limits<double>::max();

    for(unsigned i = 0; i < nDofsPsi; ++i) {
      psiMin = std::min(psiMin, psi[i]);
      psiMax = std::max(psiMax, psi[i]);
    }

    for(unsigned ig = 0; ig < nGauss; ++ig) {
      double* phi = femPsi->GetPhi(ig);

      for(unsigned i = 0; i < nDofsPsi; ++i) {
        psiG[ig] += psi[i] * phi[i];
      }

      psiMin = std::min(psiMin, psiG[ig]);
      psiMax = std::max(psiMax, psiG[ig]);
    }

    const bool cut = psiMin <= 0. && psiMax >= 0. && psiMax - psiMin > 1.e-14;

    auto EvaluateVelocity = [&](const unsigned ig, std::vector<double>& u, double & omega2) {
      double weightVelocity = 0.;
      femVelocity->Jacobian(coordX, ig, weightVelocity, phiVelocity, phiVelocity_x);
      u.assign(dim, 0.);
      std::vector<std::vector<double>> gradU(dim, std::vector<double>(dim, 0.));

      for(unsigned i = 0; i < nDofsVelocity; ++i) {
        for(unsigned d = 0; d < dim; ++d) {
          u[d] += velocity[d][i] * phiVelocity[i];

          for(unsigned j = 0; j < dim; ++j) {
            gradU[d][j] += velocity[d][i] * phiVelocity_x[i * dim + j];
          }
        }
      }

      omega2 = 0.;

      if(dim == 2) {
        const double omega = gradU[1][0] - gradU[0][1];
        omega2 = omega * omega;
      }
      else {
        const double omegaX = gradU[2][1] - gradU[1][2];
        const double omegaY = gradU[0][2] - gradU[2][0];
        const double omegaZ = gradU[1][0] - gradU[0][1];
        omega2 = omegaX * omegaX + omegaY * omegaY + omegaZ * omegaZ;
      }
    };

    if(!cut) {
      for(unsigned ig = 0; ig < nGauss; ++ig) {
        double weight = 0.;
        double weightX = 0.;
        femPsi->Jacobian(coordX, ig, weight, phiPsi, phiPsi_x);
        femX->Jacobian(coordX, ig, weightX, phiX, phiX_x);
        std::vector<double> x(dim, 0.);

        for(unsigned i = 0; i < nDofsX; ++i) {
          for(unsigned d = 0; d < dim; ++d) {
            x[d] += coordX[d][i] * phiX[i];
          }
        }

        const double measureFactor = GetPhysicalMeasureFactor(x);
        const double physicalWeight = weight * measureFactor;
        const bool inside = psiMax > 0.;

        totalAreaLocal += physicalWeight;

        if(inside) {
          innerAreaLocal += physicalWeight;
        }
        else {
          outerAreaLocal += physicalWeight;
        }

        if(computeRisingBubbleMetrics && inside) {
          std::vector<double> u;
          double omega2 = 0.;
          EvaluateVelocity(ig, u, omega2);

          for(unsigned d = 0; d < dim; ++d) {
            barycenterIntegralLocal[d] += x[d] * physicalWeight;
            velocityIntegralLocal[d] += u[d] * physicalWeight;
          }
        }

        if(computePhaseInversionMetrics) {
          std::vector<double> u;
          double omega2 = 0.;
          EvaluateVelocity(ig, u, omega2);
          double u2 = 0.;

          for(unsigned d = 0; d < dim; ++d) {
            u2 += u[d] * u[d];
          }

          const double height = x[verticalDir] - cfg.x_min[verticalDir];

          if(inside) {
            potentialEnergy1Local += rho1 * gravity * height * physicalWeight;
            kineticEnergy1Local += 0.5 * rho1 * u2 * physicalWeight;
            enstrophy1Local += 0.5 * omega2 * physicalWeight;

            if(x[verticalDir] >= phaseInversionTopMin) {
              fluid1UpperVolumeLocal += physicalWeight;
            }
          }
          else {
            potentialEnergy2Local += rho2 * gravity * height * physicalWeight;
            kineticEnergy2Local += 0.5 * rho2 * u2 * physicalWeight;
            enstrophy2Local += 0.5 * omega2 * physicalWeight;
          }
        }
      }

      continue;
    }

    std::vector<const double*> xg(dim);

    for(unsigned d = 0; d < dim; ++d) {
      xg[d] = femPsi->GetGaussRule().GetGaussCoordinatePointer(d);
    }

    std::vector<double> a;
    BestFitLinearInterpolation(xg, psiG, a);
    double interfaceConstant = a[dim];
    a.resize(dim);

    std::vector<TypeIO> weightInner(cfw[ielGeom]->GetGaussQuadraturePointNumber(), 0.);
    std::vector<TypeIO> weightOuter(cfw[ielGeom]->GetGaussQuadraturePointNumber(), 0.);
    std::vector<TypeIO> weightInterface(cfw[ielGeom]->GetGaussQuadraturePointNumber(), 0.);

    cfw[ielGeom]->GetWeightWithMap(0, a, interfaceConstant, weightInner);

    for(unsigned i = 0; i < weightInner.size(); ++i) {
      weightOuter[i] = 1. - weightInner[i];
    }

    cfw[ielGeom]->GetWeightWithMap(-1, a, interfaceConstant, weightInterface);

    for(unsigned ig = 0; ig < nGauss; ++ig) {
      double weight = 0.;
      double weightX = 0.;
      femPsi->Jacobian(coordX, ig, weight, phiPsi, phiPsi_x);
      femX->Jacobian(coordX, ig, weightX, phiX, phiX_x);
      std::vector<double> x(dim, 0.);

      for(unsigned i = 0; i < nDofsX; ++i) {
        for(unsigned d = 0; d < dim; ++d) {
          x[d] += coordX[d][i] * phiX[i];
        }
      }

      const double measureFactor = GetPhysicalMeasureFactor(x);
      const double physicalWeight = weight * measureFactor;
      const double innerPhysicalWeight = weight * static_cast<double>(weightInner[ig]) * measureFactor;
      const double outerPhysicalWeight = weight * static_cast<double>(weightOuter[ig]) * measureFactor;

      totalAreaLocal += physicalWeight;
      innerAreaLocal += innerPhysicalWeight;
      outerAreaLocal += outerPhysicalWeight;

      if(computeRisingBubbleMetrics) {
        std::vector<double> u;
        double omega2 = 0.;
        EvaluateVelocity(ig, u, omega2);

        for(unsigned d = 0; d < dim; ++d) {
          barycenterIntegralLocal[d] += x[d] * innerPhysicalWeight;
          velocityIntegralLocal[d] += u[d] * innerPhysicalWeight;
        }
      }

      if(computePhaseInversionMetrics) {
        std::vector<double> u;
        double omega2 = 0.;
        EvaluateVelocity(ig, u, omega2);
        double u2 = 0.;

        for(unsigned d = 0; d < dim; ++d) {
          u2 += u[d] * u[d];
        }

        const double height = x[verticalDir] - cfg.x_min[verticalDir];

        potentialEnergy1Local += rho1 * gravity * height * innerPhysicalWeight;
        potentialEnergy2Local += rho2 * gravity * height * outerPhysicalWeight;
        kineticEnergy1Local += 0.5 * rho1 * u2 * innerPhysicalWeight;
        kineticEnergy2Local += 0.5 * rho2 * u2 * outerPhysicalWeight;
        enstrophy1Local += 0.5 * omega2 * innerPhysicalWeight;
        enstrophy2Local += 0.5 * omega2 * outerPhysicalWeight;

        if(x[verticalDir] >= phaseInversionTopMin) {
          fluid1UpperVolumeLocal += innerPhysicalWeight;
        }
      }

      femPsi->GetJacobianMatrix(coordX, ig, weight, Jacob, JacI);
      std::vector<double> Nref(dim, 0.);
      double dsN2 = 0.;

      for(unsigned k = 0; k < dim; ++k) {
        for(unsigned j = 0; j < dim; ++j) {
          Nref[k] += JacI[j][k] * a[j];
        }

        dsN2 += Nref[k] * Nref[k];
      }

      const double dsN = std::sqrt(dsN2);
      const double dGamma = weight * static_cast<double>(weightInterface[ig]) * dsN * measureFactor;
      interfaceLengthLocal += dGamma;
    }
  }

  const unsigned basePhaseInversion = 4u + 2u * dim;
  const unsigned nGlobalQuantities = basePhaseInversion + 7u;
  std::vector<double> localSum(nGlobalQuantities, 0.);
  std::vector<double> globalSum(nGlobalQuantities, 0.);

  localSum[0] = innerAreaLocal;
  localSum[1] = outerAreaLocal;
  localSum[2] = totalAreaLocal;
  localSum[3] = interfaceLengthLocal;

  for(unsigned d = 0; d < dim; ++d) {
    localSum[4u + d] = barycenterIntegralLocal[d];
    localSum[4u + dim + d] = velocityIntegralLocal[d];
  }

  localSum[basePhaseInversion + 0u] = fluid1UpperVolumeLocal;
  localSum[basePhaseInversion + 1u] = potentialEnergy1Local;
  localSum[basePhaseInversion + 2u] = potentialEnergy2Local;
  localSum[basePhaseInversion + 3u] = kineticEnergy1Local;
  localSum[basePhaseInversion + 4u] = kineticEnergy2Local;
  localSum[basePhaseInversion + 5u] = enstrophy1Local;
  localSum[basePhaseInversion + 6u] = enstrophy2Local;

  MPI_Allreduce(localSum.data(), globalSum.data(), static_cast<int>(nGlobalQuantities), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

  LevelSetDiagnostics result;

  result.innerArea = globalSum[0];
  result.outerArea = globalSum[1];
  result.totalArea = globalSum[2];
  result.interfaceLength = globalSum[3];

  result.hasRisingBubbleMetrics = computeRisingBubbleMetrics;

  if(computeRisingBubbleMetrics) {
    result.barycenter.assign(dim, 0.);
    result.meanVelocity.assign(dim, 0.);

    if(result.innerArea > 1.e-14) {
      for(unsigned d = 0; d < dim; ++d) {
        result.barycenter[d] = globalSum[4u + d] / result.innerArea;
        result.meanVelocity[d] = globalSum[4u + dim + d] / result.innerArea;
      }

      if(symmetric) {
        for(unsigned d = 0; d < dim - 1u; ++d) {
          result.barycenter[d] = symmetryCoordinates[d];
          result.meanVelocity[d] = 0.;
        }
      }

      if(axisymmetric) {
        result.barycenter[0] = axisCoordinate;
        result.meanVelocity[0] = 0.;
      }

      if(result.interfaceLength > 1.e-14) {
        if(axisymmetric || dim == 3) {
          result.circularity = std::cbrt(36. * pi * result.innerArea * result.innerArea) / result.interfaceLength;
        }
        else {
          result.circularity = 2. * std::sqrt(pi * result.innerArea) / result.interfaceLength;
        }
      }
    }
  }

  result.hasRayleighTaylorMetrics = computeRayleighTaylorMetrics;

  if(computeRayleighTaylorMetrics) {
    if(dim == 2) {
      result.ps = FindLevelSetZeroOnNodalLine(msh, sol, psiIndex, psiType, {0.0});
      result.pb = FindLevelSetZeroOnNodalLine(msh, sol, psiIndex, psiType, {0.5});
    }
    else {
      result.ps = FindLevelSetZeroOnNodalLine(msh, sol, psiIndex, psiType, {0.0, 0.0});
      result.pb = FindLevelSetZeroOnNodalLine(msh, sol, psiIndex, psiType, {0.5, 0.5});
      const double saddle1 = FindLevelSetZeroOnNodalLine(msh, sol, psiIndex, psiType, {0.5, 0.0});
      const double saddle2 = FindLevelSetZeroOnNodalLine(msh, sol, psiIndex, psiType, {0.0, 0.5});
      result.psad = 0.5 * (saddle1 + saddle2);
    }
  }

  result.hasPhaseInversionMetrics = computePhaseInversionMetrics;

  if(computePhaseInversionMetrics) {
    result.fluid1UpperVolume = globalSum[basePhaseInversion + 0u];
    result.potentialEnergy1 = globalSum[basePhaseInversion + 1u];
    result.potentialEnergy2 = globalSum[basePhaseInversion + 2u];
    result.kineticEnergy1 = globalSum[basePhaseInversion + 3u];
    result.kineticEnergy2 = globalSum[basePhaseInversion + 4u];
    result.enstrophy1 = globalSum[basePhaseInversion + 5u];
    result.enstrophy2 = globalSum[basePhaseInversion + 6u];

    if(phaseInversionInitialVolume > 1.e-14) {
      result.fluid1UpperRatio = result.fluid1UpperVolume / phaseInversionInitialVolume;
      result.fluid1VolumeRatio = result.innerArea / phaseInversionInitialVolume;
    }

    result.mechanicalEnergy = result.potentialEnergy1 + result.potentialEnergy2 + result.kineticEnergy1 + result.kineticEnergy2;

    if(potentialEnergy1Final > 1.e-14) {
      result.potentialEnergy1Star = result.potentialEnergy1 / potentialEnergy1Final;
    }

    if(potentialEnergy2Final > 1.e-14) {
      result.potentialEnergy2Star = result.potentialEnergy2 / potentialEnergy2Final;
    }

    if(kineticEnergy1Scale > 1.e-14) {
      result.kineticEnergy1Star = result.kineticEnergy1 / kineticEnergy1Scale;
    }

    if(kineticEnergy2Scale > 1.e-14) {
      result.kineticEnergy2Star = result.kineticEnergy2 / kineticEnergy2Scale;
    }

    if(phaseInversionInitialInterfaceArea > 1.e-14) {
      result.interfaceAreaStar = result.interfaceLength / phaseInversionInitialInterfaceArea;
    }
  }

  return result;
}
void PrintLevelSetDiagnostics(const LevelSetDiagnostics& diagnostics, const unsigned iproc, const double time, const std::string& fileName = "") {
  if(iproc != 0) {
    return;
  }

  // ============================================================
  // Terminal output
  // ============================================================

  if(fileName.empty()) {
    std::cout << std::setprecision(16);

    std::cout << "Time                = " << time << std::endl;
    std::cout << "Inner area          = " << diagnostics.innerArea << std::endl;
    std::cout << "Outer area          = " << diagnostics.outerArea << std::endl;
    std::cout << "Total area          = " << diagnostics.totalArea << std::endl;
    std::cout << "Interface length    = " << diagnostics.interfaceLength << std::endl;

    // ==========================================================
    // Rising bubble
    // ==========================================================

    if(diagnostics.hasRisingBubbleMetrics) {
      for(unsigned d = 0; d < diagnostics.barycenter.size(); ++d) {
        std::cout << "Barycenter[" << d << "]      = " << diagnostics.barycenter[d] << std::endl;
      }

      for(unsigned d = 0; d < diagnostics.meanVelocity.size(); ++d) {
        std::cout << "Mean velocity[" << d << "]   = " << diagnostics.meanVelocity[d] << std::endl;
      }

      std::cout << "Circularity         = " << diagnostics.circularity << std::endl;
    }

    // ==========================================================
    // Rayleigh-Taylor
    // ==========================================================

    if(diagnostics.hasRayleighTaylorMetrics) {
      std::cout << "Bubble position     = " << diagnostics.pb << std::endl;
      std::cout << "Spike position      = " << diagnostics.ps << std::endl;
      std::cout << "Saddle position     = " << diagnostics.psad << std::endl;
    }

    // ==========================================================
    // Phase inversion
    // ==========================================================

    if(diagnostics.hasPhaseInversionMetrics) {
      std::cout << "Fluid 1 upper volume = " << diagnostics.fluid1UpperVolume << std::endl;
      std::cout << "Fluid 1 upper ratio  = " << diagnostics.fluid1UpperRatio << std::endl;
      std::cout << "Fluid 1 volume ratio = " << diagnostics.fluid1VolumeRatio << std::endl;

      std::cout << "Potential energy 1   = " << diagnostics.potentialEnergy1 << std::endl;
      std::cout << "Potential energy 2   = " << diagnostics.potentialEnergy2 << std::endl;

      std::cout << "Kinetic energy 1     = " << diagnostics.kineticEnergy1 << std::endl;
      std::cout << "Kinetic energy 2     = " << diagnostics.kineticEnergy2 << std::endl;

      std::cout << "Enstrophy 1          = " << diagnostics.enstrophy1 << std::endl;
      std::cout << "Enstrophy 2          = " << diagnostics.enstrophy2 << std::endl;

      std::cout << "Mechanical energy    = " << diagnostics.mechanicalEnergy << std::endl;

      std::cout << "Potential energy 1*  = " << diagnostics.potentialEnergy1Star << std::endl;
      std::cout << "Potential energy 2*  = " << diagnostics.potentialEnergy2Star << std::endl;

      std::cout << "Kinetic energy 1*    = " << diagnostics.kineticEnergy1Star << std::endl;
      std::cout << "Kinetic energy 2*    = " << diagnostics.kineticEnergy2Star << std::endl;

      std::cout << "Interface area*      = " << diagnostics.interfaceAreaStar << std::endl;
    }

    return;
  }

  // ============================================================
  // File output
  // ============================================================

  std::ofstream out(fileName, std::ios::app);

  if(!out) {
    throw std::runtime_error("PrintLevelSetDiagnostics: cannot open file " + fileName);
  }

  const unsigned w = 24;

  out << std::scientific;
  out << std::setprecision(16);

  // ============================================================
  // Common quantities
  // ============================================================

  out << std::setw(w) << time;
  out << std::setw(w) << diagnostics.innerArea;
  out << std::setw(w) << diagnostics.outerArea;
  out << std::setw(w) << diagnostics.totalArea;
  out << std::setw(w) << diagnostics.interfaceLength;

  // ============================================================
  // Rising bubble
  // ============================================================

  if(diagnostics.hasRisingBubbleMetrics) {
    for(unsigned d = 0; d < diagnostics.barycenter.size(); ++d) {
      out << std::setw(w) << diagnostics.barycenter[d];
    }

    for(unsigned d = 0; d < diagnostics.meanVelocity.size(); ++d) {
      out << std::setw(w) << diagnostics.meanVelocity[d];
    }

    out << std::setw(w) << diagnostics.circularity;
  }

  // ============================================================
  // Rayleigh-Taylor
  // ============================================================

  if(diagnostics.hasRayleighTaylorMetrics) {
    out << std::setw(w) << diagnostics.pb;
    out << std::setw(w) << diagnostics.ps;
    out << std::setw(w) << diagnostics.psad;
  }

  // ============================================================
  // Phase inversion
  // ============================================================

  if(diagnostics.hasPhaseInversionMetrics) {
    out << std::setw(w) << diagnostics.fluid1UpperVolume;
    out << std::setw(w) << diagnostics.fluid1UpperRatio;
    out << std::setw(w) << diagnostics.fluid1VolumeRatio;

    out << std::setw(w) << diagnostics.potentialEnergy1;
    out << std::setw(w) << diagnostics.potentialEnergy2;

    out << std::setw(w) << diagnostics.kineticEnergy1;
    out << std::setw(w) << diagnostics.kineticEnergy2;

    out << std::setw(w) << diagnostics.enstrophy1;
    out << std::setw(w) << diagnostics.enstrophy2;

    out << std::setw(w) << diagnostics.mechanicalEnergy;

    out << std::setw(w) << diagnostics.potentialEnergy1Star;
    out << std::setw(w) << diagnostics.potentialEnergy2Star;

    out << std::setw(w) << diagnostics.kineticEnergy1Star;
    out << std::setw(w) << diagnostics.kineticEnergy2Star;

    out << std::setw(w) << diagnostics.interfaceAreaStar;
  }

  out << '\n';
}
