#pragma once

#include "TwoPhaseCommon.hpp"

// Explicitly prepare the finest-level velocity and pressure fields. This is
// the same coarse-to-fine transfer formerly hidden in physical diagnostics.
// It changes only the current velocity/pressure vectors on finer levels.
inline void ProlongVelocityAndPressureToFineLevel(
    MultiLevelSolution& mlSol,
    const std::vector<std::string>& velocityName,
    const std::vector<std::string>& pressureName,
    const unsigned velocityLevel) {
  MultiLevelMesh& mlMsh = *mlSol.GetMultilevelMesh();
  if(!mlMsh.GetNumberOfLevels()) throw std::runtime_error("Cannot prolong fields on an empty mesh");
  const unsigned level = mlMsh.GetNumberOfLevels()-1u;
  const unsigned dim = mlMsh.GetLevel(level)->GetDimension();
  if(velocityLevel > level || velocityName.size() != dim || pressureName.size() != 2u)
    throw std::runtime_error("Invalid velocity/pressure prolongation layout");
  std::vector<unsigned> velocityIndex(dim), pressureIndex(2);
  for(unsigned d = 0; d < dim; ++d) velocityIndex[d] = mlSol.GetIndex(velocityName[d].c_str());
  for(unsigned p = 0; p < 2; ++p) pressureIndex[p] = mlSol.GetIndex(pressureName[p].c_str());
  const unsigned velocityType = mlSol.GetSolutionType(velocityIndex[0]);
  const unsigned pressureType = mlSol.GetSolutionType(pressureIndex[0]);
  for(unsigned d = 1; d < dim; ++d)
    if(mlSol.GetSolutionType(velocityIndex[d]) != velocityType)
      throw std::runtime_error("Velocity prolongation requires a common FE type");
  if(mlSol.GetSolutionType(pressureIndex[1]) != pressureType)
    throw std::runtime_error("Pressure prolongation requires a common FE type");

  for(unsigned l = velocityLevel; l < level; ++l) {
    Solution* sol_l = mlSol.GetSolutionLevel(l);
    Solution* sol_lp1 = mlSol.GetSolutionLevel(l+1u);
    Mesh* msh_lp1 = mlMsh.GetLevel(l+1u);
    SparseMatrix* Pv = msh_lp1->GetCoarseToFineProjection(velocityType);
    SparseMatrix* Pp = msh_lp1->GetCoarseToFineProjection(pressureType);
    for(unsigned d = 0; d < dim; ++d)
      sol_lp1->_Sol[velocityIndex[d]]->matrix_mult(*(sol_l->_Sol[velocityIndex[d]]), *Pv);
    for(unsigned p = 0; p < 2; ++p)
      sol_lp1->_Sol[pressureIndex[p]]->matrix_mult(*(sol_l->_Sol[pressureIndex[p]]), *Pp);
  }
}

void GetSolutionGradient(MultiLevelSolution & mlSol, const std::string & solName, std::vector<std::string> &gradSolName) {
  MultiLevelMesh &mlMsh = *mlSol.GetMultilevelMesh();
  const unsigned level = mlMsh.GetNumberOfLevels() - 1u;
  Mesh &msh = *mlMsh.GetLevel(level);
  Solution &sol = *mlSol.GetLevel(level);
  const unsigned iproc = msh.processor_id();
  const unsigned dim = msh.GetDimension();

  unsigned solIndex = mlSol.GetIndex(solName.c_str());
  unsigned gammaIndex = mlSol.GetIndex("Gamma");

  std::vector<unsigned> gradSolIndex(dim);
  for(unsigned d = 0; d < dim; d++) gradSolIndex[d] = mlSol.GetIndex(gradSolName[d].c_str());

  unsigned solType = mlSol.GetSolutionType(solName.c_str());

  const unsigned xType = 2u; // coordinate field type

  auto &xv = msh._topology->_Sol;
  std::vector<std::vector<double>> x(dim);
  std::vector<double> isol;
  std::vector<double> phi;
  std::vector<double> phi_x;
  double weight;
  std::vector<unsigned> idof;

  auto &gammaVec = sol._Sol[gammaIndex];
  auto &solVec = sol._Sol[solIndex];

  std::vector<NumericVector*> gradSolVec(dim);

  gammaVec->zero();
  for(unsigned d = 0; d < dim; d++)  {
    gradSolVec[d] = sol._Sol[gradSolIndex[d]];
    gradSolVec[d]->zero();
  }

  unsigned offset = msh._elementOffset[iproc];
  unsigned offsetp1 = msh._elementOffset[iproc + 1];
  // Loop over local elements and interpolate psi2D at solution DoFs
  for (unsigned iel = offset; iel < offsetp1; ++iel) {
    unsigned ielType = msh.GetElementType(iel);

    const unsigned nDof = msh.GetElementDofNumber(iel, solType);

    isol.resize(nDof);
    idof.resize(nDof);
    for(unsigned d = 0; d < dim; d++)  {
      x[d].resize(nDof);
    }

    for (unsigned i = 0; i < nDof; ++i) {
      const unsigned iDof = msh.GetSolutionDof(i, iel, solType);
      idof[i] = iDof;
      isol[i] = (*solVec)(iDof);
      // Get physical coordinates of the current DoF
      const unsigned xDof = msh.GetSolutionDof(i, iel, xType);
      for (unsigned d = 0; d < dim; ++d) {
        x[d][i] = (*xv[d])(xDof);
      }
    }

    for(unsigned ig = 0; ig < msh._finiteElement[ielType][solType]->GetGaussPointNumber(); ig++) {
      // *** get gauss point weight, test function and test function partial derivatives ***
      msh._finiteElement[ielType][solType]->Jacobian(x, ig, weight, phi, phi_x);

      std::vector<double> grad(dim, 0.);

      for(unsigned i = 0; i < nDof; i++) {
        for(unsigned d = 0; d < dim; d++) {
          grad[d] += isol[i] * phi_x[d + i * dim] * weight;
        }
      }

      for(unsigned i = 0; i < nDof; i++) {
        for(unsigned d = 0; d < dim; d++) {
          (*gradSolVec[d]).add(idof[i], grad[d] * phi[i] * weight);
        }
        (*gammaVec).add(idof[i], phi[i] * weight);
      }
    }
  }

  gammaVec->close();
  for(unsigned d = 0; d < dim; d++)  {
    gradSolVec[d]->close();
  }

  offset = msh._dofOffset[solType][iproc];
  offsetp1 = msh._dofOffset[solType][iproc + 1];

  for(unsigned i = offset; i < offsetp1; i++) {
    for(unsigned d = 0; d < dim; d++) {
      double value = (*gradSolVec[d])(i);
      (*gradSolVec[d]).set(i, value / (*gammaVec)(i) );
    }
  }
  for(unsigned d = 0; d < dim; d++)  {
    gradSolVec[d]->close();
  }
}

double ComputeArea(MultiLevelSolution & mlSol, const std::string & solName) {
  MultiLevelMesh &mlMsh = *mlSol.GetMultilevelMesh();
  const unsigned level = mlMsh.GetNumberOfLevels() - 1u;

  Mesh &msh = *mlMsh.GetLevel(level);
  Solution &sol = *mlSol.GetLevel(level);

  const unsigned iproc = msh.processor_id();
  const unsigned dim   = msh.GetDimension();

  const unsigned solIndex = mlSol.GetIndex(solName.c_str());

  const unsigned solType = mlSol.GetSolutionType(solName.c_str());

  const unsigned xType = 2u; // coordinate field type

  auto &xv = msh._topology->_Sol;
  auto &solVec = sol._Sol[solIndex];

  std::vector<std::vector<double>> x(dim);
  std::vector<double> isol;

  std::vector<double> phi;
  std::vector<double> phi_x;

  double weight = 0.0;

  auto Hpos = [](const double psi) -> double {
    return (psi > 0.0) ? 1.0 : 0.0;
  };

  double localArea = 0.0;

  const unsigned offset = msh._elementOffset[iproc];

  const unsigned offsetp1 = msh._elementOffset[iproc + 1];

  for (unsigned iel = offset; iel < offsetp1; ++iel) {
    const unsigned ielType = msh.GetElementType(iel);

    const unsigned nDof = msh.GetElementDofNumber(iel, solType);

    isol.resize(nDof);

    for (unsigned d = 0; d < dim; ++d) {
      x[d].resize(nDof);
    }

    for (unsigned i = 0; i < nDof; ++i) {
      const unsigned iDof = msh.GetSolutionDof(i, iel, solType);

      isol[i] = (*solVec)(iDof);

      const unsigned xDof = msh.GetSolutionDof(i, iel, xType);

      for (unsigned d = 0; d < dim; ++d) {
        x[d][i] = (*xv[d])(xDof);
      }
    }

    double A = 0.0;
    double Ap = 0.0;

    const unsigned nGauss = msh._finiteElement[ielType][solType]->GetGaussPointNumber();

    for (unsigned ig = 0; ig < nGauss; ++ig) {
      phi.clear();
      phi_x.clear();

      msh._finiteElement[ielType][solType]->Jacobian(x, ig, weight, phi, phi_x);

      A += weight;

      double psi_q = 0.0;

      for (unsigned i = 0; i < nDof; ++i) {
        psi_q += isol[i] * phi[i];
      }

      Ap += weight * Hpos(psi_q);
    }

    if (A > 0.0) {
      localArea += Ap;
    }
  }

  double area = 0.0;

  MPI_Allreduce(&localArea, &area, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

  if (iproc == 0) {
    std::cout << "=======================================" << std::endl;
    std::cout << "Internal area(" << solName << ") = " << area << std::endl;
    std::cout << "=======================================" << std::endl;
  }

  return area;
}
