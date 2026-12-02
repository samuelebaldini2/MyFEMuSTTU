#pragma once

#include "TwoPhaseQuadrature.hpp"
#include "TwoPhaseCutDetection.hpp"

template <class PsiType>
void FlagFinestMeshLevel(MultiLevelMesh& mlMsh, const PsiType& psi) {
  const unsigned level = mlMsh.GetNumberOfLevels() - 1;
  Mesh& msh = *mlMsh.GetLevel(level);

  const unsigned iproc = msh.processor_id();
  const unsigned dim = msh.GetDimension();
  const unsigned xType = 2;
  const unsigned amrIndex = msh.GetAmrIndex();

  auto& xv = msh._topology->_Sol;
  auto* amrFlag = msh._topology->_Sol[amrIndex];

  amrFlag->zero();

  const unsigned offset = msh._elementOffset[iproc];
  const unsigned offsetp1 = msh._elementOffset[iproc + 1];

  std::vector<double> x(dim);

  for(unsigned iel = offset; iel < offsetp1; ++iel) {
    const unsigned nDof = msh.GetElementDofNumber(iel, xType);

    std::vector<double> nodalValues(nDof);
    for(unsigned i = 0; i < nDof; ++i) {
      const unsigned xDof = msh.GetSolutionDof(i, iel, xType);
      for(unsigned k = 0; k < dim; ++k) x[k] = (*xv[k])(xDof);
      nodalValues[i] = psi(x);
    }
    if(ClassifyTwoPhaseCell(static_cast<GeomElType>(msh.GetElementType(iel)),nodalValues) == 0) amrFlag->set(iel,2);
  }

  amrFlag->close();

  for(unsigned iel = offset; iel < offsetp1; ++iel) {
    if((*amrFlag)(iel) == 2) {
      for(unsigned j = 0; j < msh.el->GetElementNearElementSize(iel, 1); ++j) {
        const unsigned jel = msh.el->GetElementNearElement(iel, j);

        if(offset <= jel && jel < offsetp1) {
          if((*amrFlag)(jel) < 0.5) amrFlag->set(jel, 1);
        }
        else {
          amrFlag->add(jel, 1);
        }
      }
    }
  }

  amrFlag->close();

  unsigned localRefined = 0;

  for(unsigned iel = offset; iel < offsetp1; ++iel) {
    if((*amrFlag)(iel) > 0.5) {
      amrFlag->set(iel, 1);

      ++localRefined;
    }
  }

  amrFlag->close();

  unsigned globalRefined = 0;

  MPI_Allreduce(&localRefined, &globalRefined, 1, MPI_UNSIGNED, MPI_SUM, MPI_COMM_WORLD);

  msh.el->SetRefinedElementNumber(globalRefined);
}

void FlagFinestMeshLevel(MultiLevelMesh & mlMsh, const double & r, const std::vector<double> &xc) {
  const unsigned level = mlMsh.GetNumberOfLevels() - 1;
  Mesh &msh = *mlMsh.GetLevel(level);
  const unsigned iproc = msh.processor_id();
  const unsigned dim = msh.GetDimension();
  const unsigned xType = 2;
  const unsigned amrIndex = msh.GetAmrIndex();

  const double r2 = r * r;

  auto &xv = msh._topology->_Sol;
  auto *amrFlag = msh._topology->_Sol[amrIndex];

  amrFlag->zero();

  unsigned offset = msh._elementOffset[iproc];
  unsigned offsetp1 = msh._elementOffset[iproc + 1];

  for (unsigned iel = offset; iel < offsetp1; ++iel) {
    const unsigned nDof = msh.GetElementDofNumber(iel, xType);

    const unsigned xDof0 = msh.GetSolutionDof(0, iel, xType);
    double d2_0 = r2;
    for (unsigned k = 0; k < dim; ++k) {
      const double d = (*xv[k])(xDof0) - xc[k];
      d2_0 -= d * d;
    }
    const int sign0 = (d2_0 > 0.) ? 1 : -1;

    bool signChange = false;
    for (unsigned i = 1; i < nDof; ++i) {
      const unsigned xDof = msh.GetSolutionDof(i, iel, xType);
      double d2 = r2;

      for (unsigned k = 0; k < dim; ++k) {
        const double d = (*xv[k])(xDof) - xc[k];
        d2 -= d * d;
      }

      const int signi = (d2 > 0.) ? 1 : -1;
      if (signi != sign0) {
        signChange = true;
        break;
      }
    }

    if (signChange) {
      amrFlag->set(iel, 2);
    }
  }
  amrFlag->close();

  for (unsigned iel = offset; iel < offsetp1; ++iel) {
    if ((*amrFlag)(iel) == 2) {
      for (unsigned j = 0; j < msh.el->GetElementNearElementSize(iel, 1); j++) {
        unsigned jel = msh.el->GetElementNearElement(iel, j);
        if (offset <= jel && jel < offsetp1) {
          if ((*amrFlag)(jel) < 0.5) amrFlag->set(jel, 1); // this is on spot since jel belongs to iproc
        }
        else {
          amrFlag->add(jel, 1); // this is buffered since jel does not belong to iproc
        }
      }
    }
  }
  amrFlag->close();

  unsigned localRefined = 0;
  for (unsigned iel = offset; iel < offsetp1; ++iel) {
    if ((*amrFlag)(iel) > 0.5) {
      amrFlag->set(iel, 1);
      ++localRefined;
    }
  }
  amrFlag->close();

  unsigned globalRefined = 0;
  MPI_Allreduce(&localRefined, &globalRefined, 1, MPI_UNSIGNED, MPI_SUM, MPI_COMM_WORLD);

  msh.el->SetRefinedElementNumber(globalRefined);
}

void FlagFinestMeshLevel(MultiLevelMesh & mlMsh, MyVector<unsigned> &XIel) {
  const unsigned level = mlMsh.GetNumberOfLevels() - 1;
  Mesh &msh = *mlMsh.GetLevel(level);
  const unsigned iproc = msh.processor_id();
  const unsigned dim = msh.GetDimension();
  const unsigned amrIndex = msh.GetAmrIndex();

  auto *amrFlag = msh._topology->_Sol[amrIndex];

  amrFlag->zero();

  unsigned offset = msh._elementOffset[iproc];
  unsigned offsetp1 = msh._elementOffset[iproc + 1];

  for (unsigned i = XIel.begin(); i < XIel.end(); i++) {
    unsigned iel = XIel[i];
    amrFlag->set(iel, 2);
  }
  amrFlag->close();

  for (unsigned iel = offset; iel < offsetp1; ++iel) {
    if ((*amrFlag)(iel) == 2) {
      for (unsigned j = 0; j < msh.el->GetElementNearElementSize(iel, 1); j++) {
        unsigned jel = msh.el->GetElementNearElement(iel, j);
        if (offset <= jel && jel < offsetp1) {
          if ((*amrFlag)(jel) < 0.5) amrFlag->set(jel, 1); // this is on spot since jel belongs to iproc
        }
        else {
          amrFlag->add(jel, 1); // this is buffered since jel does not belong to iproc
        }
      }
    }
  }
  amrFlag->close();

  unsigned localRefined = 0;
  for (unsigned iel = offset; iel < offsetp1; ++iel) {
    if ((*amrFlag)(iel) > 0.5) {
      amrFlag->set(iel, 1);
      ++localRefined;
    }
  }
  amrFlag->close();

  unsigned globalRefined = 0;
  MPI_Allreduce(&localRefined, &globalRefined, 1, MPI_UNSIGNED, MPI_SUM, MPI_COMM_WORLD);

  msh.el->SetRefinedElementNumber(globalRefined);
}

unsigned CheckCutCellRefinementBand(MultiLevelSolution& mlSol, const std::string& cName, const unsigned level) {
  Mesh& msh = *mlSol.GetMultilevelMesh()->GetLevel(level);

  const unsigned iproc = msh.processor_id();

  const unsigned cIndex = mlSol.GetIndex(cName.c_str());

  auto* solC = mlSol.GetSolutionLevel(level)->_Sol[cIndex];

  unsigned localInvalid = 0;

  for(unsigned iel = msh._elementOffset[iproc];
  iel < msh._elementOffset[iproc + 1]; ++iel) {
    if(std::fabs((*solC)(iel) - 0.5) >= 0.1) continue;

    const unsigned ielLevel = msh.el->GetElementLevel(iel);

    bool invalid = false;

    if(ielLevel != level) {
      std::cerr << "CUT CELL OUTSIDE REFINEMENT BAND" << ", rank = " << iproc << ", element = " << iel << ", element level = " << ielLevel << ", expected level = " << level << std::endl;

      invalid = true;
    }

    for(unsigned iface = 0;
    iface < msh.GetElementFaceNumber(iel);
    ++iface) {
      // FEMuS convention:
      // boundary index == 0 identifies an internal
      // nonconforming AMR boundary.

      if(msh.el->GetBoundaryIndex(iel, iface) == 0) {
        std::cerr << "CUT CELL ON AMR BOUNDARY" << ", rank = " << iproc << ", element = " << iel << ", face = " << iface << ", element level = " << ielLevel << std::endl;

        invalid = true;
      }
    }

    if(invalid) ++localInvalid;
  }

  unsigned globalInvalid = 0;

  MPI_Allreduce(&localInvalid, &globalInvalid, 1, MPI_UNSIGNED, MPI_SUM, MPI_COMM_WORLD);

  if(iproc == 0) {
    std::cout << "Cut-cell refinement-band violations:" << " level = " << level << ", cells = " << globalInvalid << std::endl;
  }

  return globalInvalid;
}

double GetMaxElementH(Mesh* msh, const unsigned level) {
  const unsigned dim = msh->GetDimension();
  const unsigned iproc = msh->processor_id();
  const unsigned solXType = 2;

  double hLocalMax = 0.;

  std::vector<std::vector<double>> coordX(dim);
  std::vector<double> phiX;
  std::vector<double> phiX_x;

  for(unsigned iel = msh->_elementOffset[iproc]; iel < msh->_elementOffset[iproc + 1]; ++iel) {
    if(msh->el->GetElementLevel(iel) != static_cast<int>(level)) continue;

    const unsigned ielGeom = msh->GetElementType(iel);
    const unsigned nDofsX = msh->GetElementDofNumber(iel, solXType);

    for(unsigned d = 0; d < dim; ++d) coordX[d].resize(nDofsX);

    for(unsigned i = 0; i < nDofsX; ++i) {
      const unsigned xDof = msh->GetSolutionDof(i, iel, solXType);

      for(unsigned d = 0; d < dim; ++d) coordX[d][i] = (*msh->_topology->_Sol[d])(xDof);
    }

    const elem_type* femX = msh->_finiteElement[ielGeom][solXType];

    double cellMeasure = 0.;

    for(unsigned ig = 0; ig < femX->GetGaussPointNumber(); ++ig) {
      double weightX = 0.;

      femX->Jacobian(coordX, ig, weightX, phiX, phiX_x);

      cellMeasure += weightX;
    }

    const double h = std::pow(cellMeasure, 1.0 / static_cast<double>(dim));

    hLocalMax = std::max(hLocalMax, h);
  }

  double hGlobalMax = 0.;

  MPI_Allreduce(&hLocalMax, &hGlobalMax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

  return hGlobalMax;
}
