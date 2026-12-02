#pragma once

#include "TwoPhaseQuadrature.hpp"

bool IsPhasePresentOnFace(Mesh& msh, NumericVector& psi, const unsigned psiType, const unsigned iel, const unsigned iface, const bool P1) {
  const unsigned nFaceDof = msh.GetElementFaceDofNumber(iel, iface, psiType);

  std::vector<double> facePsi(nFaceDof);

  const double sign = P1 ? 1. : -1.;

  bool allZero = true;

  for(unsigned i = 0; i < nFaceDof; ++i) {
    const unsigned localDof = msh.GetLocalFaceVertexIndex(iel, iface, i);

    const unsigned globalDof = msh.GetSolutionDof(localDof, iel, psiType);

    facePsi[i] = sign * psi(globalDof);

    if(!std::isfinite(facePsi[i])) {
      std::cerr << "Nonfinite face level set" << ", element = " << iel << ", face = " << iface << std::endl;

      MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // A strictly positive nodal value is sufficient.
    if(facePsi[i] != 0.) allZero = false;
  }

  for(const double value : facePsi) {
    if(value > 0.) return true;
  }

  if(allZero) return false;

  // QUAD9: exact maximum of the quadratic edge polynomial.
  if(msh.GetDimension() == 2 && nFaceDof == 3) {
    const long double f0 = facePsi[0];
    const long double f1 = facePsi[1];
    const long double fm = facePsi[2];

    // p(xi) = a*xi^2 + b*xi + c, xi in [-1,1].
    const long double a = 0.5L * (f0 + f1) - fm;
    const long double b = 0.5L * (f1 - f0);
    const long double c = fm;

    long double maximum = std::max(f0, f1);

    if(a < 0.) {
      const long double xi = -b / (2.L * a);

      if(xi > -1.L && xi < 1.L) {
        const long double value = (a * xi + b) * xi + c;

        maximum = std::max(maximum, value);
      }
    }

    return maximum > 0.L;
  }

  // HEX27: polynomial classification of the QUAD9 face.
  if(msh.GetDimension() == 3 && nFaceDof == 9) {
    CutFemLevelSetData faceData(QUAD, facePsi, 12);

    if(faceData.GetPhase() == -1) return false;

    const auto& bernstein = faceData.GetBernsteinCoefficients();

    if(*std::max_element(bernstein.begin(), bernstein.end()) <= 0.L) {
      return false;
    }

    // Retain connectivity in uncertified cases.
    // Avoid deleting potentially physical interfaces.
    return true;
  }

  std::cerr << "Unsupported face geometry" << ", element = " << iel << ", face DOFs = " << nFaceDof << std::endl;

  MPI_Abort(MPI_COMM_WORLD, 1);

  return false;
}

std::unique_ptr<NumericVector> ComputePressureGPAnchoredElements(MultiLevelSolution& mlSol, const std::string& CName, const bool P1, const unsigned level, const unsigned levelC, const std::string* geometricPsiName = nullptr)  {
  Mesh* msh = mlSol.GetMultilevelMesh()->GetLevel(level);
  elem* el = msh->el;

  const unsigned iproc = msh->processor_id();
  const unsigned nprocs = msh->n_processors();

  const unsigned cIndex = mlSol.GetIndex(CName.c_str());

  Solution* sol = mlSol.GetSolutionLevel(level);
  NumericVector* solC = sol->_Sol[cIndex];

  NumericVector* solPsi = nullptr;

  unsigned psiType = 0;

  if(geometricPsiName != nullptr) {
    const unsigned psiIndex = mlSol.GetIndex(geometricPsiName->c_str());

    psiType = mlSol.GetSolutionType(psiIndex);

    solPsi = sol->_Sol[psiIndex];
  }

  auto flag = [&](const unsigned ielLevel, const double C) -> bool {
    if(ielLevel != levelC) return false;
    return P1 ? (C > 0.1) : (C < 0.9);
  };

  auto isCut = [&](const double C) -> bool {
    return std::fabs(C - 0.5) < 0.1;
  };

  auto elementFlag = [&](const unsigned ielLevel, const double C) -> unsigned {
    if(!flag(ielLevel, C)) return 0u;
    return isCut(C) ? 2u : 1u;
  };

  auto isRobustInterior = [&](const unsigned ielLevel, const double C) -> bool {
    if(ielLevel != levelC) return false;
    return P1 ? (C > 0.9) : (C < 0.1);
  };

  // ------------------------------------------------------------
  // Initialize anchored elements from robust interior cells
  // ------------------------------------------------------------

  auto gpAnchored = NumericVector::build();

  gpAnchored->init(*solC);
  gpAnchored->zero();

  for(unsigned iel = msh->_elementOffset[iproc]; iel < msh->_elementOffset[iproc + 1]; ++iel) {
    const double Ciel = (*solC)(iel);
    const unsigned ielLevel = msh->el->GetElementLevel(iel);

    if(isRobustInterior(ielLevel, Ciel)) {
      gpAnchored->set(iel, 1.0);
    }
  }

  gpAnchored->close();

  unsigned propagationIteration = 0;

  const unsigned maxPropagationIterations = msh->_elementOffset[nprocs] + 1;

  while(true) {
    auto newlyAnchored = NumericVector::build();

    newlyAnchored->init(*solC);
    newlyAnchored->zero();

    unsigned localAdded = 0;

    for(unsigned kproc = 0; kproc < nprocs; ++kproc) {
      for(int iel = msh->_elementOffset[kproc]; iel < msh->_elementOffset[kproc + 1]; ++iel) {
        unsigned eFlag1 = 0;
        unsigned anchored1 = 0;

        if(iproc == kproc) {
          const double Ciel = (*solC)(iel);
          const unsigned ielLevel = msh->el->GetElementLevel(iel);

          eFlag1 = elementFlag(ielLevel, Ciel);
          anchored1 = ((*gpAnchored)(iel) > 0.5) ? 1u : 0u;
        }

        MPI_Bcast(&eFlag1, 1, MPI_UNSIGNED, kproc, PETSC_COMM_WORLD);
        MPI_Bcast(&anchored1, 1, MPI_UNSIGNED, kproc, PETSC_COMM_WORLD);

        if(eFlag1 == 0 || anchored1 == 0) continue;

        unsigned nFaces = 0;

        if(iproc == kproc) {
          nFaces = msh->GetElementFaceNumber(iel);
        }

        MPI_Bcast(&nFaces, 1, MPI_UNSIGNED, kproc, PETSC_COMM_WORLD);

        for(unsigned iface = 0; iface < nFaces; ++iface) {
          int jel = -1;

          if(iproc == kproc) {
            jel = el->GetFaceElementIndex(iel, iface) - 1;
          }

          MPI_Bcast(&jel, 1, MPI_INT, kproc, PETSC_COMM_WORLD);

          if(jel < 0) continue;

          const unsigned jproc = msh->IsdomBisectionSearch(jel, 3);

          unsigned eFlag2 = 0;
          unsigned anchored2 = 0;

          if(jproc == kproc) {
            if(iproc == kproc) {
              const double Cjel = (*solC)(jel);
              const unsigned jelLevel = msh->el->GetElementLevel(jel);

              eFlag2 = elementFlag(jelLevel, Cjel);
              anchored2 = ((*gpAnchored)(jel) > 0.5) ? 1u : 0u;
            }
          }
          else {
            unsigned packet[2] = {0u, 0u};

            if(iproc == jproc) {
              const double Cjel = (*solC)(jel);
              const unsigned jelLevel = msh->el->GetElementLevel(jel);

              packet[0] = elementFlag(jelLevel, Cjel);
              packet[1] = ((*gpAnchored)(jel) > 0.5) ? 1u : 0u;

              MPI_Send(packet, 2, MPI_UNSIGNED, kproc, 321, PETSC_COMM_WORLD);
            }
            else if(iproc == kproc) {
              MPI_Recv(packet, 2, MPI_UNSIGNED, jproc, 321, PETSC_COMM_WORLD, MPI_STATUS_IGNORE);

              eFlag2 = packet[0];
              anchored2 = packet[1];
            }
          }

          if(iproc != kproc) continue;

          bool gpFace =eFlag2 > 0 &&(eFlag1 == 2 || eFlag2 == 2);

          if(gpFace && solPsi != nullptr) {
            gpFace = IsPhasePresentOnFace(*msh,*solPsi,psiType,iel,iface,P1);
          }

          if(!gpFace) continue;

          if(anchored2 == 0) {
            newlyAnchored->add(jel, 1.0);
            ++localAdded;
          }
        }
      }
    }

    newlyAnchored->close();

    unsigned globalAdded = 0;

    MPI_Allreduce(&localAdded, &globalAdded, 1, MPI_UNSIGNED, MPI_SUM, PETSC_COMM_WORLD);

    if(globalAdded == 0) break;

    gpAnchored->add(1.0, *newlyAnchored);
    gpAnchored->close();

    ++propagationIteration;

    if(propagationIteration > maxPropagationIterations) {
      throw std::runtime_error("Pressure GP connectivity propagation did not converge.");
    }
  }

  return gpAnchored;
}

// void ReclassifyUnsupportedPressureCells(MultiLevelSolution& mlSol, const std::string& CName, const unsigned level, const unsigned levelC, NumericVector* targetFlags = nullptr) {
void ReclassifyUnsupportedPressureCells(MultiLevelSolution& mlSol, const std::string& CName, const unsigned level, const unsigned levelC, NumericVector* targetFlags = nullptr, const std::string* geometricPsiName = nullptr) {
  Mesh* msh = mlSol.GetMultilevelMesh()->GetLevel(level);

  const unsigned iproc = msh->processor_id();

  const unsigned cIndex = mlSol.GetIndex(CName.c_str());

  Solution* sol = mlSol.GetSolutionLevel(level);
  NumericVector* solC = sol->_Sol[cIndex];

  // auto anchoredP1 = ComputePressureGPAnchoredElements(mlSol, CName, true, level, levelC);
  // auto anchoredP2 = ComputePressureGPAnchoredElements(mlSol, CName, false, level, levelC);

  auto anchoredP1 = ComputePressureGPAnchoredElements(mlSol, CName, true, level, levelC, geometricPsiName);

  auto anchoredP2 = ComputePressureGPAnchoredElements(mlSol, CName, false, level, levelC, geometricPsiName);

  unsigned localToP1 = 0;
  unsigned localToP2 = 0;
  unsigned localAmbiguous = 0;

  for(unsigned iel = msh->_elementOffset[iproc];
  iel < msh->_elementOffset[iproc + 1];
  ++iel) {
    const unsigned ielLevel = msh->el->GetElementLevel(iel);

    if(ielLevel != levelC) continue;

    const double C = (*solC)(iel);

    if(std::fabs(C - 0.5) >= 0.1) continue;

    const bool unsupportedP1 = ((*anchoredP1)(iel) < 0.5);
    const bool unsupportedP2 = ((*anchoredP2)(iel) < 0.5);

    if(unsupportedP1 && !unsupportedP2) {
      ++localToP2;
    }
    else if(unsupportedP2 && !unsupportedP1) {
      ++localToP1;
    }
    else if(unsupportedP1 && unsupportedP2) {
      ++localAmbiguous;
    }
  }

  unsigned localCounts[3] = {localToP1, localToP2, localAmbiguous};

  unsigned globalCounts[3] = {0u, 0u, 0u};

  MPI_Allreduce(localCounts, globalCounts, 3, MPI_UNSIGNED, MPI_SUM, PETSC_COMM_WORLD);

  if(iproc == 0) {
    std::cout << "Pressure cell reclassification:" << " mesh level = " << level << ", refinement level = " << levelC << ", connectivity = " << (geometricPsiName != nullptr ? "geometric" : "ghost penalty") << ", correction = " << (targetFlags != nullptr ? "level set" : "pressure") << ", to P1 = " << globalCounts[0] << ", to P2 = " << globalCounts[1] << ", ambiguous = " << globalCounts[2] << std::endl;
  }

  if(globalCounts[2] > 0) {
    if(targetFlags == nullptr) {
      throw std::runtime_error("Cannot reclassify cut cells unsupported in both phases.");
    }
    else if(iproc == 0) {
      std::cout << "WARNING: skipping ambiguous geometric cells = " << globalCounts[2] << std::endl;
    }
  }

  for(unsigned iel = msh->_elementOffset[iproc]; iel < msh->_elementOffset[iproc + 1]; ++iel) {
    const unsigned ielLevel = msh->el->GetElementLevel(iel);

    if(ielLevel != levelC) continue;

    const double C = (*solC)(iel);

    if(std::fabs(C - 0.5) >= 0.1) continue;

    const bool unsupportedP1 = ((*anchoredP1)(iel) < 0.5);
    const bool unsupportedP2 = ((*anchoredP2)(iel) < 0.5);

    // if(unsupportedP1 && !unsupportedP2) {
    //   solC->set(iel, 0.0);
    // }
    // else if(unsupportedP2 && !unsupportedP1) {
    //   solC->set(iel, 1.0);
    // }
    if(unsupportedP1 && !unsupportedP2) {
      if(targetFlags != nullptr) {
        targetFlags->set(iel, -1.);
      }
      else {
        solC->set(iel, 0.);
      }
    }
    else if(unsupportedP2 && !unsupportedP1) {
      if(targetFlags != nullptr) {
        targetFlags->set(iel, 1.);
      }
      else {
        solC->set(iel, 1.);
      }
    }
  }

  // solC->close();
  if(targetFlags != nullptr) {
    targetFlags->close();
  }
  else {
    solC->close();
  }
}

void SetUnphysicalPressureDofs(MultiLevelSolution& mlSol, const std::string& CName, const std::vector<std::string>& PName, const unsigned level0, const unsigned level1, const std::vector<double>& xtarget, const bool fixPressureAtOnePoint) {
  if (PName.size() != 2) {
    std::cout << "Error! Expected two pressure fields.\n";
    abort();
  }

  MultiLevelMesh& mlMsh = *mlSol.GetMultilevelMesh();
  const unsigned solCIndex = mlSol.GetIndex(CName.c_str());
  const unsigned solCType = mlSol.GetSolutionType(CName.c_str());

  if (solCType != 3) {
    std::cout << "Error! The C field must be PWC.\n";
    abort();
  }

  std::vector<unsigned> solPIndex(2);
  std::vector<unsigned> solPType(2);

  for (unsigned n = 0; n < 2; ++n) {
    solPIndex[n] = mlSol.GetIndex(PName[n].c_str());
    solPType[n] = mlSol.GetSolutionType(PName[n].c_str());
  }

  if (solPType[0] != solPType[1]) {
    std::cout << "Error! Pressure fields must have the same FE type.\n";
    abort();
  }

  for (unsigned l = level0; l <= level1; ++l) {
    Mesh& msh = *mlMsh.GetLevel(l);
    const unsigned iproc = msh.processor_id();
    const unsigned dim = msh.GetDimension();

    if (xtarget.size() < dim) {
      std::cout << "Error! xtarget has wrong dimension.\n";
      abort();
    }

    auto& solC = (mlSol.GetSolutionLevel(l))->_Sol[solCIndex];
    auto& solP1 = (mlSol.GetSolutionLevel(l))->_Sol[solPIndex[0]];
    auto& solP2 = (mlSol.GetSolutionLevel(l))->_Sol[solPIndex[1]];
    auto& solP1Bdc = (mlSol.GetSolutionLevel(l))->_Bdc[solPIndex[0]];
    auto& solP2Bdc = (mlSol.GetSolutionLevel(l))->_Bdc[solPIndex[1]];

    NumericVector* supportP1 = NumericVector::build().release();
    NumericVector* supportP2 = NumericVector::build().release();

    supportP1->init(*solP1);
    supportP2->init(*solP2);
    supportP1->zero();
    supportP2->zero();

    for (unsigned iel = msh._elementOffset[iproc]; iel < msh._elementOffset[iproc + 1]; ++iel) {
      const double C = (*solC)(iel);
      const unsigned nDofP1 = msh.GetElementDofNumber(iel, solPType[0]);
      const unsigned nDofP2 = msh.GetElementDofNumber(iel, solPType[1]);

      if (C >= 0.1) {
        for (unsigned i = 0; i < nDofP1; ++i) {
          const unsigned dof = msh.GetSolutionDof(i, iel, solPType[0]);
          supportP1->add(dof, 1.0);
        }
      }

      if (C <= 0.9) {
        for (unsigned i = 0; i < nDofP2; ++i) {
          const unsigned dof = msh.GetSolutionDof(i, iel, solPType[1]);
          supportP2->add(dof, 1.0);
        }
      }
    }

    supportP1->close();
    supportP2->close();

    const unsigned firstDof = solP1->first_local_index();
    const unsigned lastDof = solP1->last_local_index();

    for (unsigned dof = firstDof; dof < lastDof; ++dof) {
      if ((*supportP1)(dof) < 0.5) {
        solP1->set(dof, 0.0);
        solP1Bdc->set(dof, 0.0);
      }
    }

    for (unsigned dof = firstDof; dof < lastDof; ++dof) {
      if ((*supportP2)(dof) < 0.5) {
        solP2->set(dof, 0.0);
        solP2Bdc->set(dof, 0.0);
      }
    }

    if(fixPressureAtOnePoint) {
      double minDistance = std::numeric_limits<double>::max();
      int minDof = -1;

      for (unsigned iel = msh._elementOffset[iproc]; iel < msh._elementOffset[iproc + 1]; ++iel) {
        const unsigned nDofP = msh.GetElementDofNumber(iel, solPType[0]);

        if (solPType[0] == 3) {
          const unsigned dof = msh.GetSolutionDof(0, iel, solPType[0]);

          if (dof < firstDof || dof >= lastDof) continue;

          const unsigned nDofX = msh.GetElementDofNumber(iel, 2);
          const unsigned xDof = msh.GetSolutionDof(nDofX - 1, iel, 2);
          double distance2 = 0.0;

          for (unsigned k = 0; k < dim; ++k) {
            const double dx = (*msh._topology->_Sol[k])(xDof) - xtarget[k];
            distance2 += dx * dx;
          }

          if (((*supportP1)(dof) > 0.5 || (*supportP2)(dof) > 0.5) && distance2 < minDistance) {
            minDistance = distance2;
            minDof = static_cast<int>(dof);
          }
        }
        else {
          for (unsigned i = 0; i < nDofP; ++i) {
            const unsigned dof = msh.GetSolutionDof(i, iel, solPType[0]);

            if (dof < firstDof || dof >= lastDof) continue;

            const unsigned xDof = msh.GetSolutionDof(i, iel, 2);
            double distance2 = 0.0;

            for (unsigned k = 0; k < dim; ++k) {
              const double dx = (*msh._topology->_Sol[k])(xDof) - xtarget[k];
              distance2 += dx * dx;
            }

            if (((*supportP1)(dof) > 0.5 || (*supportP2)(dof) > 0.5) && distance2 < minDistance) {
              minDistance = distance2;
              minDof = static_cast<int>(dof);
            }
          }
        }
      }

      struct {
        double value;
        int index;
      } localMin, globalMin;

      localMin.value = minDistance;
      localMin.index = minDof;

      MPI_Allreduce(&localMin, &globalMin, 1, MPI_DOUBLE_INT, MPI_MINLOC, MPI_COMM_WORLD);

      if (globalMin.index >= 0) {
        const unsigned dof = static_cast<unsigned>(globalMin.index);

        if (dof >= firstDof && dof < lastDof) {
          if ((*supportP1)(dof) > 0.5) {
            solP1->set(dof, 0.0);
            solP1Bdc->set(dof, 0.0);
          }
          else {
            solP2->set(dof, 0.0);
            solP2Bdc->set(dof, 0.0);
          }
        }
      }
    }

    solP1->close();
    solP2->close();
    solP1Bdc->close();
    solP2Bdc->close();

    delete supportP1;
    delete supportP2;
  }
}
