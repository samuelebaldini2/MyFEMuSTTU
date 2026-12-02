#pragma once

#include "TwoPhasePressure.hpp"
#include "TwoPhaseColorFunction.hpp"

bool ReclassifyUnsupportedPressureCells(MultiLevelSolution& mlSol, const std::string& cName, const unsigned level, const std::string& psiName, const unsigned levelF, const double psiFill, const bool geometricConnectivity = false) {
  MultiLevelMesh& mlMsh = *mlSol.GetMultilevelMesh();

  if(level > levelF || levelF + 1 != mlMsh.GetNumberOfLevels() || !std::isfinite(psiFill) || psiFill <= 0.) {
    throw std::runtime_error("Invalid level-set correction parameters");
  }

  if(geometricConnectivity && level != levelF) {
    throw std::runtime_error("Geometric connectivity requires the finest level");
  }

  const unsigned cIndex = mlSol.GetIndex(cName.c_str());

  const unsigned psiIndex = mlSol.GetIndex(psiName.c_str());

  const unsigned psiType = mlSol.GetSolutionType(psiIndex);

  Mesh& msh = *mlMsh.GetLevel(level);

  const unsigned iproc = msh.processor_id();

  auto* solC = mlSol.GetSolutionLevel(level)->_Sol[cIndex];

  // Detect unsupported elements.

  auto flag = NumericVector::build();

  flag->init(*solC);
  flag->zero();

  ReclassifyUnsupportedPressureCells(mlSol, cName, level, level, flag.get(), geometricConnectivity ? &psiName : nullptr);

  unsigned localRemoved = 0;

  for(unsigned iel = msh._elementOffset[iproc];
  iel < msh._elementOffset[iproc + 1]; ++iel) {
    if(std::fabs((*flag)(iel)) > 0.5) {
      ++localRemoved;
    }
  }

  unsigned globalRemoved = 0;

  MPI_Allreduce(&localRemoved, &globalRemoved, 1, MPI_UNSIGNED, MPI_SUM, MPI_COMM_WORLD);

  if(iproc == 0) {
    std::cout << "Level-set correction:" << " detection level = " << level << ", geometric connectivity = " << geometricConnectivity << ", unsupported cells = " << globalRemoved << std::endl;
  }

  if(globalRemoved == 0) return true;

  // Propagate correction flags to the finest mesh.

  for(unsigned l = level; l < levelF; ++l) {
    Mesh& msh_l = *mlMsh.GetLevel(l);

    auto* solCNext = mlSol.GetSolutionLevel(l + 1)->_Sol[cIndex];

    auto childFlag = NumericVector::build();

    childFlag->init(*solCNext);
    childFlag->zero();

    const unsigned maxChildren = 1u << msh_l.GetDimension();

    for(unsigned iel = msh_l._elementOffset[iproc];
    iel < msh_l._elementOffset[iproc + 1]; ++iel) {
      const double sign = (*flag)(iel);

      if(std::fabs(sign) < 0.5) continue;

      const unsigned nChildren = msh_l.GetRefinedElementIndex(iel) ? maxChildren : 1u;

      for(unsigned j = 0; j < nChildren; ++j) {
        const unsigned child = msh_l.el->GetChildElement(iel, j);

        childFlag->set(child, sign);
      }
    }

    childFlag->close();

    flag.swap(childFlag);
  }

  Mesh& mshF = *mlMsh.GetLevel(levelF);

  auto* solPsi = mlSol.GetSolutionLevel(levelF)->_Sol[psiIndex];

  const unsigned first = solPsi->first_local_index();

  const unsigned last = solPsi->last_local_index();

  auto MakePsiVector = [&]() {
    auto v = NumericVector::build();

    v->init(*solPsi);
    v->zero();

    return v;
  };

  // ==================================================
  // Attempt a correction on a selected group of cells.
  // ==================================================

  auto TryCorrection = [&](NumericVector* activeFlag, const bool constantFill) -> bool {
    // Save the current level set.
    // Previously accepted corrections are preserved.

    auto originalPsi = NumericVector::build();

    originalPsi->init(*solPsi);
    *originalPsi = *solPsi;
    originalPsi->close();

    // Identify DOFs requiring positive or negative Psi.

    // Identify target and protected DOFs.

    auto positive = MakePsiVector();
    auto negative = MakePsiVector();
    auto protectedDofs = MakePsiVector();

    auto* solCF = mlSol.GetSolutionLevel(levelF)->_Sol[cIndex];

    unsigned localFineCells = 0;

    for(unsigned iel = mshF._elementOffset[iproc];
    iel < mshF._elementOffset[iproc + 1]; ++iel) {
      const double sign = (*activeFlag)(iel);

      const bool targeted = std::fabs(sign) > 0.5;

      const bool protectedCell = !targeted && std::fabs((*solCF)(iel) - 0.5) < 0.1;

      if(!targeted && !protectedCell) continue;

      if(targeted) ++localFineCells;

      const unsigned nDof = mshF.GetElementDofNumber(iel, psiType);

      for(unsigned i = 0; i < nDof; ++i) {
        const unsigned dof = mshF.GetSolutionDof(i, iel, psiType);

        if(protectedCell) {
          protectedDofs->add(dof, 1.);
        }
        else if(sign > 0.) {
          positive->add(dof, 1.);
        }
        else {
          negative->add(dof, 1.);
        }
      }
    }

    positive->close();
    negative->close();
    protectedDofs->close();

    unsigned globalFineCells = 0;

    MPI_Allreduce(&localFineCells, &globalFineCells, 1, MPI_UNSIGNED, MPI_SUM, MPI_COMM_WORLD);

    if(globalFineCells == 0) return true;

    // Check incompatible phase constraints.

    unsigned localConflict = 0;

    for(unsigned i = first; i < last; ++i) {
      if((*positive)(i) > 0.5 && (*negative)(i) > 0.5) {
        ++localConflict;
      }
    }

    unsigned globalConflict = 0;

    MPI_Allreduce(&localConflict, &globalConflict, 1, MPI_UNSIGNED, MPI_SUM, MPI_COMM_WORLD);

    if(globalConflict > 0) {
      if(iproc == 0) {
        std::cout << "Level-set correction rejected:" << " detection level = " << level << ", conflicting DOFs = " << globalConflict << std::endl;
      }

      return false;
    }

    // Compute the correction increments.
    //
    // constantFill == false:
    // Modify only DOFs with the wrong sign.
    //
    // constantFill == true:
    // Impose a constant positive or negative value.

    auto delta = MakePsiVector();

    const double epsPsi = 1.e-3 * psiFill;

    for(unsigned i = first; i < last; ++i) {
      // Never directly modify a DOF belonging
      // to an unmarked cut element.

      if((*protectedDofs)(i) > 0.5) continue;

      const double oldValue = (*originalPsi)(i);

      double newValue = oldValue;

      if((*positive)(i) > 0.5) {
        if(constantFill) {
          newValue = psiFill;
        }
        else if(oldValue <= 0.) {
          newValue = epsPsi;
        }
      }
      else if((*negative)(i) > 0.5) {
        if(constantFill) {
          newValue = -psiFill;
        }
        else if(oldValue >= 0.) {
          newValue = -epsPsi;
        }
      }

      if(newValue != oldValue) {
        delta->set(i, newValue - oldValue);
      }
    }

    delta->close();

    // Account for AMR hanging nodes.

    auto hanging = MakePsiVector();
    auto hangingDelta = MakePsiVector();

    const auto& restriction = mshF.GetAmrRestrictionMap().at(psiType);

    for(const auto& row : restriction) {
      const unsigned master = row.first;

      if(master < first || master >= last) continue;

      const auto diagonal = row.second.find(master);

      if(diagonal == row.second.end()) continue;

      if(diagonal->second == 0.) {
        hanging->add(master, 1.);

        continue;
      }

      const double masterDelta = (*delta)(master);

      for(const auto& entry : row.second) {
        const unsigned slave = entry.first;
        const double coefficient = entry.second;

        if(slave == master || coefficient == 0.) continue;

        hanging->add(slave, 1.);

        if(masterDelta != 0.) {
          hangingDelta->add(slave, coefficient * masterDelta);
        }
      }
    }

    hanging->close();
    hangingDelta->close();

    // Apply the correction.

    for(unsigned i = first; i < last; ++i) {
      const double change = ((*hanging)(i) > 0.5) ? (*hangingDelta)(i) : (*delta)(i);

      if(change != 0.) {
        solPsi->set(i, (*originalPsi)(i) + change);
      }
    }

    solPsi->close();

    // Verify the resulting level-set polynomials.

    unsigned localInvalid = 0;

    for(unsigned iel = mshF._elementOffset[iproc];
    iel < mshF._elementOffset[iproc + 1]; ++iel) {
      const unsigned nDof = mshF.GetElementDofNumber(iel, psiType);

      const GeomElType geom = static_cast<GeomElType>(mshF.GetElementType(iel));

      std::vector<double> oldPsi(nDof);
      std::vector<double> newPsi(nDof);

      bool modified = false;
      bool finite = true;

      for(unsigned i = 0; i < nDof; ++i) {
        const unsigned dof = mshF.GetSolutionDof(i, iel, psiType);

        oldPsi[i] = (*originalPsi)(dof);
        newPsi[i] = (*solPsi)(dof);

        if(oldPsi[i] != newPsi[i]) {
          modified = true;
        }

        if(!std::isfinite(newPsi[i])) {
          finite = false;
        }
      }

      const double target = (*activeFlag)(iel);

      if(!modified && std::fabs(target) < 0.5) continue;

      if(!finite) {
        std::cerr << "Level-set correction failure:" << " rank = " << iproc << ", element = " << iel << ", reason = nonfinite values" << std::endl;

        ++localInvalid;

        continue;
      }

      try {
        const int oldPhase = ClassifyTwoPhaseCell(geom,oldPsi);
        const int newPhase = ClassifyTwoPhaseCell(geom,newPsi);
        const int preciseNewPhase = std::fabs(target) > 0.5 ? CutFemLevelSetData(geom,newPsi,12).GetPrecisePhase() : newPhase;

        std::string reason;

        if(target > 0.5) {
          if(preciseNewPhase != 1 || newPhase != 1) {
            reason = "target element not fully positive";
          }
        }
        else if(target < -0.5) {
          if(preciseNewPhase != -1 || newPhase != -1) {
            reason = "target element not fully negative";
          }
        }
        else {
          // Preserve unrelated physical interfaces.

          if(oldPhase == 0 && modified) {
            reason = "unmarked cut element modified";
          }
          else if(oldPhase != newPhase) {
            reason = "unmarked element changed phase";
          }
          else if(modified && oldPhase != 0 && CutFemLevelSetData(geom,oldPsi,12).GetPrecisePhase() == oldPhase && CutFemLevelSetData(geom,newPsi,12).GetPrecisePhase() != oldPhase) {
            reason = "unmarked bulk element lost precise phase certification";
          }
        }

        if(!reason.empty()) {
          std::cerr << "Level-set correction failure:" << " rank = " << iproc << ", detection level = " << level << ", element = " << iel << ", element level = " << mshF.el->GetElementLevel(iel) << ", constant fill = " << constantFill << ", target = " << target << ", old phase = " << oldPhase << ", new phase = " << newPhase << ", reason = " << reason << std::endl;

          ++localInvalid;
        }
      }
      catch(const std::exception& error) {
        std::cerr << "Level-set classification failure:" << " rank = " << iproc << ", element = " << iel << ", error = " << error.what() << std::endl;

        ++localInvalid;
      }
    }

    unsigned globalInvalid = 0;

    MPI_Allreduce(&localInvalid, &globalInvalid, 1, MPI_UNSIGNED, MPI_SUM, MPI_COMM_WORLD);

    // Reject only the current correction attempt.

    if(globalInvalid > 0) {
      *solPsi = *originalPsi;
      solPsi->close();

      if(iproc == 0) {
        std::cout << "Level-set correction rejected:" << " detection level = " << level << ", constant fill = " << constantFill << ", targeted fine cells = " << globalFineCells << ", invalid elements = " << globalInvalid << std::endl;
      }

      return false;
    }

    // Accept the correction and update C.

    UpdateColorFunction(mlSol, psiName, cName);

    if(level < levelF) {
      RestrictPWDCField(mlSol, cName, level, levelF);
    }

    if(iproc == 0) {
      std::cout << "Level-set correction accepted:" << " detection level = " << level << ", constant fill = " << constantFill << ", targeted fine cells = " << globalFineCells << std::endl;
    }

    return true;
  }; // End of TryCorrection.

  // ==================================================
  // Attempt 1: minimal correction of all marked cells.
  // ==================================================

  if(TryCorrection(flag.get(), false)) {
    return true;
  }

  // ==================================================
  // Attempt 2: constant filling of all marked cells.
  // ==================================================

  if(TryCorrection(flag.get(), true)) {
    return true;
  }

  // ==================================================
  // Fallback: identify independent connected groups.
  // ==================================================

  const unsigned nprocs = mshF.n_processors();

  // Pack only marked elements and their global DOFs.
  //
  // Layout:
  // [element ID, number of DOFs, DOF IDs...]

  std::vector<unsigned> localData;

  for(unsigned iel = mshF._elementOffset[iproc];
  iel < mshF._elementOffset[iproc + 1]; ++iel) {
    if(std::fabs((*flag)(iel)) < 0.5) continue;

    const unsigned nDof = mshF.GetElementDofNumber(iel, psiType);

    localData.push_back(iel);
    localData.push_back(nDof);

    for(unsigned i = 0; i < nDof; ++i) {
      localData.push_back(mshF.GetSolutionDof(i, iel, psiType));
    }
  }

  // Union-find data structures.

  std::map<unsigned, unsigned> parent;

  std::map<unsigned, unsigned> dofToElement;

  auto FindRoot = [&](unsigned iel) {
    while(parent.at(iel) != iel) {
      parent[iel] = parent.at(parent.at(iel));

      iel = parent.at(iel);
    }

    return iel;
  };

  // Communicate marked elements.
  // Every processor builds the same connected groups.

  for(unsigned kproc = 0;
  kproc < nprocs; ++kproc) {
    unsigned count = 0;

    if(iproc == kproc) {
      count = static_cast<unsigned>(localData.size());
    }

    MPI_Bcast(&count, 1, MPI_UNSIGNED, kproc, MPI_COMM_WORLD);

    std::vector<unsigned> data(count);

    if(iproc == kproc) {
      data = localData;
    }

    MPI_Bcast(data.data(), count, MPI_UNSIGNED, kproc, MPI_COMM_WORLD);

    unsigned pos = 0;

    while(pos < count) {
      const unsigned iel = data[pos++];

      const unsigned nDof = data[pos++];

      parent[iel] = iel;

      for(unsigned i = 0; i < nDof; ++i) {
        const unsigned dof = data[pos++];

        auto result = dofToElement.emplace(dof, iel);

        if(!result.second) {
          const unsigned other = result.first->second;

          const unsigned root1 = FindRoot(iel);

          const unsigned root2 = FindRoot(other);

          if(root1 != root2) {
            parent[root1] = root2;
          }
        }
      }
    }
  }

  // Collect elements belonging to each group.

  std::map<unsigned, std::vector<unsigned>> groups;

  for(const auto& entry : parent) {
    const unsigned iel = entry.first;

    const unsigned root = FindRoot(iel);

    groups[root].push_back(iel);
  }

  if(iproc == 0) {
    std::cout << "Level-set correction fallback:" << " detection level = " << level << ", connected groups = " << groups.size() << std::endl;
  }

  // If only one group exists, both correction
  // strategies have already failed.

  if(groups.size() <= 1) {
    return false;
  }

  // ==================================================
  // Correct each group independently.
  // ==================================================

  unsigned acceptedGroups = 0;
  unsigned rejectedGroups = 0;

  unsigned acceptedCells = 0;
  unsigned rejectedCells = 0;

  for(const auto& group : groups) {
    auto groupFlag = NumericVector::build();

    groupFlag->init(*flag);
    groupFlag->zero();

    for(const unsigned iel : group.second) {
      if(iel >= mshF._elementOffset[iproc] && iel < mshF._elementOffset[iproc + 1]) {
        groupFlag->set(iel, (*flag)(iel));
      }
    }

    groupFlag->close();

    if(iproc == 0) {
      std::cout << "Correcting level-set group:" << " ID = " << group.first << ", cells = " << group.second.size() << std::endl;
    }

    // First try minimal correction.

    bool accepted = TryCorrection(groupFlag.get(), false);

    // If necessary, try constant filling.

    if(!accepted) {
      accepted = TryCorrection(groupFlag.get(), true);
    }

    if(accepted) {
      ++acceptedGroups;

      acceptedCells += static_cast<unsigned>(group.second.size());
    }
    else {
      ++rejectedGroups;

      rejectedCells += static_cast<unsigned>(group.second.size());
    }
  }

  if(iproc == 0) {
    std::cout << "Level-set component correction:" << " detection level = " << level << ", accepted groups = " << acceptedGroups << ", rejected groups = " << rejectedGroups << ", accepted fine cells = " << acceptedCells << ", rejected fine cells = " << rejectedCells << std::endl;
  }

  return rejectedGroups == 0;
}
void RemoveUnsupportedInterfaces(MultiLevelSolution& mlSol, const std::string& psiName, const std::string& cName, const unsigned levelC, const unsigned levelF, const double hC, const double hF) {
  const unsigned iproc = mlSol.GetMultilevelMesh()->GetLevel(levelF)->processor_id();

  const bool fineAccepted = ReclassifyUnsupportedPressureCells(mlSol, cName, levelF, psiName, levelF, hF, false);

  if(!fineAccepted && iproc == 0) {
    std::cout << "WARNING: incomplete fine-grid interface removal" << std::endl;
  }

  if(levelC < levelF) {
    RestrictPWDCField(mlSol, cName, levelC, levelF);
  }
}
