#pragma once

#include "../EnrichedReinit.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace amr_correction {
using namespace femus;
namespace q = enriched_reinit::q1_detail;

// Enforce the native continuous Q2 space. Only owned slave entries may be
// changed; remote master values are communicated by the PETSc MatMult.
// Never impose wall signs, clamp Psi, or alter independent DOFs.
inline void Enforce(MultiLevelSolution& sol, const std::string& name,
                    const unsigned level, const unsigned step, const char* stage) {
  Mesh& mesh = *sol.GetMultilevelMesh()->GetLevel(level);
  const unsigned type = sol.GetSolutionType(name.c_str());
  q::collectiveRequire(type == 2, "AMR Psi correction requires Q2");
  const q::Layout layout(mesh,type);
  NumericVector& field = *sol.GetLevel(level)->_Sol[sol.GetIndex(name.c_str())];
  q::collectiveRequire(field.first_local_index()==layout.first &&
                       field.last_local_index()==layout.last,
                       "AMR Psi correction ownership mismatch");

  // Skip the matrix construction on globally unconstrained meshes. This is
  // collective: local absence of constraints does not imply global absence.
  if(!q::globalSum(mesh.GetAmrRestrictionMap().at(type).size())) return;
  const q::Constraints constraints(layout);
  if(!constraints.count) return;

  q::VecOwner x,y;
  PetscCallAbort(PETSC_COMM_WORLD,MatCreateVecs(constraints.P.v,&x.v,&y.v));
  q::toPetsc(field,x.v,layout);
  PetscCallAbort(PETSC_COMM_WORLD,MatMult(constraints.P.v,x.v,y.v));
  q::ownership(y.v,layout);

  std::vector<unsigned char> slave(layout.last-layout.first,0);
  for(const PetscInt s:constraints.slaves) slave[static_cast<unsigned>(s)-layout.first]=1;
  std::vector<std::pair<unsigned,double>> updates;
  updates.reserve(constraints.slaves.size());
  unsigned long long changed=0, opposite=0, phaseChanged=0;
  double maxChange=0., scale=0.;
  bool valid=true;
  const PetscScalar* a=nullptr;
  PetscCallAbort(PETSC_COMM_WORLD,VecGetArrayRead(y.v,&a));
  for(unsigned i=layout.first;i<layout.last;++i) {
    const unsigned k=i-layout.first;
    const double old=field(i), value=PetscRealPart(a[k]);
    if(!std::isfinite(old) || !std::isfinite(value)) { valid=false; continue; }
    scale=std::max({scale,std::abs(old),std::abs(value)});
    // An identity row is expected for every independent DOF. Do not write
    // these entries even if the native map unexpectedly changes one.
    if(!slave[k]) { if(old!=value) valid=false; continue; }
    if(old==value) continue;
    updates.emplace_back(i,value);
    ++changed;
    maxChange=std::max(maxChange,std::abs(old-value));
    if((old<0. && value>0.) || (old>0. && value<0.)) ++opposite;
    if((old>0.)!=(value>0.) || (old<0.)!=(value<0.)) ++phaseChanged;
  }
  PetscCallAbort(PETSC_COMM_WORLD,VecRestoreArrayRead(y.v,&a));
  q::collectiveRequire(valid,"Nonfinite AMR correction or nonidentity independent row");

  // All ranks close the field together, including ranks with no local slaves.
  for(const auto& u:updates) field.set(u.first,u.second);
  field.close();

  // Check the actual stored field, not just the scratch result: P*Psi=Psi.
  const double defect=constraints.defect(field);
  const double globalScale=q::globalMax(scale);
  const double tolerance=std::max(1.e-12*globalScale,std::numeric_limits<double>::min());
  q::collectiveRequire(std::isfinite(defect) && defect<=tolerance,
                       "AMR Psi correction failed its postcondition");
  const double globalChange=q::globalMax(maxChange);
  const auto globalChanged=q::globalSum(changed);
  const auto globalOpposite=q::globalSum(opposite);
  const auto globalPhaseChanged=q::globalSum(phaseChanged);
  if(mesh.processor_id()==0) {
    const auto flags=std::cout.flags(); const auto prec=std::cout.precision();
    std::cout << std::scientific << std::setprecision(12)
              << "AMR CORRECTION: step=" << step << ", stage=" << stage
              << ", hanging=" << constraints.count << ", changed=" << globalChanged
              << ", max correction=" << globalChange
              << ", opposite sign=" << globalOpposite
              << ", phase changes including zero=" << globalPhaseChanged
              << ", post defect=" << defect << ", tolerance=" << tolerance << std::endl;
    std::cout.flags(flags); std::cout.precision(prec);
  }
}
} // namespace amr_correction
