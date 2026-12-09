#pragma once

// Persistent removal of selected phase components.  The selector is deliberately
// external: this file changes only the geometry supplied by its caller.
//
// A conforming Q1 mask b is squared exactly in the tensor Q2 space.  Psi +/- A*b^2
// is monotone with respect to the removed phase and leaves every protected Q2
// polynomial unchanged.  Only sparse native AMR maps and field vectors are used.

#include "EnrichedReinit.hpp"
#include "utils/TwoPhaseCutDetection.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <iomanip>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace unsupported_phase_cleanup {
using namespace femus;
namespace q = enriched_reinit::q1_detail;

struct PsiOptions {
  unsigned certificationDepth = 12;
  // ex46 supplies its flow-grid hC.  Zero uses each fine cell's own size.
  // A fine-grid refinement must not tighten a coarse-scale cleanup guard.
  double referenceLength = 0.;
  // Geometric, dimensionless guards, independent of the number of unknowns.
  // These are profile-quality tolerances, not a signed-distance theorem.
  double maximumAmplitudeOverH = 64.;
  double maximumShiftOverH = 8.;
  double maximumRelativeGradientChange = 8.;
  // Used only after redistancing, for ex46's signed-distance representation.
  // This loose sampled guard admits constant far fields and medial axes.
  double maximumDistanceGradientError = 1.;
  double conformityRelativeTolerance = 1.e-11;
};

struct PsiResult {
  bool changed = false;
  bool needsReinitialization = false;
  bool pendingOppositePhase = false;
  bool usedLinearFallback = false;
  unsigned processedPhase = 0; // 1 removes Psi>0; 2 removes Psi<0.
  unsigned amplitudeTrials = 0;
  unsigned long long changedDofs = 0;
  unsigned long long removedCells = 0;
  double amplitude = 0.;
  double maximumShiftOverH = 0.;
  double maximumRelativeGradientChange = 0.;
  double maximumDistanceGradientError = 0.;
  // Global DOF indices owned by this rank.  Master dependencies are protected.
  std::vector<unsigned> protectedOwnedDofs;
  std::vector<unsigned> editableIndependentDofs;
  // Element vectors use e - mesh._elementOffset[rank].
  std::vector<unsigned char> removedLocalElements;
  std::vector<unsigned char> protectedLocalElements;
  std::vector<unsigned char> affectedLocalElements;
  std::vector<int> originalElementPhase;
  std::unique_ptr<NumericVector> beforeEdit;
};

namespace detail {

inline std::unique_ptr<NumericVector> copyField(NumericVector& source) {
  auto copy = NumericVector::build();
  copy->init(source);
  *copy = source;
  copy->close();
  return copy;
}

inline void zeroVector(Vec& vector, const q::Constraints& constraints) {
  PetscCallAbort(PETSC_COMM_WORLD,MatCreateVecs(constraints.P.v,&vector,nullptr));
  PetscCallAbort(PETSC_COMM_WORLD,VecSet(vector,0.));
}

inline void addFlag(Vec vector, unsigned dof) {
  PetscCallAbort(PETSC_COMM_WORLD,VecSetValue(vector,static_cast<PetscInt>(dof),1.,ADD_VALUES));
}

// Mark independent columns influencing flagged rows.  Q2 constraint weights
// may be negative: dependency uses nonzero entries, never a signed sum.
inline void markMasters(const q::Constraints& constraints, Vec rows, Vec masters) {
  PetscCallAbort(PETSC_COMM_WORLD,VecSet(masters,0.));
  const PetscScalar* flags = nullptr;
  PetscCallAbort(PETSC_COMM_WORLD,VecGetArrayRead(rows,&flags));
  for(unsigned row=constraints.l.first;row<constraints.l.last;++row) {
    if(PetscRealPart(flags[row-constraints.l.first])<=0.) continue;
    PetscInt count = 0;
    const PetscInt* columns = nullptr;
    const PetscScalar* values = nullptr;
    PetscCallAbort(PETSC_COMM_WORLD,MatGetRow(constraints.P.v,static_cast<PetscInt>(row),&count,&columns,&values));
    for(PetscInt j=0;j<count;++j)
      if(PetscAbsScalar(values[j])>0.) addFlag(masters,static_cast<unsigned>(columns[j]));
    PetscCallAbort(PETSC_COMM_WORLD,MatRestoreRow(constraints.P.v,static_cast<PetscInt>(row),&count,&columns,&values));
  }
  PetscCallAbort(PETSC_COMM_WORLD,VecRestoreArrayRead(rows,&flags));
  q::finishAssembly(masters);
}

inline std::vector<double> elementValues(Mesh& mesh, unsigned element,
                                         const NumericVector& field) {
  const unsigned count=mesh.GetElementDofNumber(element,2);
  std::vector<double> values(count);
  for(unsigned i=0;i<count;++i) values[i]=field(mesh.GetSolutionDof(i,element,2));
  return values;
}

inline int precisePhase(Mesh& mesh, unsigned element, const NumericVector& field,
                        unsigned depth) {
  return CutFemLevelSetData(static_cast<GeomElType>(mesh.GetElementType(element)),
                           elementValues(mesh,element,field),depth,
                           CutFemLevelSetData::Detection::Precise).GetPrecisePhase();
}

inline void enforceConstraints(NumericVector& field, const q::Constraints& constraints,
                                const PsiResult& result, const PsiOptions& options) {
  q::VecOwner x,y;
  PetscCallAbort(PETSC_COMM_WORLD,MatCreateVecs(constraints.P.v,&x.v,&y.v));
  q::toPetsc(field,x.v,constraints.l);
  PetscCallAbort(PETSC_COMM_WORLD,MatMult(constraints.P.v,x.v,y.v));
  q::fromPetsc(y.v,field,constraints.l);
  // Preserve protected values bit for bit.  Native constraint reconstruction
  // can otherwise change a previously conforming slave by roundoff alone.
  for(unsigned id:result.protectedOwnedDofs) field.set(id,(*result.beforeEdit)(id));
  field.close();
  double localScale=0.;
  for(unsigned id=constraints.l.first;id<constraints.l.last;++id)
    localScale=std::max(localScale,std::abs(field(id)));
  const double scale=q::globalMax(localScale);
  const double tolerance=std::max(options.conformityRelativeTolerance*scale,
                                   std::numeric_limits<double>::min());
  q::collectiveRequire(constraints.defect(field)<=tolerance,
                       "Psi cleanup violates native Q2 AMR constraints");
}

// This predicate is collective and checks ALL cells, including neighbors of
// changed shared/master DOFs.  An uncertified polynomial is never called pure.
inline bool geometryValid(Mesh& mesh, const NumericVector& field,
                           const PsiResult& result, const PsiOptions& options) {
  const unsigned first=mesh._elementOffset[mesh.processor_id()];
  const unsigned last=mesh._elementOffset[mesh.processor_id()+1];
  const int background=result.processedPhase==1 ? -1 : 1;
  bool valid=true;
  try {
    for(unsigned id:result.protectedOwnedDofs)
      valid=valid && std::isfinite(field(id)) && field(id)==(*result.beforeEdit)(id);
    for(unsigned e=first;e<last;++e) {
      const unsigned k=e-first;
      const auto current=elementValues(mesh,e,field);
      const auto original=elementValues(mesh,e,*result.beforeEdit);
      for(double value:current) valid=valid && std::isfinite(value);
      if(result.protectedLocalElements[k]) {
        valid=valid && current==original;
      } else {
        // A selected cell must be strictly in the background phase.  A
        // nonselected cell allowed to change was already in that phase.
        valid=valid && precisePhase(mesh,e,field,options.certificationDepth)==background;
      }
    }
  } catch(const std::exception&) { valid=false; }
  return enriched_reinit::ReinitAllValid(valid ? 1 : 0);
}

inline void profile(Mesh& mesh, NumericVector& field, PsiResult& result,
                      const PsiOptions& options, bool afterReinitialization=false) {
  const unsigned dim=mesh.GetDimension();
  const unsigned first=mesh._elementOffset[mesh.processor_id()];
  const unsigned last=mesh._elementOffset[mesh.processor_id()+1];
  double localShift=0., localGradient=0., localDistanceError=0.;
  bool valid=true;
  result.affectedLocalElements.assign(last-first,0);
  try {
    for(unsigned e=first;e<last;++e) {
      const auto current=elementValues(mesh,e,field);
      const auto original=elementValues(mesh,e,*result.beforeEdit);
      if(current==original) continue;
      result.affectedLocalElements[e-first]=1;
      const unsigned count=current.size();
      std::vector<std::vector<double>> coordinates(dim,std::vector<double>(count));
      for(unsigned i=0;i<count;++i) {
        const unsigned id=mesh.GetSolutionDof(i,e,2);
        for(unsigned d=0;d<dim;++d) coordinates[d][i]=(*mesh._topology->_Sol[d])(id);
      }
      const elem_type* fe=mesh._finiteElement[mesh.GetElementType(e)][2];
      std::vector<double> shape,gradient;
      double measure=0., maximumChange=0.;
      for(unsigned i=0;i<count;++i) maximumChange=std::max(maximumChange,std::abs(current[i]-original[i]));
      for(unsigned point=0;point<fe->GetGaussPointNumber();++point) {
        double weight=0.;
        fe->Jacobian(coordinates,point,weight,shape,gradient);
        q::require(weight>0. && std::isfinite(weight) && gradient.size()==count*dim,
                    "Invalid geometry in Psi cleanup profile check");
        for(double value:gradient)
          q::require(std::isfinite(value),"Nonfinite gradient in Psi cleanup profile check");
        measure+=weight;
        double oldNorm=0., differenceNorm=0., newNorm=0.;
        for(unsigned d=0;d<dim;++d) {
          double oldDerivative=0., difference=0.;
          for(unsigned i=0;i<count;++i) {
            oldDerivative+=original[i]*gradient[i*dim+d];
            difference+=(current[i]-original[i])*gradient[i*dim+d];
          }
          oldNorm+=oldDerivative*oldDerivative;
          differenceNorm+=difference*difference;
          newNorm+=(oldDerivative+difference)*(oldDerivative+difference);
        }
        q::require(std::isfinite(oldNorm) && std::isfinite(differenceNorm) && std::isfinite(newNorm),
                    "Nonfinite Psi cleanup gradient norm");
        localGradient=std::max(localGradient,std::sqrt(differenceNorm)/std::max(1.,std::sqrt(oldNorm)));
        localDistanceError=std::max(localDistanceError,std::abs(std::sqrt(newNorm)-1.));
      }
      q::require(measure>0. && std::isfinite(measure),"Invalid cell volume in Psi cleanup");
      q::require(std::isfinite(maximumChange),"Nonfinite Psi cleanup profile change");
      const double length=std::max(std::pow(measure,1./dim),options.referenceLength);
      localShift=std::max(localShift,maximumChange/length);
    }
  } catch(const std::exception&) { valid=false; }
  q::collectiveRequire(valid,"Psi cleanup profile evaluation failed");
  result.maximumShiftOverH=q::globalMax(localShift);
  result.maximumRelativeGradientChange=q::globalMax(localGradient);
  result.maximumDistanceGradientError=q::globalMax(localDistanceError);
  result.needsReinitialization=
      (!afterReinitialization && result.usedLinearFallback) ||
      result.maximumShiftOverH>options.maximumShiftOverH ||
      (afterReinitialization ?
       result.maximumDistanceGradientError>options.maximumDistanceGradientError :
       result.maximumRelativeGradientChange>options.maximumRelativeGradientChange);
}

template<unsigned Dim>
inline PsiResult cleanup(MultiLevelSolution& sol, const std::string& name,
                        unsigned level, const std::vector<unsigned char>& removal,
                        const PsiOptions& options, const char* stage) {
  Mesh& mesh=*sol.GetMultilevelMesh()->GetLevel(level);
  NumericVector& psi=*sol.GetLevel(level)->_Sol[sol.GetIndex(name.c_str())];
  const q::Layout l2(mesh,2), l1(mesh,0);
  const unsigned first=mesh._elementOffset[mesh.processor_id()];
  const unsigned last=mesh._elementOffset[mesh.processor_id()+1];
  q::collectiveRequire(sol.GetSolutionType(name.c_str())==2 && removal.size()==last-first,
                       "Psi cleanup needs Q2 and one removal flag per owned fine element");
  bool valid=options.certificationDepth>0 &&
      std::isfinite(options.referenceLength) && options.referenceLength>=0. &&
      std::isfinite(options.maximumAmplitudeOverH) && options.maximumAmplitudeOverH>0. &&
      std::isfinite(options.maximumShiftOverH) && options.maximumShiftOverH>0. &&
      std::isfinite(options.maximumRelativeGradientChange) && options.maximumRelativeGradientChange>0. &&
      std::isfinite(options.maximumDistanceGradientError) && options.maximumDistanceGradientError>0. &&
      std::isfinite(options.conformityRelativeTolerance) && options.conformityRelativeTolerance>0.;
  unsigned long long counts[2]={0,0}, totals[2]={0,0};
  for(unsigned e=first;e<last;++e) {
    const unsigned flag=removal[e-first];
    valid=valid && flag<=2 && mesh.GetElementType(e)==q::ElementTraits<Dim>::geom &&
        mesh.GetElementDofNumber(e,0)==q::ElementTraits<Dim>::nq1 &&
        mesh.GetElementDofNumber(e,2)==q::ElementTraits<Dim>::nq2;
    if(flag==1 || flag==2) ++counts[flag-1];
  }
  q::collectiveRequire(valid,"Invalid Psi cleanup options, removal flag or tensor Q2 layout");
  MPI_Allreduce(counts,totals,2,MPI_UNSIGNED_LONG_LONG,MPI_SUM,PETSC_COMM_WORLD);
  PsiResult result;
  if(!totals[0] && !totals[1]) return result;
  result.processedPhase=totals[0] ? 1U : 2U;
  result.pendingOppositePhase=totals[0] && totals[1];
  const int background=result.processedPhase==1 ? -1 : 1;
  result.beforeEdit=copyField(psi);
  result.removedLocalElements.assign(last-first,0);
  result.protectedLocalElements.assign(last-first,0);
  result.originalElementPhase.resize(last-first);
  const q::Constraints constraints2(l2), constraints1(l1);
  q::VecOwner protectedRows,protectedMasters,protectedAll;
  zeroVector(protectedRows.v,constraints2);
  zeroVector(protectedMasters.v,constraints2);
  zeroVector(protectedAll.v,constraints2);
  double localPositiveBound=0., localScale=0.;
  double localMinH=std::numeric_limits<double>::infinity();
  unsigned long long localRemoved=0;
  try {
    for(unsigned e=first;e<last;++e) {
      const unsigned k=e-first;
      const auto values=elementValues(mesh,e,psi);
      const CutFemLevelSetData data(static_cast<GeomElType>(mesh.GetElementType(e)),values,
                                     options.certificationDepth,CutFemLevelSetData::Detection::Precise);
      const int phase=data.GetPrecisePhase();
      result.originalElementPhase[k]=phase;
      const bool selected=removal[k]==result.processedPhase && phase!=background;
      result.removedLocalElements[k]=selected;
      // Any nonselected cell which might contain the removed phase is fixed.
      const bool protect=!selected && phase!=background;
      result.protectedLocalElements[k]=protect;
      if(protect) for(unsigned i=0;i<values.size();++i) addFlag(protectedRows.v,mesh.GetSolutionDof(i,e,2));
      if(!selected) continue;
      ++localRemoved;
      const auto bounds=data.GetBounds();
      localPositiveBound=std::max(localPositiveBound,static_cast<double>(background<0 ? bounds[1] : -bounds[0]));
      for(double value:values) localScale=std::max(localScale,std::abs(value));
      std::vector<std::vector<double>> coordinates(Dim,std::vector<double>(values.size()));
      for(unsigned i=0;i<values.size();++i) {
        const unsigned id=mesh.GetSolutionDof(i,e,2);
        for(unsigned d=0;d<Dim;++d) coordinates[d][i]=(*mesh._topology->_Sol[d])(id);
      }
      const elem_type* fe=mesh._finiteElement[mesh.GetElementType(e)][2];
      std::vector<double> shape,gradient;
      double measure=0.;
      for(unsigned point=0;point<fe->GetGaussPointNumber();++point) {
        double weight=0.; fe->Jacobian(coordinates,point,weight,shape,gradient);
        q::require(weight>0. && std::isfinite(weight),"Invalid Psi cleanup cell Jacobian");
        measure+=weight;
      }
      q::require(measure>0. && std::isfinite(measure),"Invalid Psi cleanup cell volume");
      localMinH=std::min(localMinH,std::pow(measure,1./Dim));
    }
  } catch(const std::exception&) { valid=false; }
  q::collectiveRequire(valid,"Psi cleanup original geometry evaluation failed");
  result.removedCells=q::globalSum(localRemoved);
  q::collectiveRequire(result.removedCells>0,"Selected Psi cleanup phase is already absent");
  q::finishAssembly(protectedRows.v);
  markMasters(constraints2,protectedRows.v,protectedMasters.v);
  PetscCallAbort(PETSC_COMM_WORLD,VecCopy(protectedRows.v,protectedAll.v));
  PetscCallAbort(PETSC_COMM_WORLD,VecAXPY(protectedAll.v,1.,protectedMasters.v));
  auto protectedField=NumericVector::build(); protectedField->init(psi);
  q::fromPetsc(protectedAll.v,*protectedField,l2);
  for(unsigned id=l2.first;id<l2.last;++id)
    if((*protectedField)(id)>0.) result.protectedOwnedDofs.push_back(id);

  // A Q2 protected master may lie outside the protected cut cell.  Zero every
  // Q1 master contributing to that Q2 value, then apply the native Q1 map.
  const auto transfer=q::transfer<Dim>(mesh);
  q::VecOwner forbiddenRows,wantedRows,forbiddenMasters,wantedMasters,maskMasters,maskValues;
  zeroVector(forbiddenRows.v,constraints1); zeroVector(wantedRows.v,constraints1);
  zeroVector(forbiddenMasters.v,constraints1); zeroVector(wantedMasters.v,constraints1);
  zeroVector(maskMasters.v,constraints1); zeroVector(maskValues.v,constraints1);
  for(unsigned e=first;e<last;++e) {
    if(result.removedLocalElements[e-first])
      for(unsigned j=0;j<q::ElementTraits<Dim>::nq1;++j) addFlag(wantedRows.v,mesh.GetSolutionDof(j,e,0));
    for(unsigned i=0;i<q::ElementTraits<Dim>::nq2;++i) {
      if((*protectedField)(mesh.GetSolutionDof(i,e,2))<=0.) continue;
      for(unsigned j=0;j<q::ElementTraits<Dim>::nq1;++j)
        if(transfer[i][j]!=0.) addFlag(forbiddenRows.v,mesh.GetSolutionDof(j,e,0));
    }
  }
  q::finishAssembly(forbiddenRows.v); q::finishAssembly(wantedRows.v);
  markMasters(constraints1,forbiddenRows.v,forbiddenMasters.v);
  markMasters(constraints1,wantedRows.v,wantedMasters.v);
  const PetscScalar *wanted=nullptr,*forbidden=nullptr;
  PetscScalar* mask=nullptr;
  PetscCallAbort(PETSC_COMM_WORLD,VecGetArrayRead(wantedMasters.v,&wanted));
  PetscCallAbort(PETSC_COMM_WORLD,VecGetArrayRead(forbiddenMasters.v,&forbidden));
  PetscCallAbort(PETSC_COMM_WORLD,VecGetArray(maskMasters.v,&mask));
  for(unsigned id=l1.first;id<l1.last;++id)
    mask[id-l1.first]=PetscRealPart(wanted[id-l1.first])>0. && PetscRealPart(forbidden[id-l1.first])<=0. ? 1. : 0.;
  PetscCallAbort(PETSC_COMM_WORLD,VecRestoreArray(maskMasters.v,&mask));
  PetscCallAbort(PETSC_COMM_WORLD,VecRestoreArrayRead(forbiddenMasters.v,&forbidden));
  PetscCallAbort(PETSC_COMM_WORLD,VecRestoreArrayRead(wantedMasters.v,&wanted));
  PetscCallAbort(PETSC_COMM_WORLD,MatMult(constraints1.P.v,maskMasters.v,maskValues.v));
  Solution temporary(&mesh);
  temporary.AddSolution("UnsupportedCleanupMask",LAGRANGE,FIRST,0,false);
  temporary.ResizeSolutionVector("UnsupportedCleanupMask");
  NumericVector& b=*temporary._Sol[temporary.GetIndex("UnsupportedCleanupMask")];
  q::fromPetsc(maskValues.v,b,l1);
  auto eta=NumericVector::build(); eta->init(psi);
  auto linearEta=NumericVector::build(); linearEta->init(psi);
  std::vector<double> values(l2.last-l2.first,std::numeric_limits<double>::quiet_NaN());
  std::vector<double> linearValues(l2.last-l2.first,std::numeric_limits<double>::quiet_NaN());
  valid=true;
  bool linearNonnegative=true;
  for(unsigned e=first;e<last;++e) {
    double corner[q::ElementTraits<Dim>::nq1];
    for(unsigned j=0;j<q::ElementTraits<Dim>::nq1;++j) corner[j]=b(mesh.GetSolutionDof(j,e,0));
    for(unsigned i=0;i<q::ElementTraits<Dim>::nq2;++i) {
      const unsigned id=mesh.GetSolutionDof(i,e,2);
      if(id<l2.first || id>=l2.last) continue;
      double value=0.;
      for(unsigned j=0;j<q::ElementTraits<Dim>::nq1;++j) value+=transfer[i][j]*corner[j];
      valid=valid && std::isfinite(value) && value>=-1.e-13 && value<=1.+1.e-13;
      linearNonnegative=linearNonnegative && value>=0.;
      if(std::isfinite(linearValues[id-l2.first])) valid=valid && std::abs(linearValues[id-l2.first]-value)<1.e-12;
      else linearValues[id-l2.first]=value;
      value*=value;
      if(std::isfinite(values[id-l2.first])) valid=valid && std::abs(values[id-l2.first]-value)<1.e-12;
      else values[id-l2.first]=value;
    }
  }
  for(unsigned id=l2.first;id<l2.last;++id) {
    valid=valid && std::isfinite(values[id-l2.first]);
    eta->set(id,std::isfinite(values[id-l2.first]) ? values[id-l2.first] : 0.);
    linearEta->set(id,std::isfinite(linearValues[id-l2.first]) ? linearValues[id-l2.first] : 0.);
  }
  eta->close();
  linearEta->close();
  // Check every incident element, including remote-owned shared nodes.  An
  // owner-only agreement check would miss a partition/AMR transfer mismatch.
  for(unsigned e=first;e<last;++e) {
    for(unsigned i=0;i<q::ElementTraits<Dim>::nq2;++i) {
      double value=0.;
      for(unsigned j=0;j<q::ElementTraits<Dim>::nq1;++j)
        value+=transfer[i][j]*b(mesh.GetSolutionDof(j,e,0));
      const unsigned id=mesh.GetSolutionDof(i,e,2);
      valid=valid && std::abs((*linearEta)(id)-value)<1.e-12 &&
                     std::abs((*eta)(id)-value*value)<1.e-12;
    }
  }
  for(unsigned id:result.protectedOwnedDofs) valid=valid && (*eta)(id)==0. && (*linearEta)(id)==0.;
  q::collectiveRequire(valid,"Cannot construct a conforming Psi cleanup mask with fixed supported DOFs");
  q::collectiveRequire(constraints2.defect(*eta)<1.e-11,"Squared Q1 cleanup mask violates Q2 AMR constraints");
  q::collectiveRequire(constraints2.defect(*linearEta)<1.e-11,"Linear Q1 cleanup mask violates Q2 AMR constraints");
  linearNonnegative=enriched_reinit::ReinitAllValid(linearNonnegative ? 1 : 0);
  std::vector<unsigned char> slave(l2.last-l2.first,0);
  for(PetscInt id:constraints2.slaves) slave[static_cast<unsigned>(id)-l2.first]=1;
  valid=true;
  for(unsigned e=first;e<last;++e) if(result.removedLocalElements[e-first]) {
    bool movable=false;
    for(unsigned i=0;i<q::ElementTraits<Dim>::nq2;++i) {
      const unsigned id=mesh.GetSolutionDof(i,e,2);
      movable=movable || (*eta)(id)>0. || (*linearEta)(id)>0.;
      if((*eta)(id)==0. && (*linearEta)(id)==0. && background*psi(id)<=0.) valid=false;
    }
    valid=valid && movable;
  }
  q::collectiveRequire(valid,
      "Psi cleanup infeasible: a fixed zero/opposite-sign DOF or fully protected cell prevents strict phase removal");
  double minH=0.;
  MPI_Allreduce(&localMinH,&minH,1,MPI_DOUBLE,MPI_MIN,PETSC_COMM_WORLD);
  minH=std::max(minH,options.referenceLength);
  const double scale=std::max(q::globalMax(localScale),minH);
  const double margin=256.*std::numeric_limits<double>::epsilon()*scale;
  const double limit=options.maximumAmplitudeOverH*minH;
  const double initialAmplitude=std::min(limit,std::max(q::globalMax(localPositiveBound)+margin,margin));
  double amplitude=initialAmplitude;
  q::collectiveRequire(std::isfinite(limit) && limit>0. && std::isfinite(amplitude) && amplitude>0.,
                       "Invalid Psi cleanup amplitude scale");
  bool accepted=false;
  try {
    // If a fixed negative vertex is extremely close to zero, a squared mask
    // can require a huge amplitude because it also preserves the derivative
    // there.  A linear mask preserves the value, can remove the phase with a
    // bounded amplitude, and always requests the existing local redistancing.
    for(unsigned maskChoice=0;maskChoice<(linearNonnegative ? 2U : 1U) && !accepted;++maskChoice) {
      NumericVector& correction=maskChoice==0 ? *eta : *linearEta;
      amplitude=initialAmplitude;
      while(true) {
        ++result.amplitudeTrials;
        bool finite=true;
        for(unsigned id=l2.first;id<l2.last;++id) {
          const double value=(*result.beforeEdit)(id)+background*amplitude*correction(id);
          finite=finite && std::isfinite(value);
          psi.set(id,value);
        }
        psi.close();
        q::collectiveRequire(finite,"Nonfinite Psi cleanup trial");
        enforceConstraints(psi,constraints2,result,options);
        if(geometryValid(mesh,psi,result,options)) {
          accepted=true;
          result.usedLinearFallback=maskChoice!=0;
          for(unsigned id=l2.first;id<l2.last;++id)
            if(correction(id)>0. && !slave[id-l2.first]) result.editableIndependentDofs.push_back(id);
          break;
        }
        if(amplitude>=limit) break;
        amplitude=std::min(limit,2.*amplitude);
      }
    }
    q::collectiveRequire(accepted,
        "Psi cleanup could not certify phase removal within the configured amplitude/mesh-size bound; original Psi restored");
    result.amplitude=amplitude;
    result.changed=true;
    unsigned long long localChanged=0;
    for(unsigned id=l2.first;id<l2.last;++id) if(psi(id)!=(*result.beforeEdit)(id)) ++localChanged;
    result.changedDofs=q::globalSum(localChanged);
    profile(mesh,psi,result,options);
  } catch(...) {
    psi=*result.beforeEdit; psi.close(); throw;
  }
  if(mesh.processor_id()==0) {
    const auto flags=std::cout.flags(); const auto precision=std::cout.precision();
    std::cout<<std::scientific<<std::setprecision(12)
        <<"PSI CLEANUP: stage="<<stage<<", phase="<<result.processedPhase
        <<", cells="<<result.removedCells<<", changed_dofs="<<result.changedDofs
        <<", amplitude="<<result.amplitude<<", trials="<<result.amplitudeTrials
        <<", max_shift_over_h="<<result.maximumShiftOverH
        <<", max_relative_gradient_change="<<result.maximumRelativeGradientChange
        <<", linear_fallback="<<result.usedLinearFallback
        <<", local_reinit_needed="<<result.needsReinitialization<<std::endl;
    std::cout.flags(flags); std::cout.precision(precision);
  }
  return result;
}
} // namespace detail

inline PsiResult CleanupUnsupportedPhasePsi(MultiLevelSolution& sol,
    const std::string& psiName, unsigned level,
    const std::vector<unsigned char>& localRemovalPhase,
    const PsiOptions& options=PsiOptions(), const char* stage="UNSUPPORTED_COMPONENT") {
  const unsigned dim=sol.GetMultilevelMesh()->GetLevel(level)->GetDimension();
  q::collectiveRequire(dim==2 || dim==3,"Psi cleanup supports quadrilateral/hexahedral meshes");
  if(dim==2) return detail::cleanup<2>(sol,psiName,level,localRemovalPhase,options,stage);
  return detail::cleanup<3>(sol,psiName,level,localRemovalPhase,options,stage);
}

inline void ValidatePsiCleanup(MultiLevelSolution& sol, const std::string& psiName,
    unsigned level, const PsiResult& result, const PsiOptions& options=PsiOptions()) {
  if(!result.changed) return;
  Mesh& mesh=*sol.GetMultilevelMesh()->GetLevel(level);
  NumericVector& field=*sol.GetLevel(level)->_Sol[sol.GetIndex(psiName.c_str())];
  q::collectiveRequire(detail::geometryValid(mesh,field,result,options),
                       "Final Psi cleanup geometry or protected DOF check failed");
}

// Distance to an empty interface is undefined.  A globally certified uniform
// phase needs no immediate redistancing; preserve the accepted finite field.
inline void AcceptSinglePhaseWithoutReinitialization(MultiLevelSolution& sol,
    const std::string& psiName, unsigned level, PsiResult& result,
    const PsiOptions& options=PsiOptions()) {
  if(!result.changed) return;
  Mesh& mesh=*sol.GetMultilevelMesh()->GetLevel(level);
  NumericVector& field=*sol.GetLevel(level)->_Sol[sol.GetIndex(psiName.c_str())];
  const unsigned first=mesh._elementOffset[mesh.processor_id()];
  const unsigned last=mesh._elementOffset[mesh.processor_id()+1];
  const int background=result.processedPhase==1 ? -1 : 1;
  bool pure=true;
  try {
    for(unsigned e=first;e<last;++e)
      pure=pure && detail::precisePhase(mesh,e,field,options.certificationDepth)==background;
  } catch(const std::exception&) { pure=false; }
  q::collectiveRequire(pure,"Cannot skip Psi redistancing: a global uniform remaining phase was not certified");
  ValidatePsiCleanup(sol,psiName,level,result,options);
  result.needsReinitialization=false;
}

// The callback may use the existing global reinitializer.  Only values of the
// editable independent DOFs are committed; all other values are restored, then
// native constraints are applied and every affected cell is certified again.
// Failure restores the accepted pre-reinitialization cleanup field.
inline void CommitLocalPsiReinitialization(MultiLevelSolution& sol,
    const std::string& psiName, unsigned level, PsiResult& result,
    const std::function<void()>& reinitialize, const PsiOptions& options=PsiOptions()) {
  if(!result.changed || !result.needsReinitialization) return;
  q::collectiveRequire(static_cast<bool>(reinitialize),"Psi cleanup requires a local reinitialization callback");
  Mesh& mesh=*sol.GetMultilevelMesh()->GetLevel(level);
  NumericVector& field=*sol.GetLevel(level)->_Sol[sol.GetIndex(psiName.c_str())];
  auto edited=detail::copyField(field);
  try {
    reinitialize();
    std::vector<double> replacement(result.editableIndependentDofs.size());
    bool finite=true;
    for(unsigned j=0;j<replacement.size();++j) {
      replacement[j]=field(result.editableIndependentDofs[j]);
      finite=finite && std::isfinite(replacement[j]);
    }
    q::collectiveRequire(finite,"Nonfinite local Psi reinitialization result");
    field=*edited;
    for(unsigned j=0;j<replacement.size();++j) field.set(result.editableIndependentDofs[j],replacement[j]);
    field.close();
    const q::Layout layout(mesh,2);
    const q::Constraints constraints(layout);
    detail::enforceConstraints(field,constraints,result,options);
    ValidatePsiCleanup(sol,psiName,level,result,options);
    detail::profile(mesh,field,result,options,true);
    q::collectiveRequire(!result.needsReinitialization,
                         "Local Psi reinitialization failed the configured profile-quality limits");
  } catch(...) {
    field=*edited; field.close(); throw;
  }
}
} // namespace unsupported_phase_cleanup
