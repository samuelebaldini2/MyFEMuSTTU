#pragma once

#include "UnsupportedPhaseCleanup.hpp"
#include "UnsupportedPhasePsiCleanup.hpp"
#include "utils/TwoPhaseColorFunction.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>

namespace unsupported_phase_cleanup {

struct DriverOptions {
  // Fraction of the largest coarse cell INSIDE the selected component.
  // Used only when Options::maxComponentVolume == 0.
  double maximumCoarseCellFraction = 0.25;
  // Zero disables this optional cap. It never disables event accounting.
  double maximumCumulativePhaseFraction = 0.;
  bool alwaysReinitialize = false;
};

struct CleanupState {
  bool initialized = false;
  std::array<double,2> initialVolume = {{0.,0.}};
  // Gross physical removal from each phase, not its net volume change.
  std::array<double,2> removedVolume = {{0.,0.}};
};

struct CleanupEvent {
  unsigned phase = 0;
  std::size_t components = 0;
  double expectedRemoval = 0., actualRemoval = 0.;
  std::array<double,2> reinitializationChange = {{0.,0.}};
  std::array<double,2> volume = {{0.,0.}}, cumulativeRemoval = {{0.,0.}};
  double amplitude = 0., maximumShiftOverH = 0., maximumGradientChange = 0.;
  double maximumDistanceGradientError = 0.;
  bool reinitialized = false;
  bool usedLinearFallback = false;
};

struct FinalizationReport {
  FEMReport support;
  std::vector<CleanupEvent> events;
};

namespace driver_detail {

inline void RefreshGeometry(femus::MultiLevelSolution& sol,
    const FEMParameters& p, const std::function<void()>& invalidate) {
  invalidate();
  UpdateColorFunction(sol,p.psiName,p.colorName);
  if(p.levelC<p.levelF) RestrictPWDCField(sol,p.colorName,p.levelC,p.levelF);
}

inline std::size_t ActivePhaseCells(const Analysis& a) {
  std::size_t count=0;
  for(const CellSummary& cell:a.cells)
    for(unsigned s=0;s<2;++s) if(cell.present[s]) ++count;
  return count;
}

inline bool SinglePurePhase(const Analysis& a) {
  unsigned phases=0;
  for(const CellSummary& cell:a.cells) {
    if(detail::IsCut(cell.categoricalC)) return false;
    phases |= cell.categoricalC>0.9 ? 1u : 2u;
  }
  return phases==1u || phases==2u;
}

inline double VolumeTolerance(double total, double removed) {
  // Cancellation in two globally integrated volumes limits tiny-event accuracy.
  return 1024.*std::numeric_limits<double>::epsilon()*std::abs(total)+
         1.e-8*std::abs(removed);
}

inline void CheckAllowances(const FEMReport& report, const Options& options,
    const DriverOptions& driver, const CleanupState& state, unsigned selectedPhase=2u) {
  std::map<Id,double> cellVolume;
  if(options.maxComponentVolume==0. && !report.decision.removals.empty())
    for(const CellSummary& cell:report.analysis.cells) cellVolume[cell.id]=cell.volume;
  for(const Removal& removal:report.decision.removals) {
    if(selectedPhase<2u && removal.phase!=selectedPhase) continue;
    double referenceVolume=0.;
    if(options.maxComponentVolume==0.)
      for(Id id:removal.cells) referenceVolume=std::max(referenceVolume,cellVolume.at(id));
    const double limit=options.maxComponentVolume>0. ? options.maxComponentVolume :
        driver.maximumCoarseCellFraction*referenceVolume;
    if(!std::isfinite(limit) || limit<=0.)
      throw std::runtime_error("Invalid physical removal-volume allowance");
    if(removal.volume>limit) {
      std::ostringstream message;
      message<<std::setprecision(17)<<"Phase "<<removal.phase+1<<" component "
          <<removal.component<<" failed support ("<<RejectionReasons(removal.reasons)
          <<"), but volume "<<removal.volume<<" exceeds removal allowance "<<limit
          <<". Geometry was not accepted; increase the explicit removal allowance "
          <<"only if deleting that physical component is intended.";
      throw std::runtime_error(message.str());
    }
  }
  if(driver.maximumCumulativePhaseFraction>0.) {
    for(unsigned s=0;s<2;++s) {
      const double maximum=driver.maximumCumulativePhaseFraction*state.initialVolume[s];
      const double proposed=state.removedVolume[s]+
          ((selectedPhase==2u || s==selectedPhase) ? report.decision.proposedRemovalVolume[s] : 0.);
      const double tolerance=VolumeTolerance(state.initialVolume[0]+state.initialVolume[1],maximum);
      if(proposed>maximum+tolerance) {
        std::ostringstream message;
        message<<"Phase "<<s+1<<" cleanup would exceed its cumulative removal allowance. "
            <<"The failed component cannot be retained by relaxing the support test.";
        throw std::runtime_error(message.str());
      }
    }
  }
}

} // namespace driver_detail

// Finalize the geometry BEFORE it is copied into the flow problem. The caller's
// reinitializer must build markers from the currently edited Psi. This function
// commits only its allowed local DOFs through CommitLocalPsiReinitialization.
// A failed multi-phase cleanup rolls back the entire call, including C and the
// in-memory removal ledger. No arbitrary iteration/DOF/component-size cap is used.
inline FinalizationReport FinalizeFEMGeometry(femus::MultiLevelSolution& sol,
    const FEMParameters& parameters, const Options& options,
    const PsiOptions& psiOptions, const DriverOptions& driver,
    CleanupState& state, const VolumeRuleFunction& cutRule,
    const Projection& projection, const std::function<void()>& invalidate,
    const std::function<void()>& reinitialize, const char* stage) {
  if(!invalidate || !reinitialize ||
     !std::isfinite(driver.maximumCoarseCellFraction) || driver.maximumCoarseCellFraction<=0. ||
     !std::isfinite(driver.maximumCumulativePhaseFraction) ||
     driver.maximumCumulativePhaseFraction<0. || driver.maximumCumulativePhaseFraction>1.)
    throw std::invalid_argument("Invalid unsupported-phase finalization options");
  driver_detail::RefreshGeometry(sol,parameters,invalidate);
  FinalizationReport result;
  result.support=AnalyzeFEM(sol,parameters,options,cutRule,projection);
  CleanupState next=state;
  if(!next.initialized) {
    next.initialized=true;
    next.initialVolume=result.support.globalPhaseVolume;
  }
  auto& field=*sol.GetSolutionLevel(parameters.levelF)->_Sol[sol.GetIndex(parameters.psiName.c_str())];
  std::unique_ptr<femus::NumericVector> before;
  if(!result.support.decision.removals.empty()) before=detail::copyField(field);
  try {
    while(!result.support.decision.removals.empty()) {
      // Edit one material at a time; then recompute BOTH support graphs.
      const unsigned phase=result.support.decision.removals.front().phase;
      driver_detail::CheckAllowances(result.support,options,driver,next,phase);
      std::vector<unsigned char> removal=result.support.localRemovalPhase;
      for(unsigned char& selected:removal) if(selected!=phase+1u) selected=0;
      CleanupEvent event;
      event.phase=phase+1u;
      for(const Removal& selected:result.support.decision.removals) if(selected.phase==phase) {
        ++event.components;
        event.expectedRemoval+=selected.volume;
        if(sol.GetMultilevelMesh()->GetLevel(parameters.levelF)->processor_id()==0)
          std::cout<<"PHASE CLEANUP candidate: phase="<<phase+1u
              <<", component="<<selected.component<<", cells="<<selected.cells.size()
              <<", volume="<<std::setprecision(17)<<selected.volume
              <<", reasons="<<RejectionReasons(selected.reasons)<<std::endl;
      }
      const auto previousVolume=result.support.globalPhaseVolume;
      const std::size_t previousActive=driver_detail::ActivePhaseCells(result.support.analysis);
      PsiResult edit=CleanupUnsupportedPhasePsi(sol,parameters.psiName,parameters.levelF,
                                               removal,psiOptions,stage);
      if(!edit.changed || edit.processedPhase!=phase+1u)
        throw std::runtime_error("Selected unsupported phase was not removed");
      driver_detail::RefreshGeometry(sol,parameters,invalidate);
      FEMReport edited=AnalyzeFEM(sol,parameters,options,cutRule,projection);
      const auto editedVolume=edited.globalPhaseVolume;
      event.actualRemoval=previousVolume[phase]-editedVolume[phase];
      const double total=previousVolume[0]+previousVolume[1];
      const double tolerance=driver_detail::VolumeTolerance(total,event.expectedRemoval);
      if(event.actualRemoval < -tolerance ||
         std::abs(event.actualRemoval-event.expectedRemoval)>tolerance ||
         std::abs((editedVolume[0]+editedVolume[1])-total)>tolerance)
        throw std::runtime_error("Cleanup volume change does not match the selected component volume");
      if(event.actualRemoval<0.) event.actualRemoval=0.; // roundoff only, checked above
      edit.needsReinitialization=edit.needsReinitialization || driver.alwaysReinitialize;
      if(edit.needsReinitialization) {
        if(driver_detail::SinglePurePhase(edited.analysis)) {
          AcceptSinglePhaseWithoutReinitialization(sol,parameters.psiName,
                                                   parameters.levelF,edit,psiOptions);
        } else {
          CommitLocalPsiReinitialization(sol,parameters.psiName,parameters.levelF,
                                         edit,reinitialize,psiOptions);
          event.reinitialized=true;
        }
      }
      ValidatePsiCleanup(sol,parameters.psiName,parameters.levelF,edit,psiOptions);
      if(event.reinitialized) {
        driver_detail::RefreshGeometry(sol,parameters,invalidate);
        result.support=AnalyzeFEM(sol,parameters,options,cutRule,projection);
      } else result.support=std::move(edited);
      if(driver_detail::ActivePhaseCells(result.support.analysis)>=previousActive)
        throw std::runtime_error("Cleanup failed to reduce the number of active phase cells");
      event.volume=result.support.globalPhaseVolume;
      for(unsigned s=0;s<2;++s)
        event.reinitializationChange[s]=event.volume[s]-editedVolume[s];
      // Reinitialization commits only pure-cell editable DOFs; the retained
      // interface polynomials are fixed, so it must not introduce volume drift.
      if(std::abs(event.reinitializationChange[0])>tolerance ||
         std::abs(event.reinitializationChange[1])>tolerance)
        throw std::runtime_error("Local cleanup reinitialization changed retained phase volume");
      next.removedVolume[phase]+=event.actualRemoval;
      event.cumulativeRemoval=next.removedVolume;
      event.amplitude=edit.amplitude;
      event.maximumShiftOverH=edit.maximumShiftOverH;
      event.maximumGradientChange=edit.maximumRelativeGradientChange;
      event.maximumDistanceGradientError=edit.maximumDistanceGradientError;
      event.usedLinearFallback=edit.usedLinearFallback;
      result.events.push_back(event);
    }
    // Check actual cumulative deletion too, after the globally measured updates.
    driver_detail::CheckAllowances(result.support,options,driver,next);
  } catch(...) {
    if(before) {
      field=*before; field.close();
      driver_detail::RefreshGeometry(sol,parameters,invalidate);
    }
    throw;
  }
  state=next;
  if(sol.GetMultilevelMesh()->GetLevel(parameters.levelF)->processor_id()==0) {
    std::size_t retainedWithoutPureRoot=0;
    double weakestRoot=1.,weakestMean=std::numeric_limits<double>::infinity();
    std::size_t farthest=0;
    for(std::size_t index:result.support.decision.retainedComponents) {
      const PhaseComponent& component=result.support.analysis.components[index];
      if(component.hasPureRoot) continue;
      ++retainedWithoutPureRoot;
      weakestRoot=std::min(weakestRoot,component.bestTheta);
      farthest=std::max(farthest,component.maximumGPDistance);
      for(std::size_t group:component.meanGroups)
        if(!result.support.analysis.meanGroups[group].hasPureBulk)
          weakestMean=std::min(weakestMean,result.support.means.lowerBound[group]);
    }
    std::cout<<"PHASE CLEANUP accepted: stage="<<stage
        <<", old_unrooted_retained="<<retainedWithoutPureRoot
        <<", weakest_root="<<(retainedWithoutPureRoot?weakestRoot:0.)
        <<", max_gp_distance="<<farthest
        <<", weakest_critical_mean="<<(std::isfinite(weakestMean)?weakestMean:0.)
        <<", cumulative_removed_1="<<state.removedVolume[0]
        <<", cumulative_removed_2="<<state.removedVolume[1]<<std::endl;
  }
  return result;
}

inline void InitializeCleanupLedger(const std::string& path, unsigned rank) {
  fem_detail::LocalStage("ledger initialization",[&](){
    if(rank) return;
    std::ofstream out(path,std::ios::trunc);
    out<<"# Physical integration measure; the existing planar diagnostic is unchanged.\n"
       <<"# step time phase components expected_removed actual_removed reinit_dV1 reinit_dV2 "
       <<"V1 V2 cumulative_removed_1 cumulative_removed_2 amplitude max_shift_over_h "
       <<"max_relative_gradient_change max_distance_gradient_error used_reinit linear_fallback\n";
    out.flush();
    if(!out) throw std::runtime_error("Cannot initialize "+path);
  });
}

inline void AppendCleanupLedger(const std::string& path, unsigned rank,
    unsigned step, double time, const FinalizationReport& report,
    const CleanupState& state) {
  fem_detail::LocalStage("ledger append",[&](){
    if(rank) return;
    std::ofstream out(path,std::ios::app);
    out<<std::scientific<<std::setprecision(17);
    std::vector<CleanupEvent> rows=report.events;
    if(rows.empty()) {
      CleanupEvent checked;
      checked.volume=report.support.globalPhaseVolume;
      checked.cumulativeRemoval=state.removedVolume;
      rows.push_back(checked);
    }
    for(const CleanupEvent& event:rows)
      out<<step<<' '<<time<<' '<<event.phase<<' '<<event.components<<' '
         <<event.expectedRemoval<<' '<<event.actualRemoval<<' '
         <<event.reinitializationChange[0]<<' '<<event.reinitializationChange[1]<<' '
         <<event.volume[0]<<' '<<event.volume[1]<<' '
         <<event.cumulativeRemoval[0]<<' '<<event.cumulativeRemoval[1]<<' '
         <<event.amplitude<<' '<<event.maximumShiftOverH<<' '
         <<event.maximumGradientChange<<' '<<event.maximumDistanceGradientError<<' '
         <<event.reinitialized<<' '<<event.usedLinearFallback<<'\n';
    out.flush();
    if(!out) throw std::runtime_error("Cannot append "+path);
  });
}

} // namespace unsupported_phase_cleanup
