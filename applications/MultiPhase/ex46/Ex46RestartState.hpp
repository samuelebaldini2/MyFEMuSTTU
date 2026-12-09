#pragma once

// ex46 runtime controls and application state. The core file format contains
// no FEMuS types; these templates use the actual cleanup/BB state members.
#include "../includeLS/RestartCheckpointCore.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ex46_restart {

struct RuntimeOptions {
  std::string restartFrom;
  std::string checkpointDirectory = "checkpoints";
  bool everySet = false, stopSet = false;
  unsigned every = 0, stopAfter = 0;
};

inline unsigned RuntimeUnsigned(const std::string& value, const std::string& option) {
  try {
    const std::uint64_t parsed = ParseUnsigned(value);
    if(parsed > std::numeric_limits<unsigned>::max())
      throw std::invalid_argument("out of range");
    return static_cast<unsigned>(parsed);
  } catch(const std::exception&) {
    throw std::invalid_argument(option + " requires a nonnegative unsigned integer");
  }
}

inline bool ParseRuntimeOption(int argc, char** argv, int& i, RuntimeOptions& options) {
  const std::string key = argv[i];
  const bool known = key == "--restart" || key == "--checkpoint-dir" ||
                     key == "--checkpoint-every" || key == "--stop-after-step";
  if(!known) {
    if(key.compare(0,12,"--checkpoint") == 0 || key.compare(0,9,"--restart") == 0 ||
       key.compare(0,12,"--stop-after") == 0)
      throw std::invalid_argument("Unknown restart/checkpoint option " + key);
    return false;
  }
  if(i + 1 >= argc) throw std::invalid_argument("Missing value for " + key);
  const std::string value = argv[i+1];
  if(key == "--restart" || key == "--checkpoint-dir") {
    if(value.empty() || value.compare(0,2,"--") == 0)
      throw std::invalid_argument("Expected a nonempty directory for " + key);
    if(key == "--restart") options.restartFrom = value;
    else options.checkpointDirectory = value;
  } else {
    const unsigned parsed = RuntimeUnsigned(value,key);
    if(key == "--checkpoint-every") { options.every = parsed; options.everySet = true; }
    else { options.stopAfter = parsed; options.stopSet = true; }
  }
  ++i;
  return true;
}

inline void SetAttribute(Metadata& metadata, const std::string& key, const std::string& value) {
  metadata.attributes[key] = value;
}
inline void SetUInt(Metadata& metadata, const std::string& key, std::uint64_t value) {
  SetAttribute(metadata,key,FormatUnsigned(value));
}
inline void SetDouble(Metadata& metadata, const std::string& key, double value) {
  SetAttribute(metadata,key,EncodeDouble(value));
}
inline unsigned GetUInt(const Metadata& metadata, const std::string& key) {
  const std::uint64_t value = ParseUnsigned(RequireAttribute(metadata,key));
  if(value > std::numeric_limits<unsigned>::max())
    throw std::runtime_error("Checkpoint unsigned value is out of range: " + key);
  return static_cast<unsigned>(value);
}
inline double GetDouble(const Metadata& metadata, const std::string& key) {
  return DecodeDouble(RequireAttribute(metadata,key));
}
inline bool GetBool(const Metadata& metadata, const std::string& key) {
  const std::string& value = RequireAttribute(metadata,key);
  if(value != "0" && value != "1")
    throw std::runtime_error("Checkpoint boolean must be zero or one: " + key);
  return value == "1";
}

struct AppState {
  unsigned completedStep = 0;
  double dt = 0., hC = 0., bbHMin = 0.;
  unsigned nPrint = 1, nReinit = 1;
};

namespace state_detail {
inline bool Prefix(const std::string& text, const char* prefix) {
  return text.compare(0,std::char_traits<char>::length(prefix),prefix) == 0;
}
inline void Nonnegative(double value, const char* name) {
  if(!std::isfinite(value) || value < 0.)
    throw std::runtime_error(std::string("Invalid checkpoint ") + name);
}
inline void Finite(double value, const char* name) {
  if(!std::isfinite(value)) throw std::runtime_error(std::string("Invalid checkpoint ") + name);
}
inline void PastTime(double value, double current, const char* name) {
  Nonnegative(value,name);
  const double tolerance = 32.*std::numeric_limits<double>::epsilon()*std::max(1.,std::abs(current));
  if(value > current + tolerance)
    throw std::runtime_error(std::string("Checkpoint history is in the future: ") + name);
}

template<class Cleanup, class BB>
void Validate(const AppState& state, const Cleanup& cleanup, const BB& bb) {
  if(!std::isfinite(state.dt) || state.dt <= 0. || !state.nPrint || !state.nReinit)
    throw std::runtime_error("Invalid checkpoint timestep or output/reinitialization interval");
  Nonnegative(state.hC,"coarse reference length");
  Nonnegative(state.bbHMin,"BB reference length");
  const double time = static_cast<double>(state.completedStep)*state.dt;
  Nonnegative(time,"completed time");
  for(unsigned phase=0; phase<2; ++phase) {
    Nonnegative(cleanup.initialVolume[phase],"initial phase volume");
    Nonnegative(cleanup.removedVolume[phase],"cumulative phase removal");
    if(!cleanup.initialized &&
       (cleanup.initialVolume[phase] != 0. || cleanup.removedVolume[phase] != 0.))
      throw std::runtime_error("Uninitialized cleanup has nonzero checkpoint accounting");
  }
  if(cleanup.initialized && !(cleanup.initialVolume[0] > 0. || cleanup.initialVolume[1] > 0.))
    throw std::runtime_error("Initialized cleanup has no positive initial phase volume");
  if(bb.hasPreviousCall) PastTime(bb.previousCallTime,time,"previous BB call");
  if(bb.hasPreviousTip) {
    if(!bb.hasPreviousCall) throw std::runtime_error("BB tip history has no previous call");
    PastTime(bb.previousTipTime,bb.previousCallTime,"previous BB tip");
    Finite(bb.previousJetTipZ,"previous BB tip position");
  }
  if(bb.hasT0) {
    if(!bb.hasPreviousTip) throw std::runtime_error("BB reference time has no tip history");
    PastTime(bb.t0,time,"BB reference time");
  }
  if(bb.pendingFirstDropSteps) {
    if(!bb.hasPreviousCall) throw std::runtime_error("BB pending droplet has no previous call");
    PastTime(bb.pendingFirstDropTime,time,"pending droplet time");
    Nonnegative(bb.pendingFirstDropRadius,"pending droplet radius");
    Finite(bb.pendingFirstDropVelocity,"pending droplet velocity");
    Finite(bb.pendingFirstDropCa,"pending droplet capillary number");
  }
  if(bb.firstDropletDetected) {
    if(!bb.hasPreviousCall) throw std::runtime_error("BB first droplet has no previous call");
    PastTime(bb.firstDropletTime,time,"first droplet time");
    Nonnegative(bb.firstDropletRadius,"first droplet radius");
    Finite(bb.firstDropletVelocity,"first droplet velocity");
    Finite(bb.firstDropletCa,"first droplet capillary number");
  }
  if(!bb.nextDropletId) throw std::runtime_error("Invalid next BB droplet ID");
  if(!bb.previousDroplets.empty() && !bb.hasPreviousCall)
    throw std::runtime_error("BB tracked droplets have no previous call");
  std::set<unsigned> ids;
  for(const auto& droplet:bb.previousDroplets) {
    if(!droplet.id || droplet.id >= bb.nextDropletId || !ids.insert(droplet.id).second)
      throw std::runtime_error("Invalid or duplicate tracked BB droplet ID");
    Finite(droplet.zCm,"tracked droplet position");
    Finite(droplet.verticalVelocity,"tracked droplet velocity");
  }
}
} // namespace state_detail

// This function owns the complete state.* namespace. Reusing a Metadata
// object cannot leave obsolete droplet entries from an earlier checkpoint.
template<class Cleanup, class BB>
void CaptureApplicationState(Metadata& metadata, const AppState& state,
                             const Cleanup& cleanup, const BB& bb) {
  state_detail::Validate(state,cleanup,bb);
  for(auto it=metadata.attributes.begin(); it!=metadata.attributes.end(); ) {
    if(state_detail::Prefix(it->first,"state.")) it=metadata.attributes.erase(it);
    else ++it;
  }
  SetAttribute(metadata,"state.stage",state.completedStep ? "ordinary-end-step" : "initial");
  SetUInt(metadata,"state.completed-step",state.completedStep);
  SetDouble(metadata,"state.time",static_cast<double>(state.completedStep)*state.dt);
  SetDouble(metadata,"state.dt",state.dt);
  SetDouble(metadata,"state.hC",state.hC);
  SetDouble(metadata,"state.bbHMin",state.bbHMin);
  SetUInt(metadata,"state.nPrint",state.nPrint);
  SetUInt(metadata,"state.nReinit",state.nReinit);
  SetUInt(metadata,"state.cleanup.initialized",cleanup.initialized ? 1u : 0u);
  for(unsigned phase=0; phase<2; ++phase) {
    SetDouble(metadata,"state.cleanup.initialVolume."+FormatUnsigned(phase),cleanup.initialVolume[phase]);
    SetDouble(metadata,"state.cleanup.removedVolume."+FormatUnsigned(phase),cleanup.removedVolume[phase]);
  }
  SetUInt(metadata,"state.bb.hasPreviousCall",bb.hasPreviousCall ? 1u : 0u);
  SetDouble(metadata,"state.bb.previousCallTime",bb.previousCallTime);
  SetUInt(metadata,"state.bb.hasPreviousTip",bb.hasPreviousTip ? 1u : 0u);
  SetDouble(metadata,"state.bb.previousTipTime",bb.previousTipTime);
  SetDouble(metadata,"state.bb.previousJetTipZ",bb.previousJetTipZ);
  SetUInt(metadata,"state.bb.hasT0",bb.hasT0 ? 1u : 0u);
  SetDouble(metadata,"state.bb.t0",bb.t0);
  SetUInt(metadata,"state.bb.firstDropletDetected",bb.firstDropletDetected ? 1u : 0u);
  SetUInt(metadata,"state.bb.pendingFirstDropSteps",bb.pendingFirstDropSteps);
  SetDouble(metadata,"state.bb.pendingFirstDropTime",bb.pendingFirstDropTime);
  SetDouble(metadata,"state.bb.pendingFirstDropRadius",bb.pendingFirstDropRadius);
  SetDouble(metadata,"state.bb.pendingFirstDropVelocity",bb.pendingFirstDropVelocity);
  SetDouble(metadata,"state.bb.pendingFirstDropCa",bb.pendingFirstDropCa);
  SetDouble(metadata,"state.bb.firstDropletTime",bb.firstDropletTime);
  SetDouble(metadata,"state.bb.firstDropletRadius",bb.firstDropletRadius);
  SetDouble(metadata,"state.bb.firstDropletVelocity",bb.firstDropletVelocity);
  SetDouble(metadata,"state.bb.firstDropletCa",bb.firstDropletCa);
  SetUInt(metadata,"state.bb.nextDropletId",bb.nextDropletId);
  SetUInt(metadata,"state.bb.tracked-count",bb.previousDroplets.size());
  for(std::size_t i=0; i<bb.previousDroplets.size(); ++i) {
    const std::string prefix="state.bb.droplet."+FormatUnsigned(i)+".";
    SetUInt(metadata,prefix+"id",bb.previousDroplets[i].id);
    SetDouble(metadata,prefix+"zCm",bb.previousDroplets[i].zCm);
    SetDouble(metadata,prefix+"verticalVelocity",bb.previousDroplets[i].verticalVelocity);
  }
}

template<class Cleanup, class BB>
AppState RestoreApplicationState(const Metadata& metadata, Cleanup& cleanup, BB& bb) {
  AppState state;
  state.completedStep=GetUInt(metadata,"state.completed-step");
  state.dt=GetDouble(metadata,"state.dt");
  state.hC=GetDouble(metadata,"state.hC");
  state.bbHMin=GetDouble(metadata,"state.bbHMin");
  state.nPrint=GetUInt(metadata,"state.nPrint");
  state.nReinit=GetUInt(metadata,"state.nReinit");
  const std::string wantedStage=state.completedStep ? "ordinary-end-step" : "initial";
  if(RequireAttribute(metadata,"state.stage") != wantedStage)
    throw std::runtime_error("Checkpoint is not an initial or ordinary completed-step state");
  const double time=GetDouble(metadata,"state.time");
  if(!std::isfinite(time) || time != static_cast<double>(state.completedStep)*state.dt)
    throw std::runtime_error("Checkpoint completed time does not match step times dt");

  Cleanup restoredCleanup=cleanup;
  BB restoredBB=bb;
  restoredCleanup.initialized=GetBool(metadata,"state.cleanup.initialized");
  for(unsigned phase=0; phase<2; ++phase) {
    restoredCleanup.initialVolume[phase]=GetDouble(metadata,"state.cleanup.initialVolume."+FormatUnsigned(phase));
    restoredCleanup.removedVolume[phase]=GetDouble(metadata,"state.cleanup.removedVolume."+FormatUnsigned(phase));
  }
  restoredBB.hasPreviousCall=GetBool(metadata,"state.bb.hasPreviousCall");
  restoredBB.previousCallTime=GetDouble(metadata,"state.bb.previousCallTime");
  restoredBB.hasPreviousTip=GetBool(metadata,"state.bb.hasPreviousTip");
  restoredBB.previousTipTime=GetDouble(metadata,"state.bb.previousTipTime");
  restoredBB.previousJetTipZ=GetDouble(metadata,"state.bb.previousJetTipZ");
  restoredBB.hasT0=GetBool(metadata,"state.bb.hasT0");
  restoredBB.t0=GetDouble(metadata,"state.bb.t0");
  restoredBB.firstDropletDetected=GetBool(metadata,"state.bb.firstDropletDetected");
  restoredBB.pendingFirstDropSteps=GetUInt(metadata,"state.bb.pendingFirstDropSteps");
  restoredBB.pendingFirstDropTime=GetDouble(metadata,"state.bb.pendingFirstDropTime");
  restoredBB.pendingFirstDropRadius=GetDouble(metadata,"state.bb.pendingFirstDropRadius");
  restoredBB.pendingFirstDropVelocity=GetDouble(metadata,"state.bb.pendingFirstDropVelocity");
  restoredBB.pendingFirstDropCa=GetDouble(metadata,"state.bb.pendingFirstDropCa");
  restoredBB.firstDropletTime=GetDouble(metadata,"state.bb.firstDropletTime");
  restoredBB.firstDropletRadius=GetDouble(metadata,"state.bb.firstDropletRadius");
  restoredBB.firstDropletVelocity=GetDouble(metadata,"state.bb.firstDropletVelocity");
  restoredBB.firstDropletCa=GetDouble(metadata,"state.bb.firstDropletCa");
  restoredBB.nextDropletId=GetUInt(metadata,"state.bb.nextDropletId");
  const std::uint64_t count=ParseUnsigned(RequireAttribute(metadata,"state.bb.tracked-count"));
  std::uint64_t entries=0;
  for(const auto& item:metadata.attributes)
    if(state_detail::Prefix(item.first,"state.bb.droplet.")) ++entries;
  if(count > std::numeric_limits<std::uint64_t>::max()/3u || entries != count*3u ||
     count > restoredBB.previousDroplets.max_size())
    throw std::runtime_error("Checkpoint tracked-droplet count does not match its records");
  restoredBB.previousDroplets.clear();
  restoredBB.previousDroplets.resize(static_cast<std::size_t>(count));
  for(std::size_t i=0; i<restoredBB.previousDroplets.size(); ++i) {
    const std::string prefix="state.bb.droplet."+FormatUnsigned(i)+".";
    restoredBB.previousDroplets[i].id=GetUInt(metadata,prefix+"id");
    restoredBB.previousDroplets[i].zCm=GetDouble(metadata,prefix+"zCm");
    restoredBB.previousDroplets[i].verticalVelocity=GetDouble(metadata,prefix+"verticalVelocity");
  }
  state_detail::Validate(state,restoredCleanup,restoredBB);

  // Reject stale/future state members instead of partially restoring a newer
  // schema. Re-encoding also ensures canonical exact scalar representations.
  Metadata expected;
  CaptureApplicationState(expected,state,restoredCleanup,restoredBB);
  for(const auto& item:metadata.attributes) if(state_detail::Prefix(item.first,"state.")) {
    const auto found=expected.attributes.find(item.first);
    if(found==expected.attributes.end() || found->second!=item.second)
      throw std::runtime_error("Unknown or noncanonical checkpoint state member: "+item.first);
  }
  cleanup=std::move(restoredCleanup);
  bb=std::move(restoredBB);
  return state;
}

inline void CheckConfiguration(const Metadata& expected, const Metadata& saved) {
  if(!SameGrid(expected.grid,saved.grid))
    throw std::runtime_error("Restart grid configuration does not match the checkpoint");
  for(const auto& item:expected.attributes) if(state_detail::Prefix(item.first,"config.")) {
    const auto found=saved.attributes.find(item.first);
    if(found==saved.attributes.end() || found->second!=item.second)
      throw std::runtime_error("Restart configuration mismatch: "+item.first);
  }
  for(const auto& item:saved.attributes) if(state_detail::Prefix(item.first,"config.") &&
      expected.attributes.find(item.first)==expected.attributes.end())
    throw std::runtime_error("Restart configuration has an unrecognized checkpoint setting: "+item.first);
}

} // namespace ex46_restart
