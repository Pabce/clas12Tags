#include "MTrackingAction.h"

MTrackingAction::MTrackingAction(const goptions& opt) {
    auto itM = opt.optMap.find("SAVE_ALL_MOTHERS");
    auto itA = opt.optMap.find("SAVE_ALL_ANCESTORS");
    auto itF = opt.optMap.find("FASTMCMODE");
    int saveM = (itM != opt.optMap.end()) ? (int)itM->second.arg : 0;
    int saveA = (itA != opt.optMap.end()) ? (int)itA->second.arg : 0;
    int fastM = (itF != opt.optMap.end()) ? (int)itF->second.arg : 0;
    enabled_ = (saveM > 0 || saveA > 0 || fastM > 0);
    if (enabled_) {
        tracks_.resize(16384);
    }
}

void MTrackingAction::Clear() {
    for (int i = 0; i <= maxTid_ && i < (int)tracks_.size(); ++i) {
        tracks_[i].valid = false;
    }
    maxTid_ = 0;
}

void MTrackingAction::PreUserTrackingAction(const G4Track* track) {
    if (!enabled_) return;
    int tid = track->GetTrackID();
    if (tid <= 0) return;
    if (tid >= (int)tracks_.size()) {
        tracks_.resize(std::max((size_t)tid + 1, tracks_.size() * 2));
    }
    auto& info = tracks_[tid];
    if (info.valid) return; // keep initial creation vertex/momentum if track is suspended & resumed
    info.mtid  = track->GetParentID();
    info.pid   = track->GetDefinition()->GetPDGEncoding();
    info.ke    = track->GetKineticEnergy();
    info.p     = track->GetMomentum();
    info.vtx   = track->GetPosition();
    info.valid = true;
    if (tid > maxTid_) maxTid_ = tid;
}
