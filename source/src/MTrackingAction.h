#ifndef MTrackingAction_h
#define MTrackingAction_h 1

#include "G4UserTrackingAction.hh"
#include "G4Track.hh"
#include "G4ThreeVector.hh"
#include "gemcOptions.h"
#include <vector>

struct WarpTrackInfo {
    int mtid = 0;
    int pid = 0;
    double ke = 0.0;
    G4ThreeVector p;
    G4ThreeVector vtx;
    bool valid = false;
};

class MTrackingAction : public G4UserTrackingAction {
public:
    explicit MTrackingAction(const goptions& opt);
    ~MTrackingAction() override = default;

    void PreUserTrackingAction(const G4Track* track) override;
    void Clear();

    inline const std::vector<WarpTrackInfo>& Tracks() const { return tracks_; }
    inline int MaxTrackID() const { return maxTid_; }
    inline bool Enabled() const { return enabled_; }

private:
    bool enabled_ = false;
    int maxTid_ = 0;
    std::vector<WarpTrackInfo> tracks_;
};

#endif
