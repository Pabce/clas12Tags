#ifndef MStackingAction_h
#define MStackingAction_h 1

#include "G4UserStackingAction.hh"
#include "G4Track.hh"
#include "gemcOptions.h"

class G4ParticleDefinition;

class MStackingAction : public G4UserStackingAction {
public:
    explicit MStackingAction(const goptions& opt);
    ~MStackingAction() override = default;

    G4ClassificationOfNewTrack ClassifyNewTrack(const G4Track* aTrack) override;

private:
    bool killOpticalZ_ = true;
    double opticalZMax_ = 3000.0; // mm: keeps 100% HTCC (z~500..2500mm), kills LTCC & RICH (z>5500mm)
    mutable const G4ParticleDefinition* opticalDef_ = nullptr;
};

#endif
