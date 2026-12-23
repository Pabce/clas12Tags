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
    bool htccQePrefilter_ = true;
    bool killLowENeutron_ = true;
    double opticalZMax_ = 3000.0; // mm
    double neutronEminMeV_ = 1.0;

    mutable bool initialized_ = false;
    mutable const G4ParticleDefinition* opticalDef_ = nullptr;
    mutable const G4ParticleDefinition* neutronDef_ = nullptr;
    mutable G4MaterialPropertyVector* htccEff_ = nullptr;
};

#endif
