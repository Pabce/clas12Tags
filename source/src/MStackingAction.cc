#include "MStackingAction.h"
#include "G4OpticalPhoton.hh"
#include "CLHEP/Units/SystemOfUnits.h"
#include <cstdlib>
#include <iostream>

MStackingAction::MStackingAction(const goptions&) {
    killOpticalZ_ = (std::getenv("WARP_STOCK_OPTICAL") == nullptr);
    if (const char* zenv = std::getenv("WARP_OPTICAL_ZMAX")) {
        opticalZMax_ = std::atof(zenv) * CLHEP::mm;
    } else {
        opticalZMax_ = 3000.0 * CLHEP::mm;
    }
    if (killOpticalZ_) {
        std::cout << "  > [WarpOptical] StackingAction active: killing optical photons created at z > "
                  << (opticalZMax_ / CLHEP::mm) << " mm (HTCC preserved 100%)" << std::endl;
    }
}

G4ClassificationOfNewTrack MStackingAction::ClassifyNewTrack(const G4Track* aTrack) {
    if (__builtin_expect(!opticalDef_, 0)) {
        opticalDef_ = G4OpticalPhoton::OpticalPhotonDefinition();
    }
    if (__builtin_expect(killOpticalZ_ && aTrack->GetDefinition() == opticalDef_, 0)) {
        if (aTrack->GetPosition().z() > opticalZMax_) {
            return fKill;
        }
    }
    return fUrgent;
}
