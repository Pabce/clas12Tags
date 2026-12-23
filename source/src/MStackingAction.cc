#include "MStackingAction.h"
#include "G4OpticalPhoton.hh"
#include "G4Neutron.hh"
#include "G4Material.hh"
#include "G4MaterialPropertiesTable.hh"
#include "Randomize.hh"
#include "CLHEP/Units/SystemOfUnits.h"
#include <cstdlib>
#include <iostream>

MStackingAction::MStackingAction(const goptions&) {
    killOpticalZ_    = (std::getenv("WARP_STOCK_OPTICAL") == nullptr);
    htccQePrefilter_ = (std::getenv("WARP_STOCK_HTCC_QE") == nullptr);
    killLowENeutron_ = (std::getenv("WARP_STOCK_NKILL") == nullptr);

    if (const char* zenv = std::getenv("WARP_OPTICAL_ZMAX")) {
        opticalZMax_ = std::atof(zenv) * CLHEP::mm;
    } else {
        opticalZMax_ = 3000.0 * CLHEP::mm;
    }
    if (const char* nenv = std::getenv("WARP_NEUTRON_EMIN_MEV")) {
        neutronEminMeV_ = std::atof(nenv);
    } else {
        neutronEminMeV_ = 0.05;
    }
    if (killOpticalZ_) {
        std::cout << "  > [WarpOptical] StackingAction active: killing optical photons created at z > "
                  << (opticalZMax_ / CLHEP::mm) << " mm (HTCC preserved 100%)" << std::endl;
    }
    if (htccQePrefilter_) {
        std::cout << "  > [WarpHTCC] Exact HTCCPMTQuartz QE Bernoulli pre-filter active at optical photon birth" << std::endl;
    }
    if (killLowENeutron_) {
        std::cout << "  > [WarpNeutron] Killing evaporation/thermal neutrons with KE < "
                  << neutronEminMeV_ << " MeV (CND/ECAL threshold > 32 MeV)" << std::endl;
    }
}

G4ClassificationOfNewTrack MStackingAction::ClassifyNewTrack(const G4Track* aTrack) {
    if (__builtin_expect(!initialized_, 0)) {
        opticalDef_ = G4OpticalPhoton::OpticalPhotonDefinition();
        neutronDef_ = G4Neutron::NeutronDefinition();
        if (htccQePrefilter_) {
            G4Material* qmat = G4Material::GetMaterial("HTCCPMTQuartz", false);
            if (qmat && qmat->GetMaterialPropertiesTable()) {
                htccEff_ = (G4MaterialPropertyVector*)qmat->GetMaterialPropertiesTable()->GetProperty("EFFICIENCY");
            }
        }
        initialized_ = true;
    }

    const G4ParticleDefinition* def = aTrack->GetDefinition();
    if (__builtin_expect(def == opticalDef_, 0)) {
        if (killOpticalZ_ && aTrack->GetPosition().z() > opticalZMax_) {
            return fKill;
        }
        if (htccQePrefilter_ && htccEff_) {
            bool outOfRange = false;
            const double peff = htccEff_->GetValue(aTrack->GetTotalEnergy(), outOfRange);
            if (G4UniformRand() > peff) {
                return fKill;
            }
        }
        return fUrgent;
    }

    if (__builtin_expect(killLowENeutron_ && def == neutronDef_, 0)) {
        if (aTrack->GetKineticEnergy() < neutronEminMeV_ * CLHEP::MeV) {
            return fKill;
        }
    }

    return fUrgent;
}
