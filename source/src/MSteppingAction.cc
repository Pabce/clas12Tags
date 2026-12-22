#include "G4ParticleTypes.hh"
#include "G4Material.hh"
#include "G4VSolid.hh"
#include "G4VProcess.hh"
#include "CLHEP/Units/SystemOfUnits.h"

#include "MSteppingAction.h"
#include "warp_profiler.h"

MSteppingAction::MSteppingAction(goptions Opt)
{
	gemcOpt   = Opt;
	energyCut = gemcOpt.optMap["ENERGY_CUT"].arg;
	max_x_pos = gemcOpt.optMap["MAX_X_POS"].arg;
	max_y_pos = gemcOpt.optMap["MAX_Y_POS"].arg;
	max_z_pos = gemcOpt.optMap["MAX_Z_POS"].arg;
}

MSteppingAction::~MSteppingAction(){ cout << " > Closing Stepping Action." << endl;}

void MSteppingAction::UserSteppingAction(const G4Step* aStep)
{
	if (__builtin_expect(!matsInitialized, 0)) {
		opticalDef    = G4OpticalPhoton::OpticalPhotonDefinition();
		kryptoniteMat = G4Material::GetMaterial("Kryptonite", false);
		semiMirrorMat = G4Material::GetMaterial("SemiMirror", false);
		matsInitialized = true;
	}

	G4Track* track = aStep->GetTrack();

	auto& wp = WarpProfiler::instance();
	if (__builtin_expect(wp.enabled, 0)) {
		wp.total_steps++;
		if (track->GetCurrentStepNumber() == 1) wp.total_tracks++;
		const auto* def = track->GetDefinition();
		const std::string& pname = def->GetParticleName();
		wp.steps_by_particle[pname]++;
		auto* pre = aStep->GetPreStepPoint();
		if (pre && pre->GetPhysicalVolume() && pre->GetPhysicalVolume()->GetLogicalVolume()) {
			auto* lv = pre->GetPhysicalVolume()->GetLogicalVolume();
			wp.steps_by_volume[lv->GetName()]++;
			if (lv->GetSolid()) wp.steps_by_solid[lv->GetSolid()->GetEntityType()]++;
		}
		auto* post = aStep->GetPostStepPoint();
		if (post && post->GetProcessDefinedStep()) {
			wp.steps_by_process[post->GetProcessDefinedStep()->GetProcessName()]++;
		}
		int pdg = def->GetPDGEncoding();
		if (pdg == 11 || pdg == -11 || pdg == 22) {
			double ke = track->GetKineticEnergy() / CLHEP::MeV;
			if (ke < 0.1) wp.em_ebins["<0.1 MeV"]++;
			else if (ke < 0.5) wp.em_ebins["0.1-0.5 MeV"]++;
			else if (ke < 2.0) wp.em_ebins["0.5-2 MeV"]++;
			else if (ke < 10.0) wp.em_ebins["2-10 MeV"]++;
			else if (ke < 50.0) wp.em_ebins["10-50 MeV"]++;
			else wp.em_ebins[">50 MeV"]++;
		}
	}

	const G4ThreeVector& pos = aStep->GetPostStepPoint()->GetPosition();

	if (__builtin_expect(fabs(pos.x()) > max_x_pos ||
	                     fabs(pos.y()) > max_y_pos ||
	                     fabs(pos.z()) > max_z_pos, 0)) {
		track->SetTrackStatus(fStopAndKill);
		return;
	}

	if (__builtin_expect(track->GetKineticEnergy() < energyCut, 0)) {
		track->SetTrackStatus(fStopAndKill);
		return;
	}

	if (__builtin_expect(kryptoniteMat != nullptr && track->GetMaterial() == kryptoniteMat, 0)) {
		cout << " In  Kryptonite" << " Track killed" << endl;
		track->SetTrackStatus(fStopAndKill);
		return;
	}

	if (__builtin_expect(track->GetDefinition() == opticalDef, 0)) {
		if (track->GetCurrentStepNumber() > 100) {
			track->SetTrackStatus(fStopAndKill);
			return;
		}
		if (semiMirrorMat != nullptr && track->GetLogicalVolumeAtVertex()->GetMaterial() == semiMirrorMat) {
			track->SetTrackStatus(fStopAndKill);
			return;
		}
	}

	if (__builtin_expect(track->GetCurrentStepNumber() > 10000, 0)) {
		track->SetTrackStatus(fStopAndKill);
	}
}
