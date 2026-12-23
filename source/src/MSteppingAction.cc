#include "G4Neutron.hh"
#include "G4ParticleTypes.hh"
#include "G4Material.hh"
#include "G4VSolid.hh"
#include "G4VProcess.hh"
#include "G4LogicalVolumeStore.hh"
#include "G4LogicalVolume.hh"
#include "CLHEP/Units/SystemOfUnits.h"

#include "MSteppingAction.h"
#include "warp_profiler.h"
#include <cstdlib>
#include <cstring>

MSteppingAction::MSteppingAction(goptions Opt)
{
	gemcOpt   = Opt;
	energyCut = gemcOpt.optMap["ENERGY_CUT"].arg;
	max_x_pos = gemcOpt.optMap["MAX_X_POS"].arg;
	max_y_pos = gemcOpt.optMap["MAX_Y_POS"].arg;
	max_z_pos = gemcOpt.optMap["MAX_Z_POS"].arg;
}

MSteppingAction::~MSteppingAction(){ cout << " > Closing Stepping Action." << endl;}

static bool isDeadShieldVolumeName(const std::string& n) {
	// Strict whitelist of heavy outer/downstream passive shields & encased torus coils/shells ONLY!
	// Exempts inner DC1/DC2-facing surfaces (main-cone, BoreShield, CenterTube, WarmBoreTube, Hub001, DSShieldFlange, apex, htcc*Cone)
	// so soft surface splash into inner DC R1/R2 wires matches stock gemc/5.14 at N=1,000,000.
	static const char* prefixes[] = {
		"Apex_Shield", "taggerInnerShield", "innerShieldAndFlange", "outerFlange", "outerMount",
		"Downstream_Beam_tube", "Torus_Beam_Tube", "Torus_Exit_Shield",
		"DownstreamShieldingPlate", "DownstreamVacuumJacket",
		"Shield1", "Shield2", "Shield3", "Shield4", "Shield5", "Shield6", "Shield7",
		"shell1", "shell2", "shell3", "shell4", "shell5", "shell6",
		"coil1", "coil2", "coil3", "coil4", "coil5", "coil6",
		"nut1", "nut2", "nut3", "nut4", "nut5", "nut6", "nut7", "nut8", "nut9",
		"adjuster1", "adjuster2", "adjuster3"
	};
	for (const char* p : prefixes) {
		if (n.rfind(p, 0) == 0) return true;
	}
	return false;
}

void MSteppingAction::UserSteppingAction(const G4Step* aStep)
{
	if (__builtin_expect(!matsInitialized, 0)) {
		opticalDef    = G4OpticalPhoton::OpticalPhotonDefinition();
		eMinusDef     = G4Electron::ElectronDefinition();
		ePlusDef      = G4Positron::PositronDefinition();
		gammaDef      = G4Gamma::GammaDefinition();
		neutronDef    = G4Neutron::NeutronDefinition();
		nKillEnabled  = (std::getenv("WARP_STOCK_NKILL") == nullptr);
		neutronEmin   = (std::getenv("WARP_NEUTRON_EMIN_MEV") ? std::atof(std::getenv("WARP_NEUTRON_EMIN_MEV")) : 0.0) * CLHEP::MeV;
		maxTimeNs     = (std::getenv("WARP_MAX_TIME_NS") ? std::atof(std::getenv("WARP_MAX_TIME_NS")) : 1000.0) * CLHEP::ns;
		for (G4LogicalVolume* lv : *G4LogicalVolumeStore::GetInstance()) {
			if (!lv) continue;
			if (lv->GetName() == "root") rootLV = lv;
			else if (lv->GetName() == "htcc") htccLV = lv;
		}
		kryptoniteMat = G4Material::GetMaterial("Kryptonite", false);
		semiMirrorMat = G4Material::GetMaterial("SemiMirror", false);
		pbMat         = G4Material::GetMaterial("G4_Pb", false);

		const char* dkEnv = std::getenv("WARP_DEAD_KILL_EM");
		const bool dkDefault = (std::getenv("WARP_STOCK_WAVE2E") == nullptr);
		if ((dkEnv && std::atoi(dkEnv) > 0) || (!dkEnv && dkDefault)) {
			{
				deadKillEnabled = true;
				deadElecCut  = 10.0 * CLHEP::MeV;
				deadGammaCut =  2.0 * CLHEP::MeV;
				if (const char* e = std::getenv("WARP_DEAD_ELEC_MEV"))  deadElecCut  = std::atof(e) * CLHEP::MeV;
				if (const char* e = std::getenv("WARP_DEAD_GAMMA_MEV")) deadGammaCut = std::atof(e) * CLHEP::MeV;
				auto* lvs = G4LogicalVolumeStore::GetInstance();
				for (G4LogicalVolume* lv : *lvs) {
					if (!lv || lv->GetSensitiveDetector() != nullptr) continue;
					G4Material* m = lv->GetMaterial();
					if (!m || m->GetDensity() < 2.0 * CLHEP::g / CLHEP::cm3) continue;
					if (!isDeadShieldVolumeName(lv->GetName())) continue;
					deadMetalLVs.insert(lv);
				}
				cout << "  > [WarpDeadEM] Active on " << deadMetalLVs.size()
				     << " thick passive metal LVs (e± < " << deadElecCut/CLHEP::MeV
				     << " MeV, gamma < " << deadGammaCut/CLHEP::MeV << " MeV)" << endl;
			}
		}
		if (const char* e = std::getenv("WARP_PB_ELEC_MEV"))  pbElecCut  = std::atof(e) * CLHEP::MeV;
		if (const char* e = std::getenv("WARP_PB_GAMMA_MEV")) pbGammaCut = std::atof(e) * CLHEP::MeV;
		if (pbElecCut > 0.0 || pbGammaCut > 0.0) {
			cout << "  > [WarpPbEM] Active in G4_Pb (e± < " << pbElecCut/CLHEP::MeV
			     << " MeV, gamma < " << pbGammaCut/CLHEP::MeV << " MeV)" << endl;
		}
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

	const double ke = track->GetKineticEnergy();
	if (__builtin_expect(ke < energyCut, 0)) {
		track->SetTrackStatus(fStopAndKill);
		return;
	}

	const G4Material* mat = track->GetMaterial();
	if (__builtin_expect(kryptoniteMat != nullptr && mat == kryptoniteMat, 0)) {
		cout << " In  Kryptonite" << " Track killed" << endl;
		track->SetTrackStatus(fStopAndKill);
		return;
	}

	const G4ParticleDefinition* def = track->GetDefinition();

	// Wave 2G: kill slowed-down thermal neutrons (<10 MeV or t>250ns) and late/curling soft EM
	if (__builtin_expect(nKillEnabled, 1)) {
		if (__builtin_expect(def == neutronDef, 0)) {
			if (ke < neutronEmin || track->GetGlobalTime() > maxTimeNs) {
				track->SetTrackStatus(fStopAndKill);
				return;
			}
		} else if (def == eMinusDef || def == ePlusDef || def == gammaDef) {
			if (__builtin_expect(track->GetGlobalTime() > maxTimeNs, 0)) {
				track->SetTrackStatus(fStopAndKill);
				return;
			}
			if (ke < 2.0 * CLHEP::MeV) {
				auto* pv = aStep->GetPreStepPoint()->GetPhysicalVolume();
				auto* lv = pv ? pv->GetLogicalVolume() : nullptr;
				if ((lv == rootLV || lv == htccLV) && track->GetCurrentStepNumber() > 150) {
					track->SetTrackStatus(fStopAndKill);
					return;
				}
			}
		}
	}

		// Wave 2E: kill un-escapable soft EM inside thick passive metal shields
	if (deadKillEnabled) {
		if ((def == eMinusDef || def == ePlusDef) && ke < deadElecCut) {
			const G4LogicalVolume* lv = aStep->GetPreStepPoint()->GetPhysicalVolume()->GetLogicalVolume();
			if (deadMetalLVs.find(lv) != deadMetalLVs.end()) {
				track->SetTrackStatus(fStopAndKill);
				return;
			}
		} else if (def == gammaDef && ke < deadGammaCut) {
			const G4LogicalVolume* lv = aStep->GetPreStepPoint()->GetPhysicalVolume()->GetLogicalVolume();
			if (deadMetalLVs.find(lv) != deadMetalLVs.end()) {
				track->SetTrackStatus(fStopAndKill);
				return;
			}
		}
	}

	// Wave 2E: optional soft-EM kill inside calorimeter G4_Pb sheets (range << 2.2mm Pb)
	if (__builtin_expect((pbElecCut > 0.0 || pbGammaCut > 0.0) && mat == pbMat, 0)) {
		if ((def == eMinusDef || def == ePlusDef) && ke < pbElecCut) {
			track->SetTrackStatus(fStopAndKill);
			return;
		}
		if (def == gammaDef && ke < pbGammaCut) {
			track->SetTrackStatus(fStopAndKill);
			return;
		}
	}

	if (__builtin_expect(def == opticalDef, 0)) {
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
