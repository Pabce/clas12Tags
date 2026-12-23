#ifndef MSteppingAction_h
#define MSteppingAction_h 1

#include "G4UserSteppingAction.hh"
#include "G4Step.hh"
#include "gemcOptions.h"
#include <unordered_set>

class G4ParticleDefinition;
class G4Material;
class G4LogicalVolume;

class MSteppingAction : public G4UserSteppingAction
{
	public:
		MSteppingAction(goptions);
		virtual ~MSteppingAction();

		goptions gemcOpt;
		double energyCut;
		double max_x_pos;
		double max_y_pos;
		double max_z_pos;

		mutable const G4ParticleDefinition* opticalDef = nullptr;
		mutable const G4ParticleDefinition* eMinusDef  = nullptr;
		mutable const G4ParticleDefinition* ePlusDef   = nullptr;
		mutable const G4ParticleDefinition* gammaDef   = nullptr;
	const G4ParticleDefinition* neutronDef = nullptr;
	const G4LogicalVolume* rootLV = nullptr;
	const G4LogicalVolume* htccLV = nullptr;
	bool nKillEnabled = true;
	double neutronEmin = 1.0;
	double maxTimeNs = 250.0;
		mutable const G4Material* kryptoniteMat = nullptr;
		mutable const G4Material* semiMirrorMat = nullptr;
		mutable const G4Material* pbMat = nullptr;
		mutable bool matsInitialized = false;

		// Wave 2E: fast O(1) dead passive metal shielding soft-EM kill
		mutable bool deadKillEnabled = false;
		mutable double deadElecCut = 0.0;
		mutable double deadGammaCut = 0.0;
		mutable double pbElecCut = 0.0;
		mutable double pbGammaCut = 0.0;
		mutable std::unordered_set<const G4LogicalVolume*> deadMetalLVs;

		void UserSteppingAction(const G4Step*);
};

#endif
