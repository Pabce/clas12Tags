#ifndef MSteppingAction_h
#define MSteppingAction_h 1

#include "G4UserSteppingAction.hh"
#include "G4Step.hh"
#include "gemcOptions.h"

class G4ParticleDefinition;
class G4Material;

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
		mutable const G4Material* kryptoniteMat = nullptr;
		mutable const G4Material* semiMirrorMat = nullptr;
		mutable bool matsInitialized = false;

		void UserSteppingAction(const G4Step*);
};

#endif
