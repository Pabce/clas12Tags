#ifndef ActionInitialization_h
#define ActionInitialization_h 1

#include "MPrimaryGeneratorAction.h"
#include "MEventAction.h"
#include "MSteppingAction.h"
#include "MTrackingAction.h"
#include "MStackingAction.h"
#include "gemcOptions.h"
#include "G4VUserActionInitialization.hh"

class ActionInitialization : public G4VUserActionInitialization
{
public:
	ActionInitialization(goptions*, map<string, double>*);
	virtual ~ActionInitialization();

	virtual void BuildForMaster() const;
	virtual void Build() const;
	
	MPrimaryGeneratorAction *genAction;
	MEventAction            *evtAction;
	MSteppingAction         *stpAction;
	MTrackingAction         *trkAction;
	MStackingAction         *stkAction;
};

#endif
