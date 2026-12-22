#include "ActionInitialization.h"

ActionInitialization::ActionInitialization(goptions* go, map<string, double> *gPars) : G4VUserActionInitialization()
{
	genAction = new MPrimaryGeneratorAction(go);
	evtAction = new MEventAction(*go, *gPars);
	stpAction = new MSteppingAction(*go);
	trkAction = new MTrackingAction(*go);
	stkAction = new MStackingAction(*go);
	evtAction->trkAction = trkAction;
}

ActionInitialization::~ActionInitialization()
{}

void ActionInitialization::BuildForMaster() const
{
}

void ActionInitialization::Build() const
{
	SetUserAction(genAction);
	SetUserAction(evtAction);
	SetUserAction(stpAction);
	SetUserAction(trkAction);
	SetUserAction(stkAction);
}
