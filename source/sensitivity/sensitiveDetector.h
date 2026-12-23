#ifndef sensitiveDetector_H
#define sensitiveDetector_H 1

#include "G4VSensitiveDetector.hh"
#include "G4Step.hh"
#include "G4HCofThisEvent.hh"
#include "G4TouchableHistory.hh"

#include "sensitiveID.h"
#include "detector.h"
#include "Hit.h"
#include "HitProcess.h"
#include "backgroundHits.h"

#include <iostream>
#include <string>
#include <set>
#include <unordered_map>
#include <vector>
#include <cstdint>
using namespace std;

class G4LogicalVolume;
class G4ParticleDefinition;
class G4VProcess;

class sensitiveDetector : public G4VSensitiveDetector
{
public:
	sensitiveDetector(G4String, goptions, string factory, int run, string variation, string system);
	virtual ~sensitiveDetector();

	virtual void Initialize(G4HCofThisEvent*);
	virtual G4bool ProcessHits(G4Step*, G4TouchableHistory*);
	virtual void EndOfEvent(G4HCofThisEvent*);
	void AddFastDeposit(const G4VPhysicalVolume* pv,
	                    const G4ThreeVector& xyz,
	                    const G4ThreeVector& Lxyz,
	                    double edep,
	                    double ctime,
	                    const G4Track* trk);

	G4String HCname;
	map<string, detector>           *hallMap;
	map<string, HitProcess_Factory> *hitProcessMap;
	set<vector<identifier> >        Id_Set;

	goptions    gemcOpt;
	sensitiveID SDID;

private:
	struct CachedVolInfo {
		const detector* det = nullptr;
		bool hasNcopy = false;
		const string* volName = nullptr;
	};

	MHitCollection *hitCollection;
	HitProcess     *ProcessHitRoutine;
	int             HCID;

	string hd_msg1;
	string hd_msg2;
	string hd_msg3;
	string catch_v;
	double verbosity;
	double RECORD_PASSBY;
	double RECORD_OPTICALPHOTONS;
	double RECORD_MIRRORS;
	string ELECTRONICNOISE;
	int fastMCMode;
	bool skipSensitivity;

	// Warp-speed caches
	bool hasCatch = false;
	bool hasNoise = false;
	bool needMagField = false;
	const G4ParticleDefinition* opticalDef = nullptr;
	const G4ParticleDefinition* geantinoDef = nullptr;
	unordered_map<const G4VPhysicalVolume*, CachedVolInfo> pvCache;
	unordered_map<const G4VProcess*, int> procIdCache;
	unordered_map<uint64_t, vector<MHit*>> hitBuckets;

	inline uint64_t hashIdentifiers(const vector<identifier>& pid) const {
		uint64_t h = 1469598103934665603ULL;
		const size_t n = pid.size();
		for (size_t i = 0; i < n; ++i) {
			h ^= (uint64_t)(uint32_t)pid[i].id;
			h *= 1099511628211ULL;
		}
		if (n > 0 && pid[0].TimeWindow == 0) {
			h ^= (uint64_t)(uint32_t)pid[0].TrackId;
			h *= 1099511628211ULL;
		}
		return h;
	}

	static inline bool matchIdentifiersFast(const vector<identifier>& a, const vector<identifier>& b) {
		const size_t n = a.size();
		if (n != b.size()) return false;
		for (size_t i = 0; i < n; ++i) {
			const identifier& x = a[i];
			const identifier& y = b[i];
			if (x.id != y.id) return false;
			if (x.TimeWindow == 0) {
				if (x.TrackId != y.TrackId) return false;
			} else if (x.TimeWindow != -1) {
				if (fabs(x.time - y.time) > x.TimeWindow) return false;
			}
			if (x.name != y.name || x.rule != y.rule) return false;
		}
		return true;
	}

public:
	vector<identifier> GetDetectorIdentifier(string name) {return (*hallMap)[name].identity;}
	string GetDetectorHitType(string name)                {return (*hallMap)[name].hitType;}
	MHitCollection* GetMHitCollection()                   {if(hitCollection) return hitCollection; else return nullptr;}
	MHit* find_existing_hit(vector<identifier>);
	int processID(string procName);
};

#endif
