#include "G4SDManager.hh"
#include "G4UnitsTable.hh"
#include "G4ParticleTypes.hh"
#include "G4VProcess.hh"
#include "G4FieldManager.hh"
#include "G4Field.hh"

#include "identifier.h"
#include "sensitiveDetector.h"
#include "warp_profiler.h"

#include "CLHEP/Units/PhysicalConstants.h"
using namespace CLHEP;

sensitiveDetector::sensitiveDetector(G4String name, goptions opt, string factory, int run, string variation, string system)
: G4VSensitiveDetector(name), gemcOpt(opt), HCID(-1)
{
	HCname = name;
	collectionName.insert(HCname);
	hitCollection = nullptr;
	ProcessHitRoutine = nullptr;
	
	hd_msg1 = gemcOpt.optMap["LOG_MSG"].args + " New Hit: <<< ";
	hd_msg2 = gemcOpt.optMap["LOG_MSG"].args + " > ";
	hd_msg3 = gemcOpt.optMap["LOG_MSG"].args + " End of Hit Collections >> ";
	catch_v = gemcOpt.optMap["CATCH"].args;
	hasCatch = (!catch_v.empty() && catch_v != "none" && catch_v != "no");
	verbosity             = gemcOpt.optMap["HIT_VERBOSITY"].arg;
	RECORD_PASSBY         = gemcOpt.optMap["RECORD_PASSBY"].arg;
	RECORD_OPTICALPHOTONS = gemcOpt.optMap["RECORD_OPTICALPHOTONS"].arg;
	RECORD_MIRRORS        = gemcOpt.optMap["RECORD_MIRRORS"].arg;
	ELECTRONICNOISE       = replaceCharInStringWithChars(gemcOpt.optMap["ELECTRONICNOISE"].args, ",", "  ");
	hasNoise              = (ELECTRONICNOISE.find(HCname) != string::npos);
	fastMCMode            = gemcOpt.optMap["FASTMCMODE"].arg;
	
	if(gemcOpt.optMap["SAVE_ALL_MOTHERS"].arg == 3 || fastMCMode == 2)
		RECORD_PASSBY = 1;

	skipSensitivity = false;
	if(RECORD_MIRRORS == 0 && collectionName[0] == "mirror") {
		skipSensitivity = true;
	}

	// Only dc and alertshell ever read MHit::GetMgnf()
	needMagField = (HCname == "dc" || HCname == "alertshell");

	SDID = sensitiveID(HCname, gemcOpt, factory, variation, system, run);
	if (verbosity > 3) {
		cout << SDID << endl;
	}
}

sensitiveDetector::~sensitiveDetector()
{
	if (ProcessHitRoutine) {
		delete ProcessHitRoutine;
		ProcessHitRoutine = nullptr;
	}
}

void sensitiveDetector::Initialize(G4HCofThisEvent* HCE)
{
	Id_Set.clear();
	hitBuckets.clear();
	hitCollection = new MHitCollection(HCname, collectionName[0]);
	if(HCID < 0)  {
		HCID = G4SDManager::GetSDMpointer()->GetCollectionID(collectionName[0]);
	}
	HCE->AddHitsCollection( HCID, hitCollection );
	if (!opticalDef) {
		opticalDef  = G4OpticalPhoton::OpticalPhotonDefinition();
		geantinoDef = G4ChargedGeantino::ChargedGeantinoDefinition();
	}
	if(verbosity > 1) {
		cout << "   > " << collectionName[0] << " initialized." << endl;
	}
}

G4bool sensitiveDetector::ProcessHits(G4Step* aStep, G4TouchableHistory*)
{
	auto& wp = WarpProfiler::instance();
	struct ScopedSDTimer {
		WarpProfiler& w;
		const G4String& n;
		uint64_t t0;
		ScopedSDTimer(WarpProfiler& w_, const G4String& n_) : w(w_), n(n_), t0(w_.enabled ? WarpProfiler::now_ns() : 0) {
			if (__builtin_expect(w.enabled, 0)) { w.process_hits_calls++; w.steps_by_sd[n]++; }
		}
		~ScopedSDTimer() {
			if (__builtin_expect(w.enabled, 0)) {
				uint64_t dt = WarpProfiler::now_ns() - t0;
				w.process_hits_ns += dt;
				w.ns_by_sd[n] += dt;
			}
		}
	} _sd_timer(wp, HCname);

	if (__builtin_expect(skipSensitivity, 0)) {
		return false;
	}

	G4Track *trk = aStep->GetTrack();
	const G4ParticleDefinition* pdef = trk->GetDefinition();

	if (__builtin_expect(pdef == opticalDef && RECORD_OPTICALPHOTONS == 0, 0)) {
		return false;
	}

	double depe = aStep->GetTotalEnergyDeposit();

	if (depe == 0.0 && RECORD_PASSBY == 0 && pdef != opticalDef) {
		return false;
	}

	if (__builtin_expect(pdef->GetPDGEncoding() == 0 && pdef != opticalDef && pdef != geantinoDef, 0)) {
		if (pdef->GetParticleName().find("unknown") != string::npos) {
			return false;
		}
	}

	G4StepPoint* prestep  = aStep->GetPreStepPoint();
	G4StepPoint* poststep = aStep->GetPostStepPoint();
	G4VTouchable* TH      = (G4VTouchable*)prestep->GetTouchable();
	G4VPhysicalVolume* pv = TH->GetVolume(0);

	// O(1) cached lookup of detector metadata by PhysicalVolume* (unique per CopyOf placement!)
	CachedVolInfo* vinfo = nullptr;
	auto itPV = pvCache.find(pv);
	if (__builtin_expect(itPV != pvCache.end(), 1)) {
		vinfo = &itPV->second;
	} else {
		const string& vname = pv->GetName();
		auto itH = hallMap->find(vname);
		CachedVolInfo ci;
		ci.det = (itH != hallMap->end()) ? &itH->second : &(*hallMap)[vname];
		ci.volName = &ci.det->name;
		ci.hasNcopy = false;
		for (const auto& iden : ci.det->identity) {
			if (iden.rule.find("ncopy") != string::npos) {
				ci.hasNcopy = true;
				break;
			}
		}
		vinfo = &(pvCache.emplace(pv, ci).first->second);
	}

	const detector& det = *(vinfo->det);
	const string& name  = *(vinfo->volName);

	if (__builtin_expect(ProcessHitRoutine == nullptr, 0)) {
		ProcessHitRoutine = getHitProcess(hitProcessMap, det.hitType);
		if (ProcessHitRoutine == nullptr) {
			cout << endl << "  !!! Error: >" << det.hitType << "< NOT FOUND IN ProcessHit Map for volume: " << name << " - exiting." << endl;
			return false;
		}
	}

	const double         Dx    = aStep->GetStepLength();
	const G4ThreeVector& xyz   = poststep->GetPosition();
	const G4ThreeVector  Lxyz  = prestep->GetTouchableHandle()->GetHistory()->GetTopTransform().TransformPoint(xyz);
	const G4ThreeVector& vert  = trk->GetVertexPosition();
	const double         ctime = poststep->GetGlobalTime();
	const G4ThreeVector& pxyz  = prestep->GetMomentum();
	const double         ene   = prestep->GetTotalEnergy();
	const int            tid   = trk->GetTrackID();
	const int            pid   = pdef->GetPDGEncoding();
	const int            q     = (int)pdef->GetPDGCharge();

	int procCode = 999;
	const G4VProcess* cproc = trk->GetCreatorProcess();
	if (cproc) {
		auto itP = procIdCache.find(cproc);
		if (__builtin_expect(itP != procIdCache.end(), 1)) {
			procCode = itP->second;
		} else {
			procCode = processID(cproc->GetProcessName());
			procIdCache.emplace(cproc, procCode);
		}
	}
	const string& materialName = poststep->GetMaterial()->GetName();

	// Fast SetId: avoid ncopy history scan when detector has no ncopy rule
	vector<identifier> VID = det.identity;
	if (__builtin_expect(!vinfo->hasNcopy, 1)) {
		for (size_t i = 0; i < VID.size(); ++i) {
			VID[i].time       = ctime;
			VID[i].TimeWindow = SDID.timeWindow;
			VID[i].TrackId    = tid;
		}
	} else {
		const int depth = TH->GetHistoryDepth();
		for (size_t i = 0; i < VID.size(); ++i) {
			if (VID[i].rule.find("ncopy") != string::npos) {
				for (int h = 0; h < depth; ++h) {
					const G4VPhysicalVolume* hv = TH->GetVolume(h);
					if (hv->GetName().find(VID[i].name) != string::npos) {
						VID[i].id = hv->GetCopyNo();
					}
				}
				if (VID[i].id == 0) {
					cout << " Something is wrong. Identity " << VID[i].id << " is zero. Full Identity:" << endl;
					cout << VID << " Exiting. " << endl;
					exit(1);
				}
			}
			VID[i].time       = ctime;
			VID[i].TimeWindow = SDID.timeWindow;
			VID[i].TrackId    = tid;
		}
	}

	double hitFieldValue = 0.0;
	if (needMagField) {
		G4FieldManager *fmanager = poststep->GetPhysicalVolume()->GetLogicalVolume()->GetFieldManager();
		if (fmanager) {
			const double point[4] = {xyz.x(), xyz.y(), xyz.z(), 10.0};
			double fieldValue[3] = {0.0, 0.0, 0.0};
			fmanager->GetDetectorField()->GetFieldValue(point, fieldValue);
			hitFieldValue = std::sqrt(fieldValue[0]*fieldValue[0] + fieldValue[1]*fieldValue[1] + fieldValue[2]*fieldValue[2]);
		}
	}

	const int singl_hit_size = (int)VID.size();
	vector<identifier> PID = ProcessHitRoutine->processID(std::move(VID), aStep, det);
	const int multi_hit_size = (int)PID.size() / singl_hit_size;

	if (__builtin_expect(pdef == geantinoDef, 0)) {
		depe = PID[0].geantinoDepe;
	}

	// Fast path for single-hit (99% of calls) vs multi-hit (strip sharing in BST/BMT/FMT)
	for (int mh = 0; mh < multi_hit_size; ++mh) {
		vector<identifier> mhPID_storage;
		const vector<identifier>* mhPIDptr = nullptr;
		if (multi_hit_size == 1) {
			mhPIDptr = &PID;
		} else {
			mhPID_storage.assign(PID.begin() + mh * singl_hit_size, PID.begin() + (mh + 1) * singl_hit_size);
			mhPIDptr = &mhPID_storage;
		}
		const vector<identifier>& mhPID = *mhPIDptr;

		const uint64_t hkey = hashIdentifiers(mhPID);
		MHit* thisHit = nullptr;
		auto itB = hitBuckets.find(hkey);
		if (itB != hitBuckets.end()) {
			for (MHit* cand : itB->second) {
				if (matchIdentifiersFast(cand->GetIdRef(), mhPID)) {
					thisHit = cand;
					break;
				}
			}
		}

		const double sharedEdep = depe * mhPID[singl_hit_size - 1].id_sharing;

		if (thisHit == nullptr) {
			thisHit = new MHit();
			thisHit->SetPos(xyz);
			thisHit->SetLPos(Lxyz);
			thisHit->SetVert(vert);
			thisHit->SetTime(ctime);
			thisHit->SetEdep(sharedEdep);
			thisHit->SetDx(Dx);
			thisHit->SetMom(pxyz);
			thisHit->SetE(ene);
			thisHit->SetTrackId(tid);
			thisHit->SetDetector(&det);
			thisHit->SetId(mhPID);
			thisHit->SetPID(pid);
			thisHit->SetCharge(q);
			thisHit->SetMatName(materialName);
			thisHit->SetProcID(procCode);
			thisHit->SetSDID(SDID);
			thisHit->SetMgnf(hitFieldValue);
			hitCollection->insert(thisHit);
			hitBuckets[hkey].push_back(thisHit);

			if (__builtin_expect(verbosity > 6 || (hasCatch && name.find(catch_v) != string::npos), 0)) {
				cout << endl << hd_msg1 << endl << "  > New hit in <" << HCname << ">." << endl;
			}
		} else {
			thisHit->SetPos(xyz);
			thisHit->SetLPos(Lxyz);
			thisHit->SetVert(vert);
			thisHit->SetTime(ctime);
			thisHit->SetEdep(sharedEdep);
			thisHit->SetDx(Dx);
			thisHit->SetMom(pxyz);
			thisHit->SetE(ene);
			thisHit->SetTrackId(tid);
			thisHit->SetPID(pid);
			thisHit->SetCharge(q);
			thisHit->SetMatName(materialName);
			thisHit->SetProcID(procCode);
			thisHit->SetMgnf(hitFieldValue);

			if (__builtin_expect(verbosity > 6 || (hasCatch && name.find(catch_v) != string::npos), 0)) {
				cout << hd_msg2 << " Step added to <" << HCname << ">." << endl;
			}
		}
	}

	return true;
}

void sensitiveDetector::AddFastDeposit(const G4VPhysicalVolume* pv,
                                       const G4ThreeVector& xyz,
                                       const G4ThreeVector& Lxyz,
                                       double edep,
                                       double ctime,
                                       const G4Track* trk)
{
	if (__builtin_expect(skipSensitivity || edep <= 0.0 || !pv || !trk || !hitCollection, 0)) return;

	CachedVolInfo* vinfo = nullptr;
	auto itV = pvCache.find(pv);
	if (__builtin_expect(itV != pvCache.end(), 1)) {
		vinfo = &itV->second;
	} else {
		string vname = pv->GetName();
		auto itH = hallMap->find(vname);
		if (itH == hallMap->end()) return;
		CachedVolInfo info;
		info.det = &itH->second;
		info.volName = &itH->first;
		info.hasNcopy = false;
		for (const auto& id : info.det->identity) {
			if (id.rule.find("ncopy") != string::npos) {
				info.hasNcopy = true;
				break;
			}
		}
		vinfo = &pvCache.emplace(pv, info).first->second;
	}

	const detector& det = *(vinfo->det);
	if (__builtin_expect(ProcessHitRoutine == nullptr, 0)) {
		ProcessHitRoutine = getHitProcess(hitProcessMap, det.hitType);
		if (!ProcessHitRoutine) return;
	}

	const G4ParticleDefinition* pdef = trk->GetDefinition();
	const int tid = trk->GetTrackID();
	const int pid = pdef->GetPDGEncoding();
	const int q   = (int)pdef->GetPDGCharge();
	const G4ThreeVector& vert = trk->GetVertexPosition();
	const G4ThreeVector& pxyz = trk->GetMomentum();
	const double ene = trk->GetTotalEnergy();

	int procCode = 999;
	const G4VProcess* cproc = trk->GetCreatorProcess();
	if (cproc) {
		auto itP = procIdCache.find(cproc);
		if (__builtin_expect(itP != procIdCache.end(), 1)) {
			procCode = itP->second;
		} else {
			procCode = processID(cproc->GetProcessName());
			procIdCache.emplace(cproc, procCode);
		}
	}
	static const string kScintMat = "scintillator";
	const G4Material* mat = pv->GetLogicalVolume()->GetMaterial();
	const string& materialName = mat ? mat->GetName() : kScintMat;

	vector<identifier> VID = det.identity;
	for (size_t i = 0; i < VID.size(); ++i) {
		VID[i].time       = ctime;
		VID[i].TimeWindow = SDID.timeWindow;
		VID[i].TrackId    = tid;
	}
	if (!VID.empty()) VID.back().id_sharing = 1;

	const uint64_t hkey = hashIdentifiers(VID);
	MHit* thisHit = nullptr;
	auto itB = hitBuckets.find(hkey);
	if (itB != hitBuckets.end()) {
		for (MHit* cand : itB->second) {
			if (matchIdentifiersFast(cand->GetIdRef(), VID)) {
				thisHit = cand;
				break;
			}
		}
	}

	if (thisHit == nullptr) {
		thisHit = new MHit();
		thisHit->SetPos(xyz);
		thisHit->SetLPos(Lxyz);
		thisHit->SetVert(vert);
		thisHit->SetTime(ctime);
		thisHit->SetEdep(edep);
		thisHit->SetDx(10.0 * CLHEP::mm);
		thisHit->SetMom(pxyz);
		thisHit->SetE(ene);
		thisHit->SetTrackId(tid);
		thisHit->SetDetector(&det);
		thisHit->SetId(VID);
		thisHit->SetPID(pid);
		thisHit->SetCharge(q);
		thisHit->SetMatName(materialName);
		thisHit->SetProcID(procCode);
		thisHit->SetSDID(SDID);
		thisHit->SetMgnf(0.0);
		hitCollection->insert(thisHit);
		hitBuckets[hkey].push_back(thisHit);
	} else {
		thisHit->SetPos(xyz);
		thisHit->SetLPos(Lxyz);
		thisHit->SetVert(vert);
		thisHit->SetTime(ctime);
		thisHit->SetEdep(edep);
		thisHit->SetDx(10.0 * CLHEP::mm);
		thisHit->SetMom(pxyz);
		thisHit->SetE(ene);
		thisHit->SetTrackId(tid);
		thisHit->SetPID(pid);
		thisHit->SetCharge(q);
		thisHit->SetMatName(materialName);
		thisHit->SetProcID(procCode);
		thisHit->SetMgnf(0.0);
	}
}

void sensitiveDetector::EndOfEvent(G4HCofThisEvent*)
{
	int nhitC = hitCollection->GetSize();
	if (!nhitC) return;

	if (__builtin_expect(hasNoise, 0)) {
		vector<MHit*> noiseHits = ProcessHitRoutine->electronicNoise();
		for (unsigned int h = 0; h < noiseHits.size(); h++)
			hitCollection->insert(noiseHits[h]);
	}

	if (__builtin_expect(verbosity > 2 && nhitC, 0)) {
		cout << endl;
		cout << hd_msg3 << " Hit Collections <" << HCname << ">: " << nhitC << " hits." << endl;
		for (int i = 0; i < nhitC; i++) {
			MHit* aHit = (*hitCollection)[i];
			const string& vname = aHit->GetIdRef().back().name;
			if (verbosity > 5 || (hasCatch && vname.find(catch_v) != string::npos)) {
				cout << hd_msg3 << " Hit " << i + 1 << " --  total number of steps this hit: " << aHit->GetPosRef().size() << endl;
				cout << aHit->GetId();
				double Etot = 0;
				for (double e : aHit->GetEdepRef()) Etot += e;
				cout << "   Total energy deposited: " << Etot/MeV << " MeV" << endl;
			}
		}
	}
}

MHit* sensitiveDetector::find_existing_hit(vector<identifier> PID)
{
	const uint64_t hkey = hashIdentifiers(PID);
	auto itB = hitBuckets.find(hkey);
	if (itB != hitBuckets.end()) {
		for (MHit* cand : itB->second) {
			if (matchIdentifiersFast(cand->GetIdRef(), PID)) return cand;
		}
	}
	return nullptr;
}

int sensitiveDetector::processID(string procName)
{
	if(procName == "eIoni")                 return 1;
	if(procName == "compt")                 return 2;
	if(procName == "eBrem")                 return 3;
	if(procName == "phot")                  return 4;
	if(procName == "conv")                  return 5;
	if(procName == "annihil")               return 6;
	if(procName == "photonNuclear")         return 7;
	if(procName == "electronNuclear")       return 8;
	if(procName == "positronNuclear")       return 9;
	if(procName == "CoulombScat")           return 10;
	if(procName == "Cerenkov")              return 11;
	if(procName == "Scintillation")         return 12;
	if(procName == "SynRad")                return 13;
	if(procName == "SynchrotronRadiation")  return 14;
	if(procName == "hadElastic")            return 20;
	if(procName == "hBrems")                return 21;
	if(procName == "hIoni")                 return 22;
	if(procName == "hPairProd")             return 23;
	if(procName == "protonInelastic")       return 30;
	if(procName == "neutronInelastic")      return 31;
	if(procName == "nCapture")              return 32;
	if(procName == "anti_neutronInelastic") return 33;
	if(procName == "anti_protonInelastic")  return 34;
	if(procName == "hBertiniCaptureAtRest") return 35;
	if(procName == "pi-Inelastic")          return 40;
	if(procName == "pi+Inelastic")          return 41;
	if(procName == "Decay")                 return 50;
	if(procName == "DecayWithSpin")         return 51;
	if(procName == "muIoni")                return 60;
	if(procName == "muPairProd")            return 61;
	if(procName == "muBrems")               return 62;
	if(procName == "muonNuclear")           return 63;
	if(procName == "muMinusCaptureAtRest")  return 64;
	if(procName == "kaon-Inelastic")        return 70;
	if(procName == "kaon+Inelastic")        return 71;
	if(procName == "kaon0Inelastic")        return 72;
	if(procName == "kaon0LInelastic")       return 73;
	if(procName == "kaon0SInelastic")       return 74;
	if(procName == "alphaInelastic")        return 80;
	if(procName == "He3Inelastic")          return 81;
	if(procName == "lambdaInelastic")       return 90;
	if(procName == "sigma-Inelastic")       return 100;
	if(procName == "dInelastic")            return 110;
	if(procName == "ionIoni")               return 120;
	if(procName == "ionInelastic")          return 121;
	if(procName == "tInelastic")            return 130;
	if(procName == "xi0Inelastic")          return 140;
	if(procName == "omega-Inelastic")       return 150;
	if(procName == "na")                    return 999;
	if(verbosity > 0)
		cout << " Warning: process name " << procName << " not catalogued." << endl;
	return 999;
}
