// G4 headers
#include "G4Event.hh"
#include "G4RunManager.hh"
#include "G4Trajectory.hh"
#include "G4UImanager.hh"

// gemc headers
#include "MEventAction.h"
#include "Hit.h"
#include "warp_profiler.h"

// mlibrary
#include "frequencySyncSignal.h"

// c++
#include <iostream>
using namespace std;

// CLHEP units
#include "CLHEP/Units/PhysicalConstants.h"
using namespace CLHEP;

// ccdb
#include <CCDB/Calibration.h>
#include <CCDB/Model/Assignment.h>
#include <CCDB/CalibrationGenerator.h>
using namespace ccdb;

// return original track id of a vector of tid
vector<int> MEventAction::vector_otids(vector<int> tids) {
	vector<int> otids;
	for (unsigned int t = 0; t < tids.size(); t++) {
		if (hierarchy.find(tids[t]) != hierarchy.end())
			otids.push_back(hierarchy[tids[t]]);
		else
			otids.push_back(0);
	}
	return otids;
}


// the following functions return the pid, mpid and charges vector<int> from a map<int, TInfos>
vector<int> vector_zint(int size) {
	vector<int> zints;
	for (int t = 0; t < size; t++)
		zints.push_back(0);

	return zints;
}

vector<G4ThreeVector> vector_zthre(int size) {
	vector<G4ThreeVector> zthre;
	for (int t = 0; t < size; t++)
		zthre.push_back(G4ThreeVector(0, 0, 0));

	return zthre;
}

vector<int> vector_mtids(const map<int, TInfos>& tinfos, const vector<int>& tids) {
	vector<int> mtids;
	mtids.reserve(tids.size());
	for (unsigned int t = 0; t < tids.size(); t++) {
		auto it = tinfos.find(tids[t]);
		mtids.push_back(it != tinfos.end() ? it->second.mtid : 0);
	}
	return mtids;
}

vector<int> vector_mpids(const map<int, TInfos>& tinfos, const vector<int>& tids) {
	vector<int> mpids;
	mpids.reserve(tids.size());
	for (unsigned int t = 0; t < tids.size(); t++) {
		auto it = tinfos.find(tids[t]);
		mpids.push_back(it != tinfos.end() ? it->second.mpid : 0);
	}
	return mpids;
}

vector<G4ThreeVector> vector_mvert(const map<int, TInfos>& tinfos, const vector<int>& tids) {
	vector<G4ThreeVector> mvert;
	mvert.reserve(tids.size());
	for (unsigned int t = 0; t < tids.size(); t++) {
		auto it = tinfos.find(tids[t]);
		mvert.push_back(it != tinfos.end() ? it->second.mv : G4ThreeVector(0,0,0));
	}
	return mvert;
}

MEventAction::MEventAction(goptions opts, map<string, double> gpars) {
	gemcOpt            = opts;
	hd_msg             = gemcOpt.optMap["LOG_MSG"].args + " Event Action: >> ";
	Modulo             = (int)gemcOpt.optMap["PRINT_EVENT"].arg;
	VERB               = gemcOpt.optMap["EVENT_VERBOSITY"].arg;
	catch_v            = gemcOpt.optMap["CATCH"].args;
	hasCatch           = (!catch_v.empty() && catch_v != "none" && catch_v != "no");
	SAVE_ALL_MOTHERS   = (int)gemcOpt.optMap["SAVE_ALL_MOTHERS"].arg;
	SAVE_ALL_ANCESTORS = (int)gemcOpt.optMap["SAVE_ALL_ANCESTORS"].arg;
	gPars              = gpars;
	MAXP               = (int)gemcOpt.optMap["NGENP"].arg;
	FILTER_HITS        = (int)gemcOpt.optMap["FILTER_HITS"].arg;
	FILTER_HADRONS     = (int)gemcOpt.optMap["FILTER_HADRONS"].arg;
	FILTER_HIGHMOM     = (int)gemcOpt.optMap["FILTER_HIGHMOM"].arg;
	SKIPREJECTEDHITS   = (int)gemcOpt.optMap["SKIPREJECTEDHITS"].arg;
	rw                 = runWeights(opts);

	WRITE_ALLRAW = replaceCharInStringWithChars(gemcOpt.optMap["ALLRAWS"].args, ",", "  ");
	WRITE_INTRAW = replaceCharInStringWithChars(gemcOpt.optMap["INTEGRATEDRAW"].args, ",", "  ");
	WRITE_INTDGT = replaceCharInStringWithChars(gemcOpt.optMap["INTEGRATEDDGT"].args, ",", "  ");
	SIGNALVT     = replaceCharInStringWithChars(gemcOpt.optMap["SIGNALVT"].args, ",", "  ");
	RFSETUP      = replaceCharInStringWithChars(gemcOpt.optMap["RFSETUP"].args, ",", "  ");
	RFSTART      = replaceCharInStringWithChars(gemcOpt.optMap["RFSTART"].args, ",", "  ");
	fastMCMode   = gemcOpt.optMap["FASTMCMODE"].arg; // fast mc = 2 will increase prodThreshold and maxStep to 5m

	requestedNevents = (long int)gemcOpt.optMap["N"].arg;
	ntoskip          = gemcOpt.optMap["SKIPNGEN"].arg;
	last_runno       = -99;


	// fastMC mode will set SAVE_ALL_MOTHERS to 1
	// a bit cluncky for now
	if (fastMCMode > 0) {
		SAVE_ALL_MOTHERS = 1;
	}

	// SAVE_ALL_ANCESTORS will set SAVE_ALL_MOTHERS to nonzero
	if (SAVE_ALL_ANCESTORS && (SAVE_ALL_MOTHERS == 0)) {
		SAVE_ALL_MOTHERS = 1;
	}
	tsampling  = get_number(get_info(gemcOpt.optMap["TSAMPLING"].args).front());
	nsamplings = get_number(get_info(gemcOpt.optMap["TSAMPLING"].args).back());

	if (SAVE_ALL_MOTHERS > 1) {
		lundOutput = new ofstream("background.dat");
		cout << " > Opening background.dat file to save background particles in LUND format." << endl;
	}

	evtN = gemcOpt.optMap["EVTN"].arg;

	// background hits
	backgroundHits = nullptr;
	BGFILE         = gemcOpt.optMap["MERGE_BGHITS"].args;

	// there's no check that the map is built correctly
	if (BGFILE != "no") {
		backgroundHits = new GBackgroundHits(BGFILE, requestedNevents, VERB);
	}

	backgroundEventNumber.clear();

	// SAVE_SELECTED parameters
	string arg = gemcOpt.optMap["SAVE_SELECTED"].args;
	if (arg == "" || arg == "no") {
		ssp.enabled = false;
	}
	else {
		vector<string> values;
		string         units;
		values = get_info(gemcOpt.optMap["SAVE_SELECTED"].args, string(",\""));
		if (values.size() == 5 || values.size() == 6) {
			ssp.enabled   = true;
			ssp.targetId  = values[0];
			ssp.tIdsize   = ssp.targetId.size();
			ssp.targetPid = get_number(values[1]);
			ssp.lowLim    = get_number(values[2]);
			ssp.hiLim     = get_number(values[3]);
			ssp.variable  = values[4];
			if (values.size() == 5)
				ssp.dir = "./";
			else {
				ssp.dir = values[5];
				if (ssp.dir[ssp.dir.size() - 1] != '/') ssp.dir += "/";
			}
#ifdef WIN32
			std::replace(ssp.dir.begin(), ssp.dir.end(), '/', '\\');
#endif
			G4RunManager::GetRunManager()->SetRandomNumberStore(true);
			G4RunManager::GetRunManager()->SetRandomNumberStoreDir(ssp.dir);
		}
	}


	if (RFSETUP == "clas12_ccdb") {
		setup_clas12_RF(rw.getRunNumber(evtN));
	}
	else if (RFSETUP != "no") {
		rfvalue_strings = getStringVectorFromString(RFSETUP);
		set_and_show_rf_setup();
	}
}

MEventAction::~MEventAction() {
	if (SAVE_ALL_MOTHERS > 1)
		lundOutput->close();
	for (auto& kv : cachedHitProcesses) delete kv.second;
	cachedHitProcesses.clear();
	if (cachedOutputFactory) { delete cachedOutputFactory; cachedOutputFactory = nullptr; }
}

void MEventAction::BeginOfEventAction(const G4Event* evt) {
	G4RunManager* runManager = G4RunManager::GetRunManager();;
	if (gen_action->isFileOpen() == false) {
		runManager->AbortRun();
		cout << " No more events in the input file." << endl;
		return;
	}

	MPrimaryGeneratorAction* pga = (MPrimaryGeneratorAction*)(runManager->GetUserPrimaryGeneratorAction());
	if (pga->doneRerun())
		return;
	if (pga->isRerun())
		evtN = pga->rerunEvent();

	rw.getRunNumber(evtN);
	bgMap.clear();
	if (trkAction) trkAction->Clear();

	static int lastEvtN = -1;
	if (evtN > lastEvtN && evtN % Modulo == 0) {
		cout << hd_msg << " Begin of event " << evtN << "  Run Number: " << rw.runNo;
		if (rw.isNewRun) {
			cout << " (new) ";
			G4Random::getTheGenerator()->showEngineStatus();
		}
		if (VERB > 1) {
			G4Random::getTheGenerator()->showEngineStatus();
		}
		cout << endl;
		lastEvtN = evtN;
	}


	// background hits:
	// checking the whole hit map
	if (VERB > 4) {
		if (backgroundHits != nullptr) {
			for (auto sDet : SeDe_Map) {
				map<int, vector<BackgroundHit*>>* backgroundHitsEventMap = backgroundHits->getBackgroundForSystem(
					sDet.first);
				if (backgroundHitsEventMap != nullptr) {
					for (auto bgHits : (*backgroundHitsEventMap)) {
						if (bgHits.first == evtN) {
							cout << " >>> Background hits for detector " << sDet.first << ", event number: " << bgHits.
								first << endl;
							for (auto bgh : bgHits.second) {
								cout << *bgh << endl;
							}
						}
					}
				}
			}
		}
	}
	ssp.decision = false; // default is don't save RNG
}

void MEventAction::EndOfEventAction(const G4Event* evt) {
	auto& wp = WarpProfiler::instance();
	uint64_t _eoe_t0 = __builtin_expect(wp.enabled, 0) ? WarpProfiler::now_ns() : 0;
	if (__builtin_expect(wp.enabled, 0)) {
		wp.n_events++;
		if (auto* tc = evt->GetTrajectoryContainer()) {
			wp.total_trajectories += tc->size();
			for (size_t i = 0; i < tc->size(); ++i) {
				if (auto* tr = (*tc)[i]) wp.total_traj_points += tr->GetPointEntries();
			}
		}
	}
	if ((gen_action->isFileOpen() == false) ||
		(gen_action->doneRerun() == true))
		return;

	// completely skip the event
	// (still need to increase event number)
	if (evtN <= ntoskip) {
		evtN++;
		return;
	}

	MHitCollection* MHC;

	// if FILTER_HITS is set, checking if there are any hits
	if (FILTER_HITS) {
		int anyHit = 0;
		for (map<string, sensitiveDetector*>::iterator it = SeDe_Map.begin(); it != SeDe_Map.end(); it++) {
			MHC = it->second->GetMHitCollection();
			if (MHC) anyHit += MHC->GetSize();
		}

		// stop here if there are no hits and FILTER_HITS is set
		if (anyHit == 0) return;
	}


	// if FILTER_HADRONS is set, checking if there are any (matching) hadrons
	if (FILTER_HADRONS == 1 || abs(FILTER_HADRONS) > 99) {
		int foundHad = 0;
		for (map<string, sensitiveDetector*>::iterator it = SeDe_Map.begin(); it != SeDe_Map.end(); it++) {
			MHC = it->second->GetMHitCollection();
			if (MHC) {
				for (int h = 0; h < MHC->GetSize(); h++) {
					vector<int> pids = (*MHC)[h]->GetPIDs();
					for (vector<int>::const_iterator pit = pids.begin(); pit != pids.end(); pit++) {
						if ((FILTER_HADRONS == 1 && abs(*pit) > 99) || *pit == FILTER_HADRONS) {
							foundHad = 1;
							break;
						}
					}
				}
			}
		}

		// stop here if there are no hadrons and FILTER_HADRONS is set
		if (not foundHad) return;
	}

	// if FILTER_HIGHMOM is set, checking if there is  any high mom hits
	if (FILTER_HIGHMOM != 0) {
		int foundHighmom = 0;
		for (map<string, sensitiveDetector*>::iterator it = SeDe_Map.begin(); it != SeDe_Map.end(); it++) {
			MHC = it->second->GetMHitCollection();
			if (MHC) {
				for (int h = 0; h < MHC->GetSize(); h++) {
					vector<G4ThreeVector> mmts = (*MHC)[h]->GetMoms();
					for (unsigned int t = 0; t < mmts.size(); t++) {
						// 		      	cout << "mom " << mmts[t].mag() << endl;
						if (mmts[t].mag() > FILTER_HIGHMOM) {
							// 		      	cout << "mom " << mmts[t].mag() << endl;
							foundHighmom = 1;
							break;
						}
					}
				}
			}
		}

		// stop here if there are no  any high mom hits
		if (not foundHighmom) return;
	}

	if (evtN % Modulo == 0 && VERB > 0) {
		cout << hd_msg << " EndOfEventAction for event number " << evtN << ",  Run Number: " << rw.runNo << endl;
	}

	// Warp fast-path: use compact flat MTrackingAction table (O(1) lookup, ZERO G4TrajectoryPoint bloat!)
	const bool useFastTrackTable = (SAVE_ALL_MOTHERS && trkAction && trkAction->Enabled() && trkAction->MaxTrackID() > 0);
	set<int> track_db;
	map<int, TInfos> tinfos;
	set<int>::iterator it;
	G4TrajectoryContainer* trajectoryContainer = nullptr;
	set<int> track_db2;

	if (useFastTrackTable) {
		const auto& tracks = trkAction->Tracks();
		const int maxTid = trkAction->MaxTrackID();
		if ((int)origTidCache.size() <= maxTid) origTidCache.resize(maxTid + 1, 0);
		for (int tid = 1; tid <= maxTid; ++tid) {
			if (!tracks[tid].valid) { origTidCache[tid] = 0; continue; }
			int p = tracks[tid].mtid;
			if (p == 0) origTidCache[tid] = tid;
			else if (p > 0 && p < tid && origTidCache[p] > 0) origTidCache[tid] = origTidCache[p];
			else {
				int cur = tid;
				int guard = 0;
				while (cur > 0 && cur <= maxTid && tracks[cur].valid && tracks[cur].mtid != 0 && guard++ < 10000) {
					cur = tracks[cur].mtid;
				}
				origTidCache[tid] = cur;
			}
		}
		if (SAVE_ALL_MOTHERS > 1 || SAVE_ALL_ANCESTORS) {
			for (auto itSD = SeDe_Map.begin(); itSD != SeDe_Map.end(); ++itSD) {
				MHC = itSD->second->GetMHitCollection();
				if (!MHC) continue;
				for (size_t h = 0; h < MHC->GetSize(); ++h) {
					const auto& tids = (*MHC)[h]->GetTIdsRef();
					if (SAVE_ALL_ANCESTORS) {
						for (int tid : tids) if ((*MHC)[h]->isBackgroundHit == 0) track_db2.insert(tid);
					}
					if (SAVE_ALL_MOTHERS > 1) {
						const auto& pids = (*MHC)[h]->GetPIDsRef();
						const auto& vtxs = (*MHC)[h]->GetPosRef();
						const auto& mmts = (*MHC)[h]->GetMomsRef();
						const auto& tims = (*MHC)[h]->GetTimeRef();
						for (size_t t = 0; t < tids.size(); ++t)
							if (bgMap.find(tids[t]) == bgMap.end())
								bgMap[tids[t]] = BGParts(pids[t], tims[t], vtxs[t], mmts[t]);
					}
				}
			}
			if (SAVE_ALL_MOTHERS > 2) {
				vector<int> bgtIDs;
				for (auto& kv : bgMap) bgtIDs.push_back(kv.first);
				for (int daughter : bgtIDs) {
					int momCheck = (daughter > 0 && daughter <= maxTid && tracks[daughter].valid) ? tracks[daughter].mtid : 0;
					while (momCheck > 0 && momCheck <= maxTid && tracks[momCheck].valid) {
						if (bgMap.find(momCheck) != bgMap.end()) { bgMap.erase(daughter); break; }
						momCheck = tracks[momCheck].mtid;
					}
				}
			}
		}
	} else if (SAVE_ALL_MOTHERS) {
		for (map<string, sensitiveDetector*>::iterator itSD = SeDe_Map.begin(); itSD != SeDe_Map.end(); itSD++) {
			MHC = itSD->second->GetMHitCollection();
			if (MHC) {
				for (size_t h = 0; h < MHC->GetSize(); h++) {
					const auto& tids = (*MHC)[h]->GetTIdsRef();
					for (size_t t = 0; t < tids.size(); t++)
						if ((*MHC)[h]->isBackgroundHit == 0) track_db.insert(tids[t]);
				}
			}
		}
		track_db2 = track_db;
		trajectoryContainer = evt->GetTrajectoryContainer();
		momDaughter.clear();
		if (trajectoryContainer) {
			unordered_map<int, G4Trajectory*> trajById;
			trajById.reserve(trajectoryContainer->size());
			for (size_t i = 0; i < trajectoryContainer->size(); ++i) {
				auto* trj = (G4Trajectory*)(*trajectoryContainer)[i];
				int tid = trj->GetTrackID();
				trajById[tid] = trj;
				momDaughter[tid] = trj->GetParentID();
			}
			for (int tid : track_db) {
				auto itT = trajById.find(tid);
				if (itT != trajById.end()) {
					int mtid = itT->second->GetParentID();
					TInfos ti(mtid);
					if (mtid != 0) {
						auto itM = trajById.find(mtid);
						if (itM != trajById.end()) {
							ti.mpid = itM->second->GetPDGEncoding();
							ti.mv   = itM->second->GetPoint(0)->GetPosition();
						}
					}
					tinfos[tid] = ti;
				}
			}
			for (auto& kv : momDaughter) {
				int ancestor = kv.first;
				if (momDaughter[ancestor] == 0) hierarchy[kv.first] = kv.first;
				while (momDaughter[ancestor] != 0) {
					hierarchy[kv.first] = momDaughter[ancestor];
					ancestor = momDaughter[ancestor];
				}
			}
		}
	}

	if (__builtin_expect(wp.enabled, 0)) wp.mothers_ns += (WarpProfiler::now_ns() - _eoe_t0);

	// Making sure the output routine exists in the ProcessOutput map
	// If no output selected, or HitProcess not found, end current event
	map<string, outputFactoryInMap>::iterator ito = outputFactoryMap->find(outContainer->outType);
	if (ito == outputFactoryMap->end()) {
		if (outContainer->outType != "no") {
			cout << hd_msg << " Warning: output type <" << outContainer->outType
				<< "> is not registered in the outContainerput Factory. " << endl
				<< "      This event will not be written out." << endl;
		}
		evtN++;
		return;
	}
	outputFactory* processOutputFactory = getOutputFactory(outputFactoryMap, outContainer->outType);


	// Header Bank contains event number
	// Need to change this to read DB header bank
	map<string, double> header;
	header["runNo"]    = rw.runNo;
	header["evn"]      = evtN;
	header["evn_type"] = -1; // physics event. Negative is MonteCarlo event
	header["beamPol"]  = gen_action->getBeamPol();

	// write event header bank
	processOutputFactory->writeHeader(outContainer, header, getBankFromMap("header", banksMap));

	// user header should be in a different tag than the normal header
	// for now, we're ok
	// assuming 100 user vars max
	map<string, double> userHeader;
	for (unsigned i = 0; i < gen_action->headerUserDefined.size(); i++) {
		string tmp = "userVar";
		if (i < 9) tmp += "00";
		else if (i < 99) tmp += "0";

		tmp += to_string(i + 1);

		userHeader[tmp] = gen_action->headerUserDefined[i];
	}

	// write event header bank
	processOutputFactory->writeUserInfoseHeader(outContainer, userHeader);

	// write RF bank if present
	// do not write in FASTMC mode
	if (RFSETUP != "no" && fastMCMode == 0) {
		double additionalTime = 0;

		vector<string> rfstartoption = getStringVectorFromString(RFSTART);
		// 4 options means we're in eventVertex case
		if (rfstartoption.size() == 4) {
			// verifying that we're in the eventVertex case
			if (rfstartoption[0] == "eventVertex") {
				G4ThreeVector referenceRFPosition(get_number(rfstartoption[1]), get_number(rfstartoption[2]),
												  get_number(rfstartoption[3]));
				G4ThreeVector firstParticleVertex = evt->GetPrimaryVertex(0)->GetPosition();
				additionalTime                    = (firstParticleVertex - referenceRFPosition).mag() / mm / 299.792;
				// speed of light in mm / ns
				if (firstParticleVertex.z() > referenceRFPosition.z()) additionalTime = -additionalTime;
			}
		}

		CLHEP::HepRandomEngine* currentEngine = CLHEP::HepRandom::getTheEngine();

		// this should be an array of longs describing the engine status
		// the first two elements are
		const long* engineStatus = currentEngine->getSeeds();

		int g4rseed = engineStatus[2];
		if (g4rseed == 0) {
			cout << "Error: engineStatus third element is 0" << endl;
			exit(1);
		}

		// getting time window
		string rfsetup_string = to_string(g4rseed) + " " + to_string(gen_action->getTimeWindow()) + " ";

		// getting start time of the event
		// rfsetup_string += to_string(gen_action->getStartTime()) + " " ;
		rfsetup_string += to_string(gen_action->getStartTime() + additionalTime) + " ";

		if (RFSETUP == "clas12_ccdb") {
			setup_clas12_RF(rw.runNo);
		}

		for (unsigned i = 0; i < rfvalue_strings.size(); i++) {
			rfsetup_string += rfvalue_strings[i] + " ";
		}

		FrequencySyncSignal rfs(rfsetup_string);
		processOutputFactory->writeRFSignal(outContainer, rfs, getBankFromMap("rf", banksMap));

		if (VERB > 1) {
			cout << rfs << endl;
		}
	}

	// Getting Generated Particles info
	// Are these loops necessary, revisit later1
	vector<generatedParticle> MPrimaries;
	for (int pv = 0; pv < evt->GetNumberOfPrimaryVertex() && pv < MAXP; pv++) {
		generatedParticle Mparticle;
		G4PrimaryVertex*  MPV = evt->GetPrimaryVertex(pv);
		Mparticle.vertex      = MPV->GetPosition();
		double thisTime       = MPV->GetT0();
		int    thisMult       = MPV->GetNumberOfParticle();

		for (int pp = 0; pp < MPV->GetNumberOfParticle() && pv < MAXP; pp++) {
			G4PrimaryParticle* PP  = MPV->GetPrimary(pp);
			Mparticle.momentum     = PP->GetMomentum();
			Mparticle.PID          = PP->GetPDGcode();
			Mparticle.time         = thisTime;
			Mparticle.multiplicity = thisMult;
		}
		MPrimaries.push_back(Mparticle);
	}

	if (SAVE_ALL_MOTHERS > 1) {
		saveBGPartsToLund();
	}

	if (VERB > 4) {
		for (unsigned pi = 0; pi < MPrimaries.size(); pi++) {
			cout << " Particle " << pi + 1 << " has " << MPrimaries[pi].pSum.size() << " particle summaries:" << endl;
			for (unsigned ss = 0; ss < MPrimaries[pi].pSum.size(); ss++) {
				cout << " \t det: " << MPrimaries[pi].pSum[ss].dname <<
					"  Etot: " << MPrimaries[pi].pSum[ss].etot <<
					"  time: " << MPrimaries[pi].pSum[ss].t << endl;
			}
			cout << endl;
		}
	}


	map<int, vector<hitOutput>> hit_outputs_from_AllSD;
	map<string, vector<int>>    hit_skipped_for_detector;

	// loop over sensitive detectors
	// if there are hits, process them and/or write true infos out
	for (map<string, sensitiveDetector*>::iterator it = SeDe_Map.begin(); it != SeDe_Map.end(); it++) {
		int nhits                           = 0;
		MHC                                 = it->second->GetMHitCollection();
		hit_skipped_for_detector[it->first] = vector<int>();

		// adding background if existing
		// adding background noise to hits
		vector<BackgroundHit*> currentBackground = getNextBackgroundEvent(it->first);
		for (auto bgh : currentBackground) {
			if (bgh != nullptr) {
				if (MHC)
					MHC->insert(new MHit(bgh->energy, bgh->timeFromEventStart, bgh->nphe, bgh->identity));
			}
		}

		if (MHC) nhits = MHC->GetSize();

		// The same ProcessHit Routine must apply to all the hits  in this HitCollection.
		// Instantiating the ProcessHitRoutine only once for the first hit.
		// this conditions applies to digitization and true information processing
		if (nhits) {
			string hitType = it->first;

			HitProcess* hitProcessRoutine = nullptr;
			auto itHP = cachedHitProcesses.find(hitType);
			if (itHP != cachedHitProcesses.end()) {
				hitProcessRoutine = itHP->second;
			} else {
				hitProcessRoutine = getHitProcess(hitProcessMap, hitType);
				if (!hitProcessRoutine) return;
				if (fastMCMode == 0 || fastMCMode > 9) {
					hitProcessRoutine->init(hitType, gemcOpt, gPars);
				}
				cachedHitProcesses[hitType] = hitProcessRoutine;
				cachedHitProcessRunNo[hitType] = -999999;
			}
			hitProcessRoutine->writeHit = true;

			// geant4 integrated digitized information
			// by default they are all ENABLED
			// user can disable them one by one
			// using the INTEGRATEDDGT option
			// for FASTMC mode, do not digitize the info
			vector<hitOutput> allDgtOutput;

			// the digitization routine may decide to skip writing events.
			// keeping the hit number in a vector so we can skip the event writing for the true information as well
			vector<int> hitsToSkip;

			// creating summary information for each generated particle
			for (unsigned pi = 0; pi < MPrimaries.size(); pi++) {
				MPrimaries[pi].pSum.push_back(summaryForParticle("na"));
				if (fastMCMode > 0) {
					MPrimaries[pi].fastMC.push_back(fastMCForParticle("na"));
				}
			}


			for (int h = 0; h < nhits; h++) {
				MHit* aHit = (*MHC)[h];

				// mother particle infos (O(1) flat table lookup!)
				if (SAVE_ALL_MOTHERS) {
					const auto& tids = aHit->GetTIdsRef();
					const size_t nsteps = tids.size();
					vector<int> otids(nsteps, 0);
					if (useFastTrackTable) {
						const auto& tracks = trkAction->Tracks();
						const int maxTid = trkAction->MaxTrackID();
						vector<int> mtids(nsteps, 0);
						vector<int> mpids(nsteps, 0);
						vector<G4ThreeVector> mverts(nsteps, G4ThreeVector(0, 0, 0));
						for (size_t s = 0; s < nsteps; ++s) {
							int tid = tids[s];
							if (tid > 0 && tid <= maxTid && tracks[tid].valid) {
								otids[s] = origTidCache[tid];
								int mtid = tracks[tid].mtid;
								mtids[s] = mtid;
								if (mtid > 0 && mtid <= maxTid && tracks[mtid].valid) {
									mpids[s] = tracks[mtid].pid;
									mverts[s] = tracks[mtid].vtx;
								}
							}
						}
						aHit->SetmTrackIds(std::move(mtids));
						aHit->SetoTrackIds(otids);
						aHit->SetmPIDs(std::move(mpids));
						aHit->SetmVerts(std::move(mverts));
					} else {
						otids = vector_otids(tids);
						aHit->SetmTrackIds(vector_mtids(tinfos, tids));
						aHit->SetoTrackIds(otids);
						aHit->SetmPIDs(vector_mpids(tinfos, tids));
						aHit->SetmVerts(vector_mvert(tinfos, tids));
					}

					const auto& edeps = aHit->GetEdepRef();
					const auto& times = aHit->GetTimeRef();
					const size_t nPrim = MPrimaries.size();
					for (size_t pi = 0; pi < nPrim; pi++) {
						auto& ps = MPrimaries[pi].pSum.back();
						ps.nphe = (int)nsteps;
						if (fastMCMode > 0) {
							MPrimaries[pi].fastMC.back().pOrig  = aHit->GetMom();
							MPrimaries[pi].fastMC.back().pSmear = hitProcessRoutine->psmear(aHit->GetMom());
						}
						int hbp = 0;
						const int targetOtid = (int)pi + 1;
						for (size_t ss = 0; ss < edeps.size(); ss++) {
							if (otids[ss] == targetOtid) {
								ps.etot += edeps[ss];
								hbp++;
								if (ps.t < 0 || ps.t > times[ss])
									ps.t = times[ss];
							}
						}
						if (hbp) ps.stat++;
						if (ps.etot > 0 || ps.nphe > 0)
							ps.dname = hitType;
					}
				}
				else {
					// filling mother infos with zeros
					int                   thisHitSize = aHit->GetId().size();
					vector<int>           zint        = vector_zint(thisHitSize);
					vector<G4ThreeVector> zthre       = vector_zthre(thisHitSize);
					aHit->SetoTrackIds(zint);
					aHit->SetmTrackIds(zint);
					aHit->SetmPIDs(zint);
					aHit->SetmVerts(zthre);
				}
			}

			if (WRITE_INTDGT.find(hitType) == string::npos && (fastMCMode == 0 || fastMCMode > 9)) {
				if (cachedHitProcessRunNo[hitType] != rw.runNo) {
					hitProcessRoutine->initWithRunNumber(rw.runNo);
					cachedHitProcessRunNo[hitType] = rw.runNo;
				}

				for (int h = 0; h < nhits; h++) {
					hitOutput thisHitOutput;
					MHit*     aHit = (*MHC)[h];

					// calling integrateDgt will also set writeHit
					thisHitOutput.setDgtz(hitProcessRoutine->integrateDgt(aHit, h + 1));

					// include this hit. Users can set writeHit to false to avoid writing the hit
					// the hitProcessRoutine variable detectorThreshold could be used in integrateDgt
					if (hitProcessRoutine->writeHit) {
						allDgtOutput.push_back(thisHitOutput);
					}
					else {
						if (VERB > 4) {
							cout << " Event Action: hit " << h + 1 << " was rejected in " << hitType <<
								" digitization routine." << endl;
						}
						hitsToSkip.push_back(h);
						hit_skipped_for_detector[it->first].push_back(h);
					}

					if (__builtin_expect(VERB > 6 || (hasCatch && aHit->GetIdRef().back().name.find(catch_v) != string::npos), 0)) {
						cout << hd_msg << " Hit " << h + 1 << " --  total number of steps this hit: " << aHit->GetPos().
							size() << endl;
						cout << aHit->GetId();
						double Etot = 0;
						for (unsigned int e = 0; e < aHit->GetPos().size(); e++) Etot = Etot + aHit->GetEdep()[e];
						cout << "   Total energy deposited: " << Etot / MeV << " MeV" << endl;
					}
				}
				processOutputFactory->writeG4DgtIntegrated(outContainer, allDgtOutput, hitType, banksMap);
			} // end of geant4 integrated digitized information


			if (VERB > 4) {
				cout << " Event Action: detector " << it->first << " skipped " << hit_skipped_for_detector[it->first].
					size() << " hits" << endl;
			}

			// hitProcessRoutine cached across events
		}
	}

	// configuration contains:
	// number of hits in the hit collection for each sensitive detector
	map<string, double> configuration;
	for (map<string, sensitiveDetector*>::iterator it = SeDe_Map.begin(); it != SeDe_Map.end(); it++) {
		MHC = it->second->GetMHitCollection();

		if (MHC) {
			if (MHC->GetSize() > 0) {
				string hitType = it->first;

				if (WRITE_INTRAW.find(hitType) != string::npos || WRITE_INTRAW == "*") {
					configuration[hitType] = MHC->GetSize() - hit_skipped_for_detector[hitType].size();
				}
			}
		}
	}

	processOutputFactory->prepareEvent(outContainer, &configuration);

	for (map<string, sensitiveDetector*>::iterator it = SeDe_Map.begin(); it != SeDe_Map.end(); it++) {
		int nhits = 0;
		MHC       = it->second->GetMHitCollection();
		if (MHC) nhits = MHC->GetSize();
		if (nhits) {
			string hitType = it->first;

			const vector<int>& hitsToSkip = hit_skipped_for_detector[it->first];
			vector<uint8_t> isSkipped(nhits, 0);
			for (int idx : hitsToSkip) if (idx >= 0 && idx < nhits) isSkipped[idx] = 1;

			HitProcess* hitProcessRoutine = nullptr;
			auto itHP2 = cachedHitProcesses.find(hitType);
			if (itHP2 != cachedHitProcesses.end()) {
				hitProcessRoutine = itHP2->second;
			} else {
				hitProcessRoutine = getHitProcess(hitProcessMap, hitType);
				if (!hitProcessRoutine) return;
				cachedHitProcesses[hitType] = hitProcessRoutine;
			}

			// geant4 integrated raw information
			// by default they are all DISABLED
			// user can enable them one by one
			// using the INTEGRATEDRAW option

			bool WRITE_TRUE_INTEGRATED = 0;
			bool WRITE_TRUE_ALL        = 0;

			if (WRITE_INTRAW.find(hitType) != string::npos || WRITE_INTRAW == "*") WRITE_TRUE_INTEGRATED = 1;
			if (WRITE_ALLRAW.find(hitType) != string::npos || WRITE_ALLRAW == "*") WRITE_TRUE_ALL = 1;

			vector<hitOutput> allRawOutput;


			for (int h = 0; h < nhits; h++) {
				MHit* aHit = (*MHC)[h];

				// electronic noise hits disable? Why? TODO
				if (aHit->isElectronicNoise) {
					continue;
				}

				hitOutput thisHitOutput;


				if (fastMCMode == 0 || fastMCMode > 9) {
					thisHitOutput.setRaws(hitProcessRoutine->integrateRaw(aHit, h + 1, WRITE_TRUE_INTEGRATED));
				}

				if (WRITE_TRUE_ALL && (fastMCMode == 0 || fastMCMode > 9)) {
					thisHitOutput.setAllRaws(hitProcessRoutine->allRaws(aHit, h + 1));
				}

				if (SKIPREJECTEDHITS == 0) {
					allRawOutput.push_back(thisHitOutput);
				}
				else {
					if (!isSkipped[h]) {
						allRawOutput.push_back(thisHitOutput);
					}
					else {
						if (VERB > 4) {
							cout << " hit number " << h + 1 << " is rejected in " << hitType << endl;
						}
					}
				}


				if (__builtin_expect(VERB > 6 || (hasCatch && aHit->GetIdRef().back().name.find(catch_v) != string::npos), 0)) {
					cout << hd_msg << " Hit " << h + 1 << " --  total number of steps this hit: " << aHit->GetPos().
						size() << endl;
					cout << aHit->GetId();
					double Etot = 0;
					for (unsigned int e = 0; e < aHit->GetPos().size(); e++) Etot = Etot + aHit->GetEdep()[e];
					cout << "   Total energy deposited: " << Etot / MeV << " MeV" << endl;
				}
			}

			if (WRITE_TRUE_INTEGRATED) {
				processOutputFactory->writeG4RawIntegrated(outContainer, allRawOutput, hitType, banksMap);
			}

			// geant4 all raw information
			// by default they are all DISABLED
			// user can enable them one by one
			// using the ALLRAWS option
			if (WRITE_TRUE_ALL) {
				processOutputFactory->writeG4RawAll(outContainer, allRawOutput, hitType, banksMap);
			}

			// geant4 voltage versus time
			// by default they are all DISABLED
			// user can enable them one by one
			// using the SIGNALVT option
			if (SIGNALVT.find(hitType) != string::npos) {
				vector<hitOutput> allVTOutput;


				for (int h = 0; h < nhits; h++) {
					hitOutput thisHitOutput;

					MHit* aHit = (*MHC)[h];

					// process each step to produce a charge/time digitized information / step
					thisHitOutput.setChargeTime(hitProcessRoutine->chargeTime(aHit, h));

					vector<double> stepTimes   = thisHitOutput.getChargeTime()[3]; // time at electronics
					vector<double> stepCharges = thisHitOutput.getChargeTime()[2]; // charge at electronics
					vector<double> hardware    = thisHitOutput.getChargeTime()[5]; // crate/slot/channel

					map<int, int> vSignal;

					// crate, slot, channels as from translation table
					vSignal[0] = hardware[0]; // crate
					vSignal[1] = hardware[1]; // slot
					vSignal[2] = hardware[2]; // channel

					// Add comments what are these
					double pedestal_mean = hardware[3];
					double pedestal_sigm = hardware[4];

					for (unsigned ts = 0; ts < nsamplings; ts++) {
						double forTime = ts * tsampling;
						double voltage = 0;

						// create the voltage output based on the hit process
						// routine voltage(double charge, double time, double forTime)
						for (unsigned s = 0; s < stepTimes.size(); s++) {
							double stepTime   = stepTimes[s];
							double stepCharge = stepCharges[s];

							// cout<<"StepTime = "<<stepTime<<endl;
							// cout<<"StepCharge =  = "<<stepCharge<<endl;

							voltage += hitProcessRoutine->voltage(stepCharge, stepTime, forTime);

							//cout<<"setpCharge = "<<stepCharge<<endl;

							// cout << " hit " << h <<    "step " << s << "  time: " << stepTime
							// << "   charge " << stepCharge << "  voltage " << voltage << "  for time bunch " << ts << endl;
						}


						// Now pedestal should be calculated, Assume it is a Gaussian
						double pedestal = G4RandGauss::shoot(pedestal_mean, pedestal_sigm);

						// need conversion factor from double to int
						// the first 3 entries are crate/slot/channels above
						// the total signal is the pedestal + voltage (from actuall hit), here voltage is actually represents
						// FADC counts
						vSignal[ts + 3] = int(pedestal) + (int)voltage;
					}

					thisHitOutput.createQuantumS(vSignal);

					hit_outputs_from_AllSD[vSignal[0]].push_back(thisHitOutput);
					allVTOutput.push_back(thisHitOutput);

					// this is not written out yet

					string vname = aHit->GetId()[aHit->GetId().size() - 1].name;

					if (VERB > 6 || vname.find(catch_v) != string::npos) {
						cout << hd_msg << " Hit " << h + 1 << " --  total number of steps this hit: " << aHit->GetPos().
							size() << endl;
						cout << aHit->GetId();
						double Etot = 0;
						for (unsigned int e = 0; e < aHit->GetPos().size(); e++) Etot = Etot + aHit->GetEdep()[e];
						cout << "   Total energy deposited: " << Etot / MeV << " MeV" << endl;
					}
				}
				processOutputFactory->writeChargeTime(outContainer, allVTOutput, hitType, banksMap);

				// Event number (evtN) is needed in FADCMode1, therefore this is also passed as an argument
				//processOutputFactory->writeFADCMode1(outContainer, allVTOutput, evtN);
			}


			// Check whether to save RNG
			// saving it but disabling it for now due to the splitting of loops for raw and dgtz
			// if (ssp.enabled && ssp.decision == false) {
			// 	for (int h = 0; h < nhits; ++h) {
			// 		// Check if masked ID matches targetId
			// 		int id  = allDgtOutput[h].getIntDgtVar("id");
			// 		int id2 = id;
			// 		int j   = ssp.tIdsize - 1;
			//
			// 		for (; j >= 0; --j) {
			// 			if (ssp.targetId[j] != 'x' && id2 % 10 != atoi(ssp.targetId.substr(j, 1).c_str()))
			// 				break;
			// 			id2 /= 10;
			// 		}
			// 		if (j >= 0)
			// 			continue;
			//
			// 		// Check pid
			// 		int pid = allRawOutput[h].getIntRawVar("pid");
			// 		if (pid != ssp.targetPid)
			// 			continue;
			//
			// 		// Check given variable
			// 		double varval = allRawOutput[h].getIntRawVar(ssp.variable);
			// 		if (varval == -99)
			// 			varval = allDgtOutput[h].getIntDgtVar(ssp.variable);
			// 		if (varval == -99) {
			// 			cout << "Unknown variable " << ssp.variable << " for SAVE_SELECTED, exiting" << endl;
			// 			exit(0);
			// 		}
			//
			// 		if (varval >= ssp.lowLim && varval <= ssp.hiLim) {
			// 			ssp.decision = true;
			// 			break;
			// 		}
			// 	}
			// }

			// hitProcessRoutine cached across events
		}
	}

	processOutputFactory->writeFADCMode1(hit_outputs_from_AllSD, evtN);

	// writing out generated particle infos
	processOutputFactory->writeGenerated(outContainer, MPrimaries, banksMap, gen_action->userInfo);

	// For hits, store all ancestors

	if (SAVE_ALL_ANCESTORS) {
		vector<ancestorInfo> ainfo;
		set<int>             storedTraj;
		if (useFastTrackTable) {
			const auto& tracks = trkAction->Tracks();
			const int maxTid = trkAction->MaxTrackID();
			for (int tid0 : track_db2) {
				int tid = tid0;
				while (tid > 0 && tid <= maxTid && tracks[tid].valid && storedTraj.find(tid) == storedTraj.end()) {
					const auto& tr = tracks[tid];
					ancestorInfo ai;
					ai.pid = tr.pid; ai.tid = tid; ai.mtid = tr.mtid;
					ai.trackE = tr.ke; ai.p = tr.p; ai.vtx = tr.vtx;
					ainfo.push_back(ai);
					storedTraj.insert(tid);
					tid = tr.mtid;
				}
			}
		} else if (trajectoryContainer) for (unsigned int i = 0; i < trajectoryContainer->size(); i++) {
			G4Trajectory* trj = (G4Trajectory*)(*(evt->GetTrajectoryContainer()))[i];
			int           tid = trj->GetTrackID();
			it                = track_db2.find(tid);
			if (it != track_db2.end()) {
				// This trajectory tid is involved in a hit, store it and its ancestors
				while (tid > 0 && storedTraj.find(tid) == storedTraj.end()) {
					int          mtid = trj->GetParentID();
					ancestorInfo ai;
					ai.pid    = trj->GetPDGEncoding();
					ai.tid    = tid;
					ai.mtid   = mtid;
					ai.trackE = trj->GetInitialKineticEnergy();
					ai.p      = trj->GetInitialMomentum();
					ai.vtx    = trj->GetPoint(0)->GetPosition();
					ainfo.push_back(ai);
					storedTraj.insert(tid);

					// Find trajectory of the mother
					tid = 0;
					if (mtid > 0) {
						for (unsigned int ii = 0; ii < trajectoryContainer->size(); ii++) {
							trj = (G4Trajectory*)(*(evt->GetTrajectoryContainer()))[ii];
							if (trj->GetTrackID() == mtid) {
								tid = mtid;
								break;
							}
						}
					}
				}
			}
		}
		// write out ancestral trajectories
		processOutputFactory->writeAncestors(outContainer, ainfo, getBankFromMap("ancestors", banksMap));
	}


	uint64_t _wr_t0 = __builtin_expect(wp.enabled, 0) ? WarpProfiler::now_ns() : 0;
	processOutputFactory->writeEvent(outContainer);
	if (__builtin_expect(wp.enabled, 0)) {
		uint64_t _wr_t1 = WarpProfiler::now_ns();
		wp.write_event_ns += (_wr_t1 - _wr_t0);
		wp.end_of_event_ns += (_wr_t1 - _eoe_t0);
	}
	delete processOutputFactory;

	// Save RNG; can't use G4RunManager::GetRunManager()->rndmSaveThisEvent()
	// because GEANT doesn't know about GEMC run/event numbers
	if (ssp.decision) {
		G4String fileIn = ssp.dir + "currentEvent.rndm";

		std::ostringstream os;
		os << "run" << rw.runNo << "evt" << evtN
			<< ".rndm" << '\0';
		G4String fileOut = ssp.dir + os.str();

		G4String copCmd = "/control/shell cp " + fileIn + " " + fileOut;
		G4UImanager::GetUIpointer()->ApplyCommand(copCmd);
	}

	if (evtN % Modulo == 0 && VERB > 2) {
		cout << hd_msg << " End of Event " << evtN << " Routine..." << endl << endl;
	}

	// Increase event number. Notice: this is different than evt->GetEventID()
	evtN++;

	return;
}


void MEventAction::saveBGPartsToLund() {
	// for lund format see documentation at gemc.jlab.org:
	// https://gemc.jlab.org/gemc/html/documentation/generator/lund.html

	// this should work also for no hits, map size will be zero.

	*lundOutput << (int)bgMap.size() << "\t" << evtN << "\t 0 0 0 0 0 0 0 0 " << endl;

	int i = 1;
	for (map<int, BGParts>::iterator it = bgMap.begin(); it != bgMap.end(); it++)
		*lundOutput << i++ << "\t0\t1\t" << it->second.pid << "\t0\t" << it->first << "\t"
			<< it->second.p.x() / GeV << "\t" << it->second.p.y() / GeV << "\t" << it->second.p.z() / GeV << "\t" << it
			->second.time << "\t0\t"
			<< it->second.v.x() / cm << "\t" << it->second.v.y() / cm << "\t" << it->second.v.z() / cm << endl;
}


vector<BackgroundHit*> MEventAction::getNextBackgroundEvent(string forSystem) {
	if (backgroundHits != nullptr) {
		if (backgroundEventNumber.find(forSystem) == backgroundEventNumber.end()) {
			backgroundEventNumber[forSystem] = 1;
		}
		else {
			backgroundEventNumber[forSystem]++;
		}

		map<int, vector<BackgroundHit*>>* backgroundHitsEventMap = backgroundHits->getBackgroundForSystem(forSystem);

		if (backgroundHitsEventMap != nullptr) {
			// resetting numbering to first one if we reach end of map
			if (backgroundEventNumber[forSystem] == (int)backgroundHitsEventMap->size()) {
				backgroundEventNumber[forSystem] = 1;
			}

			if (backgroundHitsEventMap->find(backgroundEventNumber[forSystem]) != backgroundHitsEventMap->end()) {
				return (*backgroundHitsEventMap)[backgroundEventNumber[forSystem]];
			}
		}
	}
	return {nullptr};
}


void MEventAction::setup_clas12_RF(int runno) {
	if (last_runno != runno) {
		string digiVariation    = gemcOpt.optMap["DIGITIZATION_VARIATION"].args;
		string digiSnapshotTime = gemcOpt.optMap["DIGITIZATION_TIMESTAMP"].args;
		string timestamp        = "";
		if (digiSnapshotTime != "no") {
			timestamp = ":" + digiSnapshotTime;
		}
		vector<vector<double>> data;
		// int isec, ilay, istr;

		cout << " RF Setup: Run Number change detected:  " << runno << endl;
		last_runno = runno;

		string connection = "mysql://clas12reader@clasdb.jlab.org/clas12";
		if (getenv("CCDB_CONNECTION") != nullptr) {
			connection = (string)getenv("CCDB_CONNECTION");
		}

		unique_ptr<Calibration> calib(CalibrationGenerator::CreateCalibration(connection));
		char                    database[80];

		snprintf(database, sizeof(database), "%s:%d:%s%s", "/calibration/eb/rf/config", runno, digiVariation.c_str(),
				 timestamp.c_str());
		cout << " Connecting to " << database << endl;
		data.clear();
		calib->GetCalib(data, database);
		double clock    = data[0][4];
		double prescale = data[0][5];


		snprintf(database, sizeof(database), "%s:%d:%s%s", "/calibration/eb/rf/offset", runno, digiVariation.c_str(),
				 timestamp.c_str());
		cout << " Connecting to " << database << endl;
		data.clear();
		calib->GetCalib(data, database);
		double offset1 = data[0][3];
		double offset2 = data[1][3];

		rfvalue_strings = {to_string(clock), to_string(prescale), to_string(offset1), "20", to_string(offset2)};
		set_and_show_rf_setup();
	}
}

void MEventAction::set_and_show_rf_setup() {
	double rf_frquency_from_period = 1.0 / get_number(rfvalue_strings[0]);

	cout << " RF Setup: " << endl;
	cout << "    - Period: " << get_number(rfvalue_strings[0]) << " ns" << endl;

	// replaces rfvalue_strings[0] with frequency
	rfvalue_strings[0] = to_string(rf_frquency_from_period) + " ";
	cout << "    - Frequency: " << get_number(rfvalue_strings[0]) << " GHz" << endl;
	cout << "    - Prescale: " << get_number(rfvalue_strings[1]) << endl;
	cout << "    - Offset1: " << get_number(rfvalue_strings[2]) << " ns" << endl;
	cout << "    - RF2 delay from RF1: " << get_number(rfvalue_strings[3]) << " periods" << endl;
	cout << "    - Offset2: " << get_number(rfvalue_strings[4]) << " ns" << endl;
}

void MEventAction::preInitAllHitProcesses() {
    const int runno = rw.getRunNumber(evtN > 0 ? evtN : 1);
    for (auto& kv : SeDe_Map) {
        const string& hitType = kv.first;
        if (cachedHitProcessRunNo[hitType] == runno) continue;
        HitProcess* hp = nullptr;
        auto itH = cachedHitProcesses.find(hitType);
        if (itH != cachedHitProcesses.end()) {
            hp = itH->second;
        } else {
            hp = getHitProcess(hitProcessMap, hitType);
            cachedHitProcesses.emplace(hitType, hp);
        }
        if (hp) {
            hp->init(hitType, gemcOpt, gPars);
            hp->initWithRunNumber(runno);
            cachedHitProcessRunNo[hitType] = runno;
        }
    }
}
